//! GP107 PMU frequency-locked loop descriptors from BIT C v2.

use super::{
    gp107_clock_domains::ClockDomains, gp107_voltage, pmu_pmgr::write_boardobjgrp_e32_header,
    rom_bit,
};
use nv_rs_abi::NvStatus;

/// Compute the active physical GPC mask from `PTOP_SCAL_NUM_GPCS` (`0x22430`) and
/// `NV_FUSE_STATUS_OPT_GPC` (`0x21c1c`). Matches stock 580.196.07 on floorswept GP104
/// boards (e.g. GTX 1070 `10de:1b81`: `num_gpcs = 4`, `opt_gpc = 0x32` -> `0b1101`).
pub fn active_gpc_mask_from_fuses(num_gpcs: u32, opt_gpc: u32) -> Result<u32, NvStatus> {
    if num_gpcs == 0 || num_gpcs > 6 || opt_gpc == u32::MAX || (opt_gpc >> 20) == 0xbad {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let full = (1u32 << num_gpcs) - 1;
    let active = full & !opt_gpc;
    if active == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    Ok(active)
}

/// True if AVFS/VIN controller `id` is enabled under `active_gpc_mask`: non-GPC controllers
/// (`0` = SYS/shared, `2` = XBAR, `10` = SRAM) stay enabled; GPC controllers `3..=8` map to
/// physical GPC bits `0..=5`.
pub const fn gpc_controller_enabled(id: u8, active_gpc_mask: u32) -> bool {
    if id >= 3 && id <= 8 {
        active_gpc_mask & (1u32 << (id - 3)) != 0
    } else {
        true
    }
}

/// GPC clock controllers on the GP102 board path: six on GP102, the first four on GP104 (four
/// GPCs; `PMC_BOOT_0` architecture/implementation `0x134`).
pub const fn gpc_fll_count(boot0: u32) -> usize {
    if (boot0 >> 20) & 0x1ff == 0x134 {
        4
    } else {
        6
    }
}

/// FLL request readback has confirmed every active GPC controller for `active_gpc_mask`.
pub const fn gpc_readback_complete_for_mask(
    boot0: u32,
    active_gpc_mask: u32,
    gpc_controllers_read: usize,
) -> bool {
    let max_gpcs = gpc_fll_count(boot0);
    let expected = (active_gpc_mask & ((1u32 << max_gpcs) - 1)).count_ones() as usize;
    expected != 0 && gpc_controllers_read == expected
}

/// FLL request readback has confirmed every GPC controller the chip has (GP104 skips the rows
/// its VBIOS table does not list, so it must still end with all active GPCs read).
pub const fn gpc_readback_complete(boot0: u32, gpc_controllers_read: usize) -> bool {
    gpc_readback_complete_for_mask(boot0, u32::MAX, gpc_controllers_read)
}

const HEADER_BYTES: usize = 0x30;
const RECORD_BYTES: usize = 0x40;
pub const GROUP_BYTES: usize = HEADER_BYTES + 32 * RECORD_BYTES;
// GP107 _nv020616rm initializes a 450 mV LUT and uses the chip's 10 mV step.
pub const LUT_MIN_UV: u32 = 450_000;
pub const LUT_STEP_UV: u32 = 10_000;
pub const LUT_POINTS: u8 = (800_000 / LUT_STEP_UV) as u8;
const MAX_COEFFICIENT: u16 = 0x1ff;
pub const FLL_LOCK_ENABLED: u32 = 0x0001_0001;

// Inactive baselines match verbatim; active ones allow DEVINIT->PMU mode/flag shifts if ndiv and mode (1|3) stay valid.
pub fn fll_request_matches(expected: u32, actual: u32) -> bool {
    if expected == actual {
        return true;
    }
    let expected_ndiv = (expected >> 4) & 0x1ff;
    let actual_ndiv = (actual >> 4) & 0x1ff;
    let expected_mode = (expected >> 2) & 3;
    let actual_mode = (actual >> 2) & 3;
    expected_ndiv != 0
        && actual_ndiv == expected_ndiv
        && matches!(expected_mode, 1 | 3)
        && matches!(actual_mode, 1 | 3)
}

pub fn clock_state_matches(expected: &[u32; 18], observed: &[u32; 18], gp102: bool) -> bool {
    if observed[0] != expected[0] || observed[1] != expected[1] {
        return false;
    }
    let required = if gp102 { 1 } else { FLL_LOCK_ENABLED };
    let pairs = if gp102 { 8 } else { 4 };
    for index in 0..pairs {
        let ctrl_index = 2 + index * 2;
        let expected_ctrl = expected[ctrl_index];
        let actual_ctrl = observed[ctrl_index];
        if actual_ctrl != expected_ctrl {
            return false;
        }
        let expected_req = expected[ctrl_index + 1];
        let actual_req = observed[ctrl_index + 1];
        if expected_ctrl & required == required {
            if !fll_request_matches(expected_req, actual_req) {
                return false;
            }
        } else if actual_req != expected_req {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub struct FllScale {
    reference_mhz: u32,
    divisor: u32,
}

impl FllScale {
    pub fn coefficient_mhz(self, coefficient: u16) -> u32 {
        (u64::from(coefficient) * u64::from(self.reference_mhz) / u64::from(self.divisor)) as u32
    }

    /// Largest FLL output that does not exceed the requested whole MHz.
    pub fn round_down(self, target_mhz: u16) -> u32 {
        let divisor = u64::from(self.divisor);
        let reference = u64::from(self.reference_mhz);
        let limit = (u64::from(target_mhz) + 1) * divisor;
        // Truncating the quotient permits any numerator strictly below limit.
        let coefficient = ((limit - 1) / reference).min(u64::from(MAX_COEFFICIENT));
        self.coefficient_mhz(coefficient as u16)
    }
}

/// Decode a raw NAFLL request/status word (`+0x58`) into 1x clock kHz.
/// GP10x (`boot0_arch == 0x130 && boot0_impl != 0`) uses 405 MHz / 16 (2x)
/// -> 405 MHz / 32 per ndiv step (live GP102/GP107 VBIOS FLL tables;
/// `nvgpu@1ae0167 bios.h:96-114`); GP100/GV100 retain 7.5 MHz per step.
pub fn decode_nafll_khz(boot0: u32, raw_reg: u32) -> Option<u32> {
    if (raw_reg >> 20) == 0xbad || raw_reg == u32::MAX {
        return None;
    }
    let ndiv = (raw_reg >> 4) & 0x1ff;
    if !(40..=300).contains(&ndiv) {
        return None;
    }
    let boot_id = super::chip_arch::BootId::decode(boot0, 0);
    if boot_id.boot0_arch == 0x130 && boot_id.boot0_impl != 0x0 {
        Some((ndiv * 405_000) / 32)
    } else {
        Some(ndiv * 7_500)
    }
}

pub fn frequency_scale(
    group: &[u8],
    domain: u32,
    controller: Option<u8>,
) -> Result<FllScale, NvStatus> {
    if group.len() != GROUP_BYTES || group[..3] != [1, 1, 4] {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mut scale = None;
    for row in group[HEADER_BYTES..].as_chunks::<RECORD_BYTES>().0 {
        let mask = u32::from_le_bytes([row[0x10], row[0x11], row[0x12], row[0x13]]);
        if row[0] != 1 || mask != domain || controller.is_some_and(|id| row[4] != id) {
            continue;
        }
        // Falcon 0x216d7 populates the operands read by the FLL frequency
        // converters at 0x23811 and 0x238bb.
        let reference_mhz = u32::from(u16::from_le_bytes([row[0xa], row[0xb]]));
        let divisor = u32::from(row[5]) * u32::from(u16::from_le_bytes([row[0xc], row[0xd]]));
        if reference_mhz == 0 || divisor == 0 || row[0x25] != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let value = FllScale {
            reference_mhz,
            divisor,
        };
        if scale.is_some_and(|other| other != value) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        scale = Some(value);
    }
    scale.ok_or(NvStatus::NOT_SUPPORTED)
}

fn write(out: &mut [u8], offset: usize, bytes: &[u8]) {
    for (target, source) in out[offset..offset + bytes.len()].iter_mut().zip(bytes) {
        *target = core::hint::black_box(*source);
    }
}

/// Serialize the Pascal FLL controller table. Two GPCs share their
/// LUT through the first matching controller in the domain.
pub fn serialize_group(
    rom: &[u8],
    domains: &ClockDomains<'_>,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    serialize_group_for_gpcs(rom, domains, u32::MAX, out)
}

/// Same as [`serialize_group`], omitting fused-off GPC controllers absent from
/// `active_gpc_mask` (observed in stock 580.196.07 on GTX 1070 `10de:1b81` with GPC1 fused).
pub fn serialize_group_for_gpcs(
    rom: &[u8],
    domains: &ClockDomains<'_>,
    active_gpc_mask: u32,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    if out.len() != GROUP_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let bit = rom_bit::locate(rom, 0).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if bit.status != NvStatus::OK {
        return Err(bit.status);
    }
    let clock = gp107_voltage::token_v2(rom, bit.offset, rom_bit::BitTokenId::Clock)?;
    let (header, records, stride) = gp107_voltage::table_v10(rom, clock, 0x10, 6, 15)?;
    if header.len() != 6 || stride != 15 || header[4..6] != [0, 0] {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let zero = core::hint::black_box(0);
    for byte in out.iter_mut() {
        *byte = core::hint::black_box(zero);
    }
    let mut mask = 0u32;
    let mut masters = 0u32;
    let mut dvco_1x = 0u32;
    let mut controller_ids = 0u32;
    let mut domain_master = [u8::MAX; 32];
    let mut broadcast = [0u32; 32];
    for (index, record) in records.chunks_exact(stride).enumerate() {
        if record[0] == 0 || !gpc_controller_enabled(record[2], active_gpc_mask) {
            continue;
        }
        let fll_params = u16::from_le_bytes([record[7], record[8]]);
        // nvgpu include/nvgpu/bios.h `fll_descriptor_entry_10`: `fll_params` bits [4:0] = mdiv,
        // bit 5 = skip_pldiv_below_dvco_min, bits [15:6] are unused (0 on GP107/1070 Ti, all-1s
        // 0xffc0 on Zotac GTX 1070 VBIOS 86.04.50.00.98).
        if record[0] != 1
            || record[5] == u8::MAX
            || record[6] == u8::MAX
            || fll_params & 0x001f == 0
            || !matches!(fll_params & 0xffc0, 0 | 0xffc0)
            || record[11..13] == [0, 0]
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let domain_index = record[1] & 0x1f;
        // These are the GP107 GPC2CLK, XBAR2CLK and SYS2CLK FLLs.
        if !matches!(domain_index, 0 | 1 | 3) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let domain = domains
            .domains()
            .find(|d| d.index == domain_index)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        let id_bit = 1u32
            .checked_shl(u32::from(record[2]))
            .filter(|id| controller_ids & id == 0)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        controller_ids |= id_bit;
        let bit = 1 << index;
        mask |= bit;
        let master = &mut domain_master[usize::from(domain_index)];
        if *master == u8::MAX {
            *master = index as u8;
            masters |= bit;
        }
        broadcast[usize::from(*master)] |= bit;

        let base = HEADER_BYTES + index * RECORD_BYTES;
        let row = &mut out[base..base + RECORD_BYTES];
        row[0] = 1;
        row[4] = record[2];
        row[5] = record[7] & 0x1f;
        row[6] = record[5];
        row[7] = record[6];
        write(row, 0xa, &record[11..13]);
        row[0xc] = 1;
        write(row, 0x10, &domain.api_mask.to_le_bytes());
        row[0x14] = record[3] & 3;
        row[0x16] = (record[3] >> 2) & 0xf;
        row[0x1c] = 1; // Fixed-frequency regime until firmware activation.
        write(row, 0x1e, &record[13..15]);
        row[0x20] = record[9];
        row[0x22] = record[10];
        row[0x23] = (record[7] >> 5) & 1;
        row[0x24] = 1;
        dvco_1x |= u32::from(row[0x23]) << index;
    }
    if mask == 0 {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    for (index, attached) in broadcast.into_iter().enumerate() {
        if attached != 0 {
            write(
                out,
                HEADER_BYTES + index * RECORD_BYTES + 0x28,
                &attached.to_le_bytes(),
            );
        }
    }
    write_boardobjgrp_e32_header(out, 4, (32 - mask.leading_zeros()) as u8, mask);
    out[1] = 1;
    write(out, 0xc, &masters.to_le_bytes());
    write(out, 0x10, &LUT_STEP_UV.to_le_bytes());
    write(out, 0x14, &LUT_MIN_UV.to_le_bytes());
    out[0x18] = LUT_POINTS;
    write(out, 0x1c, &mask.to_le_bytes());
    write(out, 0x20, &dvco_1x.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn gp104_has_four_gpc_controllers_and_gp102_six() {
        // PMC_BOOT_0 of a GTX 1070 Ti (GP104, impl 0x134) and a GTX 1080 Ti (GP102, 0x132).
        assert_eq!(super::gpc_fll_count(0x1340_00a1), 4);
        assert_eq!(super::gpc_fll_count(0x1320_00a1), 6);
    }

    #[test]
    fn gp104_readback_needs_all_four_gpc_controllers() {
        assert!(super::gpc_readback_complete(0x1340_00a1, 4));
        assert!(!super::gpc_readback_complete(0x1340_00a1, 3));
        assert!(!super::gpc_readback_complete(0x1340_00a1, 1));
    }

    extern crate std;

    use super::*;

    #[test]
    fn fll_round_down_respects_the_frequency_grid() {
        let scale = FllScale {
            reference_mhz: 405,
            divisor: 16,
        };
        assert_eq!(scale.round_down(6), 0);
        assert_eq!(scale.round_down(25), 25);
        assert_eq!(scale.round_down(50), 50);

        let scale = FllScale {
            reference_mhz: 20,
            divisor: 30,
        };
        // The first excluded coefficient (9) gives 6 MHz.
        assert_eq!(scale.round_down(5), 5);
    }

    #[test]
    fn fll_round_down_stays_within_the_readback_field() {
        let scale = FllScale {
            reference_mhz: 20,
            divisor: 10,
        };
        assert_eq!(scale.round_down(1020), 1020);
        assert_eq!(scale.round_down(1022), 1022);
        assert_eq!(scale.round_down(1024), 1022);
        assert_eq!(scale.round_down(u16::MAX), 1022);
    }

    #[test]
    #[ignore = "requires the board ROM and the NVIDIA FLL group"]
    fn gp107_fll_group_matches_stock() {
        let rom = std::fs::read(std::env::var("GP107_BOARD_ROM").unwrap()).unwrap();
        let captures =
            std::path::PathBuf::from(std::env::var_os("GP107_STOCK_BOARD_GROUPS").unwrap());
        let stock = std::fs::read(captures.join("group_0d_04_07ebc0.bin")).unwrap();
        let domains = ClockDomains::from_rom(&rom).unwrap();
        let mut actual = [0u8; GROUP_BYTES];
        assert_eq!(serialize_group(&rom, &domains, &mut actual), Ok(()));
        assert_eq!(actual.len(), stock.len());
        for (offset, (actual, stock)) in actual.into_iter().zip(stock).enumerate() {
            assert_eq!(actual, stock, "FLL at {offset:#x}");
        }
        for (mask, id, coefficient, mhz) in [
            (0x1000, 3, 96, 2430),
            (0x1000, 4, 96, 2430),
            (0x4000, 2, 94, 2379),
            (0x8000, 0, 86, 2176),
        ] {
            let scale = frequency_scale(&actual, mask, Some(id)).unwrap();
            assert_eq!(scale.coefficient_mhz(coefficient), mhz);
        }
    }

    #[test]
    fn decode_nafll_khz_scales_gp10x_and_preserves_gp100_gv100() {
        let gp102_boot0 = 0x1320_00a1;
        let gp107_boot0 = 0x1370_00a1;
        let gp100_boot0 = 0x1300_00a1;
        let gv100_boot0 = 0x1400_00a1;

        assert_eq!(decode_nafll_khz(gp102_boot0, 48 << 4), Some(607_500));
        assert_eq!(decode_nafll_khz(gp102_boot0, 118 << 4), Some(1_493_437));
        assert_eq!(decode_nafll_khz(gp102_boot0, 125 << 4), Some(1_582_031));
        assert_eq!(decode_nafll_khz(gp107_boot0, 96 << 4), Some(1_215_000));
        assert_eq!(decode_nafll_khz(gp100_boot0, 100 << 4), Some(750_000));
        assert_eq!(decode_nafll_khz(gv100_boot0, 100 << 4), Some(750_000));

        assert_eq!(decode_nafll_khz(gp102_boot0, 39 << 4), None);
        assert_eq!(decode_nafll_khz(gp102_boot0, 301 << 4), None);
        assert_eq!(decode_nafll_khz(gp102_boot0, 0xbadf_1100), None);
        assert_eq!(decode_nafll_khz(gp102_boot0, u32::MAX), None);
    }

    #[test]
    fn fll_request_matches_devinit_to_pmu_restore_and_rejects_drift() {
        // Observed GP102 DEVINIT -> first PMU restore (ndiv=0x30, mode 3 -> 1, bit 29 1 -> 0, bit 0 0 -> 1).
        assert!(fll_request_matches(0x3020_030c, 0x1020_0305));
        assert!(fll_request_matches(0x1020_0305, 0x1020_0305));
        assert!(fll_request_matches(0x3020_030c, 0x3020_030c));

        // Left-behind boosted clock (ndiv=0x7d vs 0x30) or off-by-one ndiv must fail.
        assert!(!fll_request_matches(0x3020_030c, 0x1020_07d5));
        assert!(!fll_request_matches(0x3020_030c, 0x1020_0315));

        // Invalid/disabled FLL mode (0 or 2) must fail even with matching ndiv.
        assert!(!fll_request_matches(0x3020_030c, 0x1020_0301));
        assert!(!fll_request_matches(0x3020_030c, 0x1020_0309));

        // Uninitialized baseline (ndiv=0 or non-active mode) must match verbatim.
        assert!(fll_request_matches(0x0000_0000, 0x0000_0000));
        assert!(!fll_request_matches(0x0000_0000, 0x0000_0005));
        assert!(fll_request_matches(0x0000_0300, 0x0000_0300));
        assert!(!fll_request_matches(0x0000_0300, 0x0000_0305));
    }

    #[test]
    fn clock_state_matches_preserves_gp107_strictness_and_accepts_gp102_restore() {
        let mut baseline = [0u32; 18];
        baseline[0] = 0x0000_00a0;
        baseline[1] = 0x0000_0040;
        for i in 0..8 {
            baseline[2 + i * 2] = 0x0000_0001;
            baseline[2 + i * 2 + 1] = 0x3020_030c;
        }
        let mut restored = baseline;
        for i in 0..8 {
            restored[2 + i * 2 + 1] = 0x1020_0305;
        }
        assert!(clock_state_matches(&baseline, &restored, true));

        // Any single GP102 FLL left at a higher ndiv (including GPC5 at index 7) must fail.
        let mut left_boosted = restored;
        left_boosted[2 + 7 * 2 + 1] = 0x1020_07d5;
        assert!(!clock_state_matches(&baseline, &left_boosted, true));

        // VID period or duty mismatch must fail.
        let mut bad_vid = restored;
        bad_vid[1] = 0x0000_0041;
        assert!(!clock_state_matches(&baseline, &bad_vid, true));

        // Control register mismatch must fail.
        let mut bad_ctrl = restored;
        bad_ctrl[2] = 0x0000_0000;
        assert!(!clock_state_matches(&baseline, &bad_ctrl, true));

        // GP107 requires FLL_LOCK_ENABLED (0x0001_0001) to treat a controller as active.
        let mut gp107_base = [0u32; 18];
        gp107_base[0] = 0x0000_00a0;
        gp107_base[1] = 0x0000_0040;
        for i in 0..4 {
            gp107_base[2 + i * 2] = FLL_LOCK_ENABLED;
            gp107_base[2 + i * 2 + 1] = 0x3020_030c;
        }
        let mut gp107_restored = gp107_base;
        for i in 0..4 {
            gp107_restored[2 + i * 2 + 1] = 0x1020_0305;
        }
        assert!(clock_state_matches(&gp107_base, &gp107_restored, false));

        // On GP107, if lock bit is absent at baseline, raw request must match verbatim.
        let mut gp107_unlocked = gp107_base;
        gp107_unlocked[2] = 0x0000_0001;
        let mut gp107_unlocked_restored = gp107_restored;
        gp107_unlocked_restored[2] = 0x0000_0001;
        assert!(!clock_state_matches(
            &gp107_unlocked,
            &gp107_unlocked_restored,
            false
        ));

        // On GP107, losing lock bit at teardown fails even when ndiv matches.
        let mut gp107_lost_lock = gp107_restored;
        gp107_lost_lock[2] = 0x0000_0001;
        assert!(!clock_state_matches(&gp107_base, &gp107_lost_lock, false));
    }

    #[test]
    fn floorswept_gpc_mask_and_fll_filtering_match_gtx1070() {
        // Zotac GTX 1070 (GP104): num_gpcs=4, NV_FUSE_STATUS_OPT_GPC=0x32 -> GPCs 0, 2, 3 active.
        let mask = active_gpc_mask_from_fuses(4, 0x32).unwrap();
        assert_eq!(mask, 0b1101);
        assert!(gpc_controller_enabled(3, mask));
        assert!(!gpc_controller_enabled(4, mask));
        assert!(gpc_controller_enabled(5, mask));
        assert!(gpc_controller_enabled(6, mask));
        assert!(gpc_controller_enabled(0, mask));
        assert!(gpc_controller_enabled(2, mask));
        assert!(gpc_controller_enabled(10, mask));
        assert!(gpc_readback_complete_for_mask(0x1340_00a1, mask, 3));
        assert!(!gpc_readback_complete_for_mask(0x1340_00a1, mask, 4));
        assert!(!gpc_readback_complete_for_mask(0x1340_00a1, mask, 2));

        // Invalid fuse readings fail closed.
        assert_eq!(
            active_gpc_mask_from_fuses(0, 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            active_gpc_mask_from_fuses(7, 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            active_gpc_mask_from_fuses(4, 0x0f),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            active_gpc_mask_from_fuses(4, u32::MAX),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            active_gpc_mask_from_fuses(4, 0xbadf_1100),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        // Build minimal BIT 'C' ROM with 6 FLL entries (GPC0..3, SYS, XBAR) and fll_params=0xfff0.
        let build_rom = |fll_params: u16| {
            let mut rom = std::vec![0u8; 0x600];
            let bit = 0x100usize;
            rom[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
            rom[bit + 6..bit + 8].copy_from_slice(&0x0100u16.to_le_bytes());
            rom[bit + 8] = 12;
            rom[bit + 9] = 6;
            rom[bit + 10] = 1;
            let sum = rom[bit..bit + 11]
                .iter()
                .fold(0u8, |acc, &b| acc.wrapping_add(b));
            rom[bit + 11] = 0u8.wrapping_sub(sum);
            let tok = bit + 12;
            rom[tok] = b'C';
            rom[tok + 1] = 2;
            rom[tok + 2..tok + 4].copy_from_slice(&0x20u16.to_le_bytes());
            rom[tok + 4..tok + 6].copy_from_slice(&0x0200u16.to_le_bytes());
            rom[0x208..0x20c].copy_from_slice(&0x0300u32.to_le_bytes());
            rom[0x210..0x214].copy_from_slice(&0x0400u32.to_le_bytes());

            rom[0x300..0x307].copy_from_slice(&[0x10, 7, 9, 9, 2, 0xc8, 0x00]);
            for (idx, usage) in [1u8, 2, 1, 2, 2, 0, 0, 1, 2].into_iter().enumerate() {
                let off = 0x307 + idx * 9;
                rom[off] = usage;
                if usage != 0 {
                    rom[off + 1] = 0;
                    rom[off + 2] = 1;
                }
            }

            // FLL v1.0 header: ver=0x10, hsz=6, esz=15, cnt=6, max_min=0.
            rom[0x400..0x406].copy_from_slice(&[0x10, 6, 15, 6, 0, 0]);
            let entries = [
                (0u8, 3u8, 0u8, 0u8),
                (0, 4, 1, 1),
                (0, 5, 2, 2),
                (0, 6, 3, 3),
                (3, 0, 5, 4),
                (1, 2, 5, 5),
            ];
            let fp = fll_params.to_le_bytes();
            for (i, &(dom, id, vin_logic, fc)) in entries.iter().enumerate() {
                let off = 0x406 + i * 15;
                rom[off..off + 15].copy_from_slice(&[
                    1, dom, id, 0x29, 0x00, vin_logic, 4, fp[0], fp[1], 7, fc, 0x95, 0x01, 0x2a,
                    0x03,
                ]);
            }
            rom
        };

        let rom = build_rom(0xfff0);
        let domains = ClockDomains::from_rom(&rom).unwrap();
        let mut out = [0u8; GROUP_BYTES];
        assert_eq!(
            serialize_group_for_gpcs(&rom, &domains, mask, &mut out),
            Ok(())
        );
        // Header objMask=0x3d (bit 1 GPC1 omitted), masters=0x31, GPC0 broadcast=0x0d.
        assert_eq!(
            u32::from_le_bytes(out[0x08..0x0c].try_into().unwrap()),
            0x3d
        );
        assert_eq!(
            u32::from_le_bytes(out[0x0c..0x10].try_into().unwrap()),
            0x31
        );
        let row0 = &out[HEADER_BYTES..HEADER_BYTES + RECORD_BYTES];
        assert_eq!(
            u32::from_le_bytes(row0[0x28..0x2c].try_into().unwrap()),
            0x0d
        );
        let row1 = &out[HEADER_BYTES + RECORD_BYTES..HEADER_BYTES + 2 * RECORD_BYTES];
        assert!(row1.iter().all(|&b| b == 0));

        // Unknown non-trivial upper fll_params bits are still rejected.
        let bad_rom = build_rom(0x0050);
        let bad_domains = ClockDomains::from_rom(&bad_rom).unwrap();
        assert_eq!(
            serialize_group_for_gpcs(&bad_rom, &bad_domains, mask, &mut out),
            Err(NvStatus::NOT_SUPPORTED)
        );
    }
}
