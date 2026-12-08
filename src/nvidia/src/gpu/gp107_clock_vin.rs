//! GP107 CLK VIN group. The voltage-sense calibration comes from the
//! VBIOS and the matching on-board fuse revision.

use super::{gp107_voltage, pmu_pmgr::write_boardobjgrp_e32_header, rom_bit};
use nv_rs_abi::NvStatus;

const HEADER_BYTES: usize = 0x30;
const RECORD_BYTES: usize = 0x40;
pub const GROUP_BYTES: usize = HEADER_BYTES + 32 * RECORD_BYTES;

/// The read-only Pascal VIN fuse words, captured under the card's lease.
pub struct Fuses {
    pub revision: u32,
    pub gpc0: u32,
    pub gpc1: u32,
    pub gpc2: u32,
    pub gpc3: u32,
    pub gpc4: u32,
    pub gpc5: u32,
    pub shared: u32,
    pub sram: u32,
}

impl Fuses {
    fn calibration(&self, id: u8) -> Result<(u32, u32), NvStatus> {
        // nvgpu@1ae0167 ctrlclkavfs.h:30-40, fuse_gp106.c:63-99.
        let delta = match id {
            0 => self.shared,
            3 => 0,
            4 => self.gpc1,
            5 => self.gpc2,
            6 => self.gpc3,
            7 => self.gpc4,
            8 => self.gpc5,
            10 => self.sram,
            _ => return Err(NvStatus::NOT_SUPPORTED),
        };
        if self.gpc0 == u32::MAX || delta == u32::MAX {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let slope = (self.gpc0 & 0x3fff) * 1000 / 1024;
        let intercept = ((self.gpc0 >> 14) & 0x3fff) * 250;
        let slope_delta = (delta & 0x7ff) * 1000 / 1024;
        let intercept_delta = if id == 10 {
            ((delta >> 12) & 0x3ff) * 500
        } else {
            ((delta >> 12) & 0x3ff) * 250
        };
        let apply = |base: u32, amount: u32, negative: bool| {
            (if negative {
                base.checked_sub(amount)
            } else {
                base.checked_add(amount)
            })
            .filter(|value| *value != 0)
            .ok_or(NvStatus::INVALID_ARGUMENT)
        };
        Ok((
            apply(slope, slope_delta, delta & (1 << 11) != 0)?,
            apply(intercept, intercept_delta, delta & (1 << 22) != 0)?,
        ))
    }
}

fn write_u32(row: &mut [u8], offset: usize, value: u32) {
    for (byte, value) in row[offset..offset + 4].iter_mut().zip(value.to_le_bytes()) {
        *byte = core::hint::black_box(value);
    }
}

/// Serialize the board's VIN sensors and the FLL sharing masks. The
/// supported version uses calibrated logic-rail VIN sensors and a
/// single FLL descriptor table. Unsupported revisions fail before use.
pub fn serialize_group(rom: &[u8], fuses: &Fuses, out: &mut [u8]) -> Result<(), NvStatus> {
    serialize_group_for_gpcs(rom, fuses, u32::MAX, out)
}

/// Same as [`serialize_group`], filtering out fused-off GPC VIN/FLL entries not present in
/// `active_gpc_mask` (observed in stock 580.196.07 on GTX 1070 `10de:1b81` with GPC1 fused).
pub fn serialize_group_for_gpcs(
    rom: &[u8],
    fuses: &Fuses,
    active_gpc_mask: u32,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    use super::gp107_clock_fll::gpc_controller_enabled;

    if out.len() != GROUP_BYTES || fuses.revision == u32::MAX {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let bit = rom_bit::locate(rom, 0).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if bit.status != NvStatus::OK {
        return Err(bit.status);
    }
    let clock = gp107_voltage::token_v2(rom, bit.offset, rom_bit::BitTokenId::Clock)?;
    let (vin_header, vin, vin_stride) = gp107_voltage::table_v10(rom, clock, 0x14, 9, 3)?;
    let (_, fll, fll_stride) = gp107_voltage::table_v10(rom, clock, 0x10, 6, 15)?;
    if vin_stride != 3 || fll_stride != 15 || u32::from(vin_header[4] & 7) != fuses.revision & 3 {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    let zero = core::hint::black_box(0);
    for byte in out.iter_mut() {
        *byte = core::hint::black_box(zero);
    }
    let mut shared = [0u32; 32];
    let mut fll_ids = 0u32;
    for record in fll
        .chunks_exact(fll_stride)
        .filter(|row| row[0] != 0 && gpc_controller_enabled(row[2], active_gpc_mask))
    {
        let bit = 1u32
            .checked_shl(u32::from(record[2]))
            .filter(|bit| fll_ids & bit == 0)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        fll_ids |= bit;
        for idx in [record[5], record[6]] {
            let index = usize::from(idx) * vin_stride;
            if vin.get(index).is_none_or(|kind| *kind == 0) {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            shared[usize::from(idx)] |= bit;
        }
    }
    let mut vin_ids = 0u32;
    let mut mask = 0u32;
    for (index, record) in vin.chunks_exact(vin_stride).enumerate() {
        if record[0] == 0 || !gpc_controller_enabled(record[2], active_gpc_mask) {
            continue;
        }
        if record[0] != 1 || record[1] != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let bit = 1u32
            .checked_shl(u32::from(record[2]))
            .filter(|bit| vin_ids & bit == 0)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        vin_ids |= bit;
        let (slope, intercept) = fuses.calibration(record[2])?;
        let start = HEADER_BYTES + index * RECORD_BYTES;
        let row = &mut out[start..start + RECORD_BYTES];
        row[0] = 1;
        row[4] = record[2];
        row[7] = 1;
        write_u32(row, 8, shared[index]);
        write_u32(row, 0x18, slope);
        write_u32(row, 0x1c, intercept);
        mask |= 1 << index;
    }
    if mask == 0 {
        return Err(NvStatus::NOT_SUPPORTED);
    }
    write_boardobjgrp_e32_header(out, 3, (32 - mask.leading_zeros()) as u8, mask);
    out[1] = 3;
    out[0xc] = (vin_header[4] >> 3) & 1;
    out[0xd] = 1;
    write_u32(out, 0x10, mask);
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    #[test]
    #[ignore = "requires the board ROM, VIN fuse snapshot and a PMU capture from NVIDIA's driver"]
    fn gp107_vin_group_matches_stock() {
        let mut rom = std::fs::read(std::env::var("GP107_BOARD_ROM").unwrap()).unwrap();
        let captures =
            std::path::PathBuf::from(std::env::var_os("GP107_STOCK_BOARD_GROUPS").unwrap());
        let capture = std::fs::read(captures.join("group_0d_03_079500.bin")).unwrap();
        let fuses = Fuses {
            revision: 1,
            gpc0: 0x01a3_6747,
            gpc1: 0x0001_a835,
            gpc2: 0,
            gpc3: 0,
            gpc4: 0,
            gpc5: 0,
            shared: 0x0001_9823,
            sram: 0x0042_300a,
        };
        let mut output = [0u8; GROUP_BYTES];
        assert_eq!(serialize_group(&rom, &fuses, &mut output), Ok(()));
        assert_eq!(output.len(), capture.len());
        for (offset, (actual, stock)) in output.into_iter().zip(capture).enumerate() {
            assert_eq!(actual, stock, "VIN at {offset:#x}");
        }

        let bit = rom_bit::locate(&rom, 0).unwrap();
        let clock = gp107_voltage::token_v2(&rom, bit.offset, rom_bit::BitTokenId::Clock).unwrap();
        let vin = u32::from_le_bytes(clock[0x14..0x18].try_into().unwrap()) as usize;
        rom[vin + 4] = (rom[vin + 4] & !7) | 3;
        let mut fuses = Fuses {
            revision: 3,
            ..fuses
        };
        assert_eq!(serialize_group(&rom, &fuses, &mut output), Ok(()));
        fuses.revision = u32::MAX;
        assert_eq!(
            serialize_group(&rom, &fuses, &mut output),
            Err(NvStatus::INVALID_ARGUMENT)
        );
    }

    #[test]
    fn gp102_six_gpc_vin_fuse_calibration() {
        let fuses = Fuses {
            revision: 1,
            gpc0: 0x01d3_6917,
            gpc1: 0x0000_988f,
            gpc2: 0x0046_f88f,
            gpc3: 0x0044_98ba,
            gpc4: 0x0042_0890,
            gpc5: 0x0042_5843,
            shared: 0x0044_f87b,
            sram: 0x0043_5986,
        };
        assert_eq!(fuses.calibration(3), Ok((10_272, 467_250)));
        assert_eq!(fuses.calibration(4), Ok((10_133, 469_500)));
        assert_eq!(fuses.calibration(5), Ok((10_133, 439_500)));
        assert_eq!(fuses.calibration(6), Ok((10_091, 449_000)));
        assert_eq!(fuses.calibration(7), Ok((10_132, 459_250)));
        assert_eq!(fuses.calibration(8), Ok((10_207, 458_000)));
        assert_eq!(fuses.calibration(0), Ok((10_152, 447_500)));
        assert_eq!(fuses.calibration(10), Ok((9_892, 440_750)));
        assert_eq!(fuses.calibration(9), Err(NvStatus::NOT_SUPPORTED));
    }

    #[test]
    fn floorswept_gpc1_omitted_from_vin_group_and_shared_masks() {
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
        rom[0x210..0x214].copy_from_slice(&0x0300u32.to_le_bytes()); // FLL
        rom[0x214..0x218].copy_from_slice(&0x0400u32.to_le_bytes()); // VIN

        // FLL v1.0: 6 entries (GPC0..3, SYS, XBAR).
        rom[0x300..0x306].copy_from_slice(&[0x10, 6, 15, 6, 0, 0]);
        for (i, &(dom, id, vin_logic)) in [
            (0u8, 3u8, 0u8),
            (0, 4, 1),
            (0, 5, 2),
            (0, 6, 3),
            (3, 0, 5),
            (1, 2, 5),
        ]
        .iter()
        .enumerate()
        {
            let off = 0x306 + i * 15;
            rom[off..off + 15].copy_from_slice(&[
                1, dom, id, 0x29, 0x00, vin_logic, 4, 0xf0, 0xff, 7, i as u8, 0x95, 0x01, 0x2a,
                0x03,
            ]);
        }

        // VIN v1.0: header flags0 = rev 2 | disable_allowed(8) = 0x0a, 6 entries.
        rom[0x400..0x409].copy_from_slice(&[0x10, 9, 3, 6, 0x0a, 0, 0, 0, 0]);
        for (i, &id) in [3u8, 4, 5, 6, 10, 0].iter().enumerate() {
            rom[0x409 + i * 3..0x409 + (i + 1) * 3].copy_from_slice(&[1, 0, id]);
        }

        let fuses = Fuses {
            revision: 2,
            gpc0: 0x01e0_68c1,
            gpc1: 0,
            gpc2: 0x0046_70ea,
            gpc3: 0x004a_381a,
            gpc4: 0,
            gpc5: 0,
            shared: 0x004a_1074,
            sram: 0x0044_103f,
        };
        let mut out = [0u8; GROUP_BYTES];
        assert_eq!(
            serialize_group_for_gpcs(&rom, &fuses, 0b1101, &mut out),
            Ok(())
        );
        // Header mask = 0x3d (slot 1 GPC1 omitted).
        assert_eq!(
            u32::from_le_bytes(out[0x08..0x0c].try_into().unwrap()),
            0x3d
        );
        // Slot 1 (GPC1 id=4) stays zeroed.
        let row1 = &out[HEADER_BYTES + RECORD_BYTES..HEADER_BYTES + 2 * RECORD_BYTES];
        assert!(row1.iter().all(|&b| b == 0));
        // Slot 4 (SRAM id=10) shared mask = bits {0, 2, 3, 5, 6} = 0x6d (bit 4 GPC1 absent).
        let row4 = &out[HEADER_BYTES + 4 * RECORD_BYTES..HEADER_BYTES + 5 * RECORD_BYTES];
        assert_eq!(u32::from_le_bytes(row4[8..12].try_into().unwrap()), 0x6d);
    }
}
