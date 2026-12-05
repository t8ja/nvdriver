//! GP104 (GTX 1070 Ti, GDDR5, 4 FBPs) P8 (405 MHz) <-> P0 (4006 MHz) MCLK switch.
//!
//! Evidence class: **original-driver mmiotrace observation**, owner-approved one-time capture
//! (2026-12-04, GTX 1070 Ti `10de:1b82`, NVIDIA 580.196.07, `run31-stock-mclk-trace`,
//! extracted by `gp104-boost/mclk/gen_gp104_mclk.py`). No NVIDIA binary or firmware was
//! disassembled for this module. The PMU SEQ opcodes, the super-surface offset and the RPC
//! are shared with [`super::gp10x_mclk_p0`] (same format seen on GP104).
//!
//! Headless scripts drop the PDISP vblank preamble (everything before `FB_STOP(1)`), every
//! opcode `0x34`, and display writes (`0x61xxxx..0x63xxxx`), the rule the GP102 module used.
//!
//! Scope: the stock driver had initialised the FBIO state at its own cold load before every
//! traced switch, and nvidia_rs is only loaded after the stock driver on the test machine.
//! A cold boot straight into nvidia_rs uses `UP_COLD_P8_TO_P0`, taken from a second
//! owner-approved capture of the stock driver's first load after power-on (run42).

/// `active_subp0` routing tag for GP104 in the shared PMU clock state (GP102 uses real masks
/// with bit 7 clear).
pub const SCOPE_TAG: u8 = 0x80;
pub const PCI_ID_GTX_1070_TI: u32 = 0x1b82_10de;
pub const FBP_COUNT: usize = 4;
pub const FBP_STRIDE: u32 = 0x4000;
pub const FBPA_050_BASE: u32 = 0x0090_0050;
/// Every GP104 FBP has both subpartitions; the scripts poll `0x900974 & 0xf` on all four.
pub const TRAINING_STATUS_MASK: u32 = 0x0f;
pub const MCLK_P0_KHZ: u32 = 4_006_000;

/// `0x900050 + fbp*0x4000` bits 15:8: `0x04` at P8/safe, `0x10` at P5/P2/P0.
///
/// Evidence: run31 trace lines 11153066-11153072 (`0xff1004fd/ec/f8/ed`) and
/// 11157490-11157496 (`0xff1010fd/ec/f8/ed`).
pub const fn fbpa_050_rmw(current: u32, high_speed: bool) -> u32 {
    (current & 0xffff_00ff) | if high_speed { 0x0000_1000 } else { 0x0000_0400 }
}

/// Safe `0x9a04xx` set written before every script (run31 lines 11155648-11155658).
pub const FBPA_04XX_SAFE: [(u32, u32); 6] = [
    (0x009a_0468, 0x39c0_1005),
    (0x009a_0420, 0x0000_0142),
    (0x009a_0400, 0x0000_1707),
    (0x009a_0410, 0x3001_8707),
    (0x009a_0440, 0x2244_4f40),
    (0x009a_0444, 0x0466_001f),
];

/// P0/P2 `0x9a04xx` set (run31 lines 11157058-11157068 and 11166552-11166562).
pub const FBPA_04XX_P0: [(u32, u32); 6] = [
    (0x009a_0468, 0x39c4_0040),
    (0x009a_0420, 0x0000_0143),
    (0x009a_0400, 0x0000_171f),
    (0x009a_0410, 0x3001_8507),
    (0x009a_0440, 0x22e4_ff40),
    (0x009a_0444, 0x0466_443f),
];

/// P5 (810 MHz) `0x9a04xx` set (run31 lines 9471328-9471338 and 9472052-9472062).
pub const FBPA_04XX_P5: [(u32, u32); 6] = [
    (0x009a_0468, 0x39c2_7027),
    (0x009a_0420, 0x0000_0142),
    (0x009a_0400, 0x0000_1700),
    (0x009a_0410, 0x3001_8507),
    (0x009a_0440, 0x22e8_4f40),
    (0x009a_0444, 0x0466_883f),
];

/// One host-side step of a traced transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// RMW of the four `0x900050` registers (`true` = high speed field).
    Fbpa050(bool),
    Pairs(&'static [(u32, u32)]),
    Write(u32, u32),
    /// Run a headless SEQ script on the PMU; the `u32` is the note id of the script.
    Seq(&'static [u32], u32),
    /// Read `0x900974 + fbp*0x4000` on all FBPs; any bit of `TRAINING_STATUS_MASK` fails.
    CheckTraining,
    /// `(reg, expected, value)`: write `value` only if `reg` reads `expected` (the stock
    /// driver read it first and only changed it from that value).
    WriteIf(u32, u32, u32),
    /// Program the training pattern RAM (`PATTERN_A`, `PATTERN_B`).
    TrainingPatterns,
}

const W137300: Step = Step::Write(0x0013_7300, 0x2000_0103);

/// P8 -> P0, run31 lines 11153066-11157496 (inside the stock CUDA run).
pub const UP_P8_TO_P0: [Step; 13] = [
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P8_RETRAIN, 0x41),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Write(0x0013_2000, 0x9801_0000),
    W137300,
    Step::Seq(&SEQ_P8_TO_P0, 0x42),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0),
    Step::Fbpa050(true),
];

/// Cold P8 -> P0: the stock driver's first load after power-on, run42 COLD trace lines
/// 933579-944578 (scripts at 935336, 942779, 943575). Same host shape as its warm load, plus
/// the SYS/HUB divider write it only makes from the power-on value. The traced cold load also
/// programs the training pattern RAM, which a warm card already holds from the stock load.
///
/// Run 44 showed the three scripts alone are not enough from power-on (final training status
/// 0x0a, as in run36): the stock driver first runs `COLD_FB_INIT` and four one-time clock/FB
/// register changes (run42 lines 512322-512335, 758384), which a warm card keeps from the
/// stock load. Those come first here, so the cold card matches the state every passing warm
/// run started from.
pub const UP_COLD_P8_TO_P0: [Step; 30] = [
    Step::WriteIf(0x0013_71c8, 0x0000_0002, 0x0000_0000),
    Step::WriteIf(0x0013_7c00, 0x0000_0104, 0x0000_00c4),
    Step::WriteIf(0x0013_7450, 0x8000_032a, 0x0000_032a),
    Step::Pairs(&COLD_FB_INIT),
    Step::WriteIf(0x009a_0160, 0x0000_0003, 0x0000_0013),
    Step::Fbpa050(false),
    Step::Write(0x0013_7270, 0x8710_0006),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::TrainingPatterns,
    W137300,
    Step::Seq(&SEQ_COLD_LOAD_A, 0x47),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::WriteIf(0x0013_71d0, 0x8710_0001, 0x8710_0202),
    Step::WriteIf(0x0013_71d8, 0x8710_0001, 0x8710_0202),
    Step::Fbpa050(false),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_COLD_LOAD_B, 0x48),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Write(0x0013_2000, 0x1801_0000),
    W137300,
    Step::Seq(&SEQ_COLD_P8_TO_P0, 0x49),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0),
    Step::Write(0x0013_7270, 0x8710_0003),
    Step::Fbpa050(true),
];

/// P0 -> P2 (run31 11164833-11166585), P2 -> P5 (9464117-9472085), P5 -> P8 (10973215-10980394).
pub const DOWN_P0_TO_P8: [Step; 29] = [
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P0_TO_P2, 0x43),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_P0),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P2_TO_P5_A, 0x44),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_P5),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P2_TO_P5_B, 0x45),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_P5),
    Step::Fbpa050(true),
    Step::Fbpa050(false),
    Step::Pairs(&FBPA_04XX_SAFE),
    W137300,
    Step::Seq(&SEQ_P5_TO_P8, 0x46),
    Step::CheckTraining,
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Pairs(&FBPA_04XX_SAFE),
    Step::Fbpa050(false),
];

/// Registers the scope decision reads (same set as the GP102 guard).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScopeProbe {
    pub boot0: u32,
    pub pci_id: u32,
    pub strap: u32,
    pub fbp_count: u32,
    pub fuse_subp0: u32,
}

/// True only for the traced board shape: GP104, `10de:1b82`, RAM strap 0, 4 FBPs, no
/// subpartition fused off (run31 trace lines 49, 109929, 109956, 113361).
pub fn gp104_gddr5_scope(probe: &ScopeProbe) -> bool {
    let chip = (probe.boot0 >> 20) & 0x1ff;
    let strap = (probe.strap & 0x3c) >> 2;
    chip == 0x134
        && probe.pci_id == PCI_ID_GTX_1070_TI
        && probe.strap != u32::MAX
        && (probe.strap >> 20) != 0xbad
        && strap == 0
        && probe.fbp_count == FBP_COUNT as u32
        && probe.fuse_subp0 != u32::MAX
        && (probe.fuse_subp0 >> 20) != 0xbad
        && probe.fuse_subp0 & ((1 << FBP_COUNT) - 1) == 0
}

/// Headless `SEQ_P8_RETRAIN`: P8 (405 MHz) retrain ahead of the P8 -> P0 switch.
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 11155836-11155931).
/// P8 entry state the `UP_P8_TO_P0` steps were recorded from (stock 580 left the board here
/// after its own P0 -> P8 down-switch; run31 trace, and read back by our own snapshot note
/// 0x4c4701d0 tag 0x0400 in runs 32/33/35): `0x132000 = 0x98010002`, REFMPLL
/// `0x132024 = 0x00043b01`, counter 405 MHz. A cold VBIOS boot leaves the memory in a
/// different state (run36: VRAM 21.8 vs 18.0 GB/s), and replaying the steps from there
/// broke the next CUDA context. Refuse the switch unless the entry state matches.
pub const P8_ENTRY_PLL_CTRL: u32 = 0x9801_0002;
pub const P8_ENTRY_REFMPLL: u32 = 0x0004_3b01;
pub const P8_ENTRY_MIN_KHZ: u32 = 395_000;
pub const P8_ENTRY_MAX_KHZ: u32 = 415_000;

pub const fn p8_entry_state_ok(
    pll_ctrl_132000: u32,
    refmpll_132024: u32,
    counter_khz: u32,
) -> bool {
    pll_ctrl_132000 == P8_ENTRY_PLL_CTRL
        && refmpll_132024 == P8_ENTRY_REFMPLL
        && counter_khz >= P8_ENTRY_MIN_KHZ
        && counter_khz <= P8_ENTRY_MAX_KHZ
}

/// Power-on P8 state (VBIOS devinit, no driver yet): read by our snapshot in run36
/// (`0x132000 = 0x18010000`, `0x132024 = 0x00043b01`, 404 MHz) and by the stock driver at the
/// start of its cold load (run42 lines 935282, 943503). `UP_COLD_P8_TO_P0` starts from here.
pub const COLD_ENTRY_PLL_CTRL: u32 = 0x1801_0000;

pub const fn cold_entry_state_ok(
    pll_ctrl_132000: u32,
    refmpll_132024: u32,
    counter_khz: u32,
) -> bool {
    pll_ctrl_132000 == COLD_ENTRY_PLL_CTRL
        && refmpll_132024 == P8_ENTRY_REFMPLL
        && counter_khz >= P8_ENTRY_MIN_KHZ
        && counter_khz <= P8_ENTRY_MAX_KHZ
}

/// One FBP's training status word (`0x900974 + fbp * FBP_STRIDE`) reports training complete:
/// a readable word (not a `0xbad.....` PRI error or all-ones) with no `TRAINING_STATUS_MASK` bit.
pub const fn training_status_ok(status: u32) -> bool {
    status != u32::MAX && (status >> 20) != 0xbad && status & TRAINING_STATUS_MASK == 0
}

/// Every FBP reports DRAM training complete (`training_status_ok`, the `CheckTraining` step's
/// test). A failed read is not clean.
pub fn training_clean(mut read: impl FnMut(u32) -> Option<u32>) -> bool {
    (0..FBP_COUNT)
        .all(|fbp| read(0x0090_0974 + fbp as u32 * FBP_STRIDE).is_some_and(training_status_ok))
}

/// The `WriteIf` steps that open `UP_COLD_P8_TO_P0` read their register before any cold write.
/// Each register must hold either the power-on value the stock driver read (run42) or the value
/// it wrote (already applied); anything else is an unrecorded state, and the cold switch is
/// refused rather than trained from it with the write skipped. `read` returns `None` on a
/// failed read.
pub fn cold_prewrite_state_ok(mut read: impl FnMut(u32) -> Option<u32>) -> bool {
    for step in &UP_COLD_P8_TO_P0 {
        let Step::WriteIf(reg, expected, value) = *step else {
            return true;
        };
        match read(reg) {
            Some(current) if current == expected || current == value => {}
            _ => return false,
        }
    }
    true
}

pub const SEQ_P8_RETRAIN: [u32; 165] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x080c0000,
    0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x0000d630,
    0x00003000, 0x0000d604, 0x00000001, 0x0002002e, 0x0000fa00, 0x000f0021, 0x00100750, 0x04000009,
    0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606,
    0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x000d0021, 0x009a0604,
    0x00000001, 0x009a0614, 0x40033e77, 0x009a0610, 0x40033e77, 0x00100778, 0x82000433, 0x009a08e0,
    0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001,
    0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0300, 0x00000125, 0x0002002e, 0x000003e8,
    0x00070021, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e,
    0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000,
    0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000,
    0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P8_TO_P0`: P8 (405 MHz) -> P0 (4006 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 11156543-11156682).
pub const SEQ_P8_TO_P0: [u32; 255] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100014, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314,
    0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00290021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7,
    0x009a0d40, 0x0001e020, 0x00100750, 0x04000009, 0x00100750, 0x04000001, 0x009a0800, 0x00000000,
    0x001373f0, 0x00000003, 0x009a0830, 0x00679090, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110,
    0x001373f4, 0x00011100, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x10000004,
    0x00132034, 0x09381000, 0x00132024, 0x00053401, 0x0013202c, 0x00000100, 0x00132028, 0x10080010,
    0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000,
    0x0000fa00, 0x000d0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4, 0x00001100,
    0x00132000, 0x98010000, 0x00132004, 0x00010e01, 0x00132000, 0x98010001, 0x00020000, 0x00000002,
    0x00020001, 0x00137390, 0x00030015, 0x00000002, 0x0000fa00, 0x001b0021, 0x001373f4, 0x00001110,
    0x001373ec, 0x00030000, 0x001373f0, 0x00000002, 0x001373f4, 0x00001112, 0x001373f4, 0x00000012,
    0x009a0808, 0x48080070, 0x009a0200, 0x028f1000, 0x009a0824, 0xf78c8fe5, 0x009a0808, 0x4aa80070,
    0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000,
    0x00020013, 0x0000012c, 0x00050021, 0x009a065c, 0x00000022, 0x009a060c, 0xfd0020d0, 0x00020013,
    0x0000012c, 0x00250021, 0x009a082c, 0x00050000, 0x009a0830, 0x0067a090, 0x009a0248, 0x992844a7,
    0x009a0290, 0x1c78dc58, 0x009a0294, 0x29278299, 0x009a0298, 0x881c0a00, 0x009a029c, 0x230040ec,
    0x009a02a0, 0xd5840032, 0x009a02a8, 0x0200860f, 0x009a02cc, 0x17143900, 0x009a0614, 0x40044e77,
    0x009a0610, 0x40044e77, 0x00100778, 0x82000444, 0x009a0250, 0x00000143, 0x009a024c, 0x19052635,
    0x009a1f30, 0x002c1803, 0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0,
    0x000d0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0338,
    0x00300103, 0x009a0300, 0x00000825, 0x009a0354, 0x00800003, 0x0002002e, 0x000003e8, 0x000b0021,
    0x009a0344, 0x00600118, 0x009a0348, 0x00700000, 0x009a0200, 0x828f1000, 0x009a0318, 0x00000001,
    0x009a0200, 0x028f1000, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0978, 0x887e1e0f, 0x009a0910,
    0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f,
    0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800, 0x00000004, 0x009a0910, 0x250c0000,
    0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P0_TO_P2`: P0 (4006 MHz) -> P2 (3802 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 11166071-11166176).
pub const SEQ_P0_TO_P2: [u32; 186] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x828f1000, 0x009a0314, 0x00000001, 0x009a0200, 0x028f1000,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x00230021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7, 0x00100750, 0x04000009, 0x00100750,
    0x04000001, 0x009a0800, 0x00000000, 0x001373f4, 0x00001112, 0x001373f4, 0x00001110, 0x001373f4,
    0x00001100, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x15551009, 0x00132034,
    0x0e671555, 0x00132024, 0x00053501, 0x0013202c, 0x00000100, 0x00132028, 0x10080010, 0x00132020,
    0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000, 0x0000fa00,
    0x000b0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x00132000, 0x98030000, 0x00132004,
    0x00010d01, 0x00132000, 0x98030001, 0x00020000, 0x00000002, 0x00020001, 0x00137390, 0x00030015,
    0x00000002, 0x0000fa00, 0x00130021, 0x001373f4, 0x00001110, 0x001373ec, 0x00030000, 0x001373f4,
    0x00001112, 0x001373f4, 0x00000012, 0x009a0824, 0xf78c8fe5, 0x009a0824, 0xf78c8f85, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x00020013, 0x0000012c, 0x00030021,
    0x009a065c, 0x00000022, 0x00020013, 0x0000012c, 0x00050021, 0x009a08e0, 0x00000000, 0x009a0090,
    0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001,
    0x009a0210, 0x80000000, 0x009a0300, 0x00000825, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200,
    0x828f1000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f1000, 0x0002002e, 0x000003e8, 0x00070021,
    0x009a0978, 0x887e1e0f, 0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800,
    0x00000004, 0x009a0910, 0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000,
    0x00020016, 0x00000000,
];

/// Headless `SEQ_P2_TO_P5_A`: P2 (3802 MHz) -> P5 (810 MHz), first script.
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 9469274-9469415).
pub const SEQ_P2_TO_P5_A: [u32; 259] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0910, 0x240c0000, 0x009a0914, 0x240c0000,
    0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310, 0x00000001, 0x0002002e,
    0x000003e8, 0x000b0021, 0x009a0200, 0x828f1000, 0x009a0314, 0x00000001, 0x009a0200, 0x028f1000,
    0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8, 0x00350021, 0x009a0698,
    0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78f8f85, 0x009a1f38, 0x00010000, 0x009a1f34,
    0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xf78f8fe7, 0x009a0d40, 0x0001e000, 0x009a0824,
    0x40878fe7, 0x009a0808, 0x4aa00070, 0x009a0200, 0x028f9000, 0x009a0830, 0x01672090, 0x009a0830,
    0x00672090, 0x001373f4, 0x00001112, 0x001373f4, 0x00001110, 0x001373f4, 0x00001100, 0x00132000,
    0x98030000, 0x00132000, 0x98030002, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030,
    0x10000006, 0x00132034, 0x06671000, 0x00132024, 0x00023b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x00250021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011100, 0x001373f4, 0x00011110, 0x001373f0, 0x00000001, 0x001373ec, 0x00010000, 0x001373f4,
    0x00011111, 0x001373f4, 0x00001111, 0x009a0830, 0x00272091, 0x00100750, 0x04000009, 0x00100750,
    0x04000001, 0x009a065c, 0x00000011, 0x009a0670, 0xb4081306, 0x009a0698, 0x00000000, 0x009a069c,
    0x00000000, 0x009a0694, 0x06100610, 0x009a060c, 0xfd002050, 0x009a0824, 0x40848fe7, 0x00020013,
    0x0000012c, 0x0002002e, 0x00002710, 0x00290021, 0x009a0670, 0x34081306, 0x009a082c, 0x00150000,
    0x009a0830, 0x00271091, 0x009a0248, 0x061455a8, 0x009a0290, 0x071c2d15, 0x009a0294, 0x2431c28c,
    0x009a0298, 0x88070611, 0x009a029c, 0x220018ac, 0x009a02a0, 0xd3618032, 0x009a02a8, 0x0100860b,
    0x009a02cc, 0x08053900, 0x009a0614, 0x40033e77, 0x009a0610, 0x40033e77, 0x009a0808, 0x4aa00050,
    0x00100778, 0x82000433, 0x009a0250, 0x000000a3, 0x009a024c, 0x06052635, 0x009a1f30, 0x002c1603,
    0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000d0021, 0x009a0314,
    0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0338, 0x00300123, 0x009a0300,
    0x0000033d, 0x009a0354, 0x00800000, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0330, 0x00100030,
    0x009a0344, 0x00600008, 0x009a0348, 0x00700088, 0x0000d638, 0x00003000, 0x0000d604, 0x00000001,
    0x0002002e, 0x00004e20, 0x00070021, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001, 0x009a0200,
    0x028f9000, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a1e0b, 0x009a0830, 0x00271091,
    0x009a0910, 0x980a0000, 0x009a0914, 0x980a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00090021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x009a0910,
    0x19080000, 0x009a0914, 0x19080000, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200,
    0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P2_TO_P5_B`: P2 -> P5 (810 MHz), second script.
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 9471549-9471648).
pub const SEQ_P2_TO_P5_B: [u32; 175] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x180c0000,
    0x009a0914, 0x180c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x0000d630,
    0x00006000, 0x0000d604, 0x00000001, 0x0002002e, 0x0000fa00, 0x00110021, 0x00100750, 0x04000009,
    0x00100750, 0x04000001, 0x009a065c, 0x00000011, 0x009a0670, 0xb4081306, 0x009a0698, 0x00000000,
    0x009a069c, 0x00000000, 0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c,
    0x0002002e, 0x00002710, 0x000f0021, 0x009a0670, 0x34081306, 0x009a0604, 0x00000201, 0x009a0614,
    0x30033e77, 0x009a0610, 0x30033e77, 0x00100778, 0x82000333, 0x009a08e0, 0x00000000, 0x009a0090,
    0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001,
    0x009a0210, 0x80000000, 0x009a0300, 0x0000033d, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200,
    0x828f9000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e, 0x000003e8, 0x00090021,
    0x009a0978, 0x887a1e0b, 0x009a0830, 0x00271091, 0x009a0910, 0x980a0000, 0x009a0914, 0x980a0000,
    0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00090021, 0x009a0830,
    0x01271091, 0x009a0830, 0x00271091, 0x009a0910, 0x19080000, 0x009a0914, 0x19080000, 0x00030020,
    0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_P5_TO_P8`: P5 (810 MHz) -> P8 (405 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run31 GP104 stock trace lines 10977876-10977985).
pub const SEQ_P5_TO_P8: [u32; 194] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x100c0000,
    0x009a0914, 0x100c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00011111, 0x001373f4, 0x00011110, 0x001373f4, 0x00011100, 0x00132020,
    0x20030000, 0x00137320, 0x00000000, 0x00132024, 0x00043b01, 0x0013202c, 0x00000100, 0x00132028,
    0x10080010, 0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015,
    0x00020000, 0x0000fa00, 0x001b0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4,
    0x00011110, 0x001373ec, 0x00010000, 0x001373f4, 0x00011111, 0x001373f4, 0x00001111, 0x00100750,
    0x04000009, 0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c,
    0x06060606, 0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x00170021,
    0x009a0248, 0x041455a6, 0x009a0290, 0x0410190c, 0x009a0294, 0x24310289, 0x009a0298, 0x88050411,
    0x009a029c, 0x220018ec, 0x009a02a8, 0x0200860b, 0x009a02cc, 0x0a023900, 0x009a0808, 0x48000070,
    0x009a024c, 0x04052635, 0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0,
    0x000b0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0338,
    0x00300023, 0x009a0300, 0x00000125, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0200, 0x828f9000,
    0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978,
    0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000, 0x009a0914, 0x880a0000, 0x00020000,
    0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x00050021, 0x009a0830, 0x01271091,
    0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9800,
    0x00020016, 0x00000000,
];

/// The FB init the stock driver runs at every load, before any MCLK switch: FB hub / FBPA / LTC
/// clock gating, FBIO delay and shadow banks (`0x9a065c` windows 0x10 and 0x20) and `0x9a0584`.
/// A warm card keeps these from the stock load; a card fresh from power-on does not.
///
/// Evidence class: original-driver mmiotrace observation (run42 COLD trace lines
/// 513746-513958; the same writes are in the run31 warm load at 452308-452499).
pub const COLD_FB_INIT: [(u32, u32); 66] = [
    (0x0010_0d10, 0x0000_c242),
    (0x0010_0d30, 0x0000_c242),
    (0x0010_0d3c, 0x0000_0242),
    (0x0010_0d48, 0x0000_c242),
    (0x0010_0c98, 0x0000_4242),
    (0x009a_0000, 0x0000_0043),
    (0x0017_e030, 0x0000_0044),
    (0x0017_e040, 0x0000_0044),
    (0x0017_e3e0, 0x0000_0044),
    (0x0017_e3c8, 0x0000_0044),
    (0x0010_0d14, 0x0000_0000),
    (0x0010_0c9c, 0x0000_0000),
    (0x0017_e050, 0x0000_0000),
    (0x0017_e35c, 0x0000_0000),
    (0x009a_0280, 0x0000_0000),
    (0x0013_c824, 0x0000_0000),
    (0x0013_dc08, 0x0000_0000),
    (0x0013_c924, 0x0000_0000),
    (0x0013_cbe4, 0x0000_0000),
    (0x0017_e2bc, 0x090d_0a07),
    (0x0098_4d98, 0x2222_2222),
    (0x0098_4d9c, 0x2222_2222),
    (0x0098_4da0, 0x2222_2222),
    (0x0098_4da4, 0x2222_2222),
    (0x0098_4da8, 0x2222_2222),
    (0x0098_4dac, 0x2222_2222),
    (0x0098_4d70, 0x0000_0000),
    (0x0098_4d74, 0x0000_0000),
    (0x0098_4d78, 0x0000_0000),
    (0x0098_4d7c, 0x0000_0000),
    (0x0098_4d80, 0x0000_0000),
    (0x0098_4d84, 0x0000_0000),
    (0x0098_4d88, 0x0000_0000),
    (0x0098_4d8c, 0x0000_0000),
    (0x0098_4d90, 0x0000_0000),
    (0x0098_4d94, 0x0000_0000),
    (0x009a_065c, 0x0000_0010),
    (0x0098_467c, 0xfff1_0000),
    (0x0098_4708, 0x0003_0002),
    (0x009a_070c, 0x0000_4848),
    (0x0090_06a0, 0x1010_1010),
    (0x0090_06a4, 0x1010_1010),
    (0x0090_46a0, 0x1010_1010),
    (0x0090_46a4, 0x1010_1010),
    (0x0090_86a0, 0x1010_1010),
    (0x0090_86a4, 0x1010_1010),
    (0x0090_c6a0, 0x1010_1010),
    (0x0090_c6a4, 0x1010_1010),
    (0x0098_46a8, 0x0f0f_0f0f),
    (0x0098_46ac, 0x0f0f_0f0f),
    (0x009a_065c, 0x0000_0020),
    (0x0098_467c, 0xffff_0000),
    (0x0098_4708, 0x0003_0550),
    (0x009a_070c, 0x0000_4848),
    (0x0090_06a0, 0x0303_0303),
    (0x0090_06a4, 0x0303_0303),
    (0x0090_46a0, 0x0303_0303),
    (0x0090_46a4, 0x0303_0303),
    (0x0090_86a0, 0x0303_0303),
    (0x0090_86a4, 0x0303_0303),
    (0x0090_c6a0, 0x0303_0303),
    (0x0090_c6a4, 0x0303_0303),
    (0x0098_46a8, 0x0303_0303),
    (0x0098_46ac, 0x0303_0303),
    (0x009a_065c, 0x0000_0000),
    (0x009a_0584, 0x0400_4000),
];

/// Training pattern RAM, part 1: 48 entries of `(0x9a0920/0x9a0924 select, data word)`, each
/// written as `0x968/0x96c = index << 8`, select, data, select | 0x100, data (both halves).
///
/// Evidence class: original-driver mmiotrace observation (run42 GP104 COLD stock trace
/// lines 933665-934144; identical in the run31 warm-load trace).
pub const PATTERN_A: [(u32, u32); 48] = [
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
    (0x00, 0x00000000),
    (0xff, 0xffffffff),
    (0xff, 0x55555555),
    (0x00, 0xaaaaaaaa),
    (0xff, 0x33333333),
    (0x00, 0xcccccccc),
    (0x00, 0xf0f0f0f0),
    (0xff, 0x0f0f0f0f),
    (0xff, 0x00ff00ff),
    (0x00, 0xff00ff00),
    (0xff, 0x0000ffff),
    (0x00, 0xffff0000),
];

/// Training pattern RAM, part 2: `0x9a0900[i]` (via `0x9a0968 = i`) and the same 256 words to
/// `0x9a0904[i]` (via `0x9a096c = i`).
///
/// Evidence class: original-driver mmiotrace observation (run42 lines 934145-935168).
pub const PATTERN_B: [u32; 256] = [
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x0000ffff,
    0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff,
    0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x00ff00ff,
    0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff,
    0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000,
    0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555,
    0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff,
    0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x00000000, 0xffffffff, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa,
    0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x55555555, 0xaaaaaaaa, 0x0000ffff, 0xffff0000,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000,
    0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x0000ffff, 0xffff0000, 0x00ff00ff, 0xff00ff00,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00,
    0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00ff00ff, 0xff00ff00, 0x00000000, 0xffffffff,
];

/// Headless `SEQ_COLD_LOAD_A`: cold load, first script (P8 entry from the power-on state).
///
/// Evidence class: original-driver mmiotrace observation
/// (run42 GP104 COLD stock trace lines 935336-935429).
pub const SEQ_COLD_LOAD_A: [u32; 168] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x000c0000,
    0x009a0914, 0x000c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000d0021, 0x009a0348, 0x00700088, 0x009a0200, 0x828f9000,
    0x009a0314, 0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f,
    0x0002002e, 0x000003e8, 0x00330021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824,
    0x40878fe7, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824,
    0xc08f8fe7, 0x009a0824, 0x40878fe7, 0x001373f4, 0x00010011, 0x001373f4, 0x00010010, 0x001373f4,
    0x00010000, 0x00132000, 0x18010000, 0x00132000, 0x18010002, 0x001373f4, 0x00010100, 0x001373f4,
    0x00010110, 0x001373ec, 0x00010000, 0x001373f4, 0x00010111, 0x001373f4, 0x00000111, 0x00100750,
    0x04000009, 0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c,
    0x06060606, 0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x000b0021,
    0x009a08e0, 0x00000000, 0x009a0390, 0x00000000, 0x009a0394, 0x00000000, 0x009a0b00, 0x22222206,
    0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x000b0021, 0x009a0314, 0x00000001, 0x009a0310,
    0x00000001, 0x009a0210, 0x80000000, 0x009a0390, 0x00000000, 0x009a0300, 0x00000125, 0x0002002e,
    0x000003e8, 0x00090021, 0x009a0348, 0x00700088, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001,
    0x009a0200, 0x028f9000, 0x0002002e, 0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830,
    0x00271091, 0x009a0910, 0x880a0000, 0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001,
    0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091,
    0x00030020, 0x00000000, 0x00000000, 0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_COLD_LOAD_B`: cold load, second script (P8 retrain).
///
/// Evidence class: original-driver mmiotrace observation
/// (run42 GP104 COLD stock trace lines 942779-942870).
pub const SEQ_COLD_LOAD_B: [u32; 165] = [
    0x00030020, 0x00000001, 0x00000000, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910, 0x080c0000,
    0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021, 0x009a0310,
    0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314, 0x00000001,
    0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e, 0x000003e8,
    0x00230021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0x40878fe7, 0x009a1f38,
    0x00010000, 0x009a1f34, 0x00010000, 0x009a0d34, 0x00000000, 0x009a0824, 0xc08f8fe7, 0x009a0824,
    0x40878fe7, 0x001373f4, 0x00010111, 0x001373f4, 0x00010110, 0x001373f4, 0x00010100, 0x001373f4,
    0x00010110, 0x001373ec, 0x00010000, 0x001373f4, 0x00010111, 0x001373f4, 0x00000111, 0x0000d630,
    0x00003000, 0x0000d604, 0x00000001, 0x0002002e, 0x0000fa00, 0x000f0021, 0x00100750, 0x04000009,
    0x00100750, 0x04000001, 0x009a065c, 0x00000000, 0x009a0698, 0x06060606, 0x009a069c, 0x06060606,
    0x009a0694, 0x06100610, 0x009a0824, 0x40848fe7, 0x00020013, 0x0000012c, 0x000d0021, 0x009a0604,
    0x00000001, 0x009a0614, 0x40033e77, 0x009a0610, 0x40033e77, 0x00100778, 0x82000433, 0x009a08e0,
    0x00000000, 0x009a0090, 0x4000007e, 0x0002002e, 0x000007d0, 0x00090021, 0x009a0314, 0x00000001,
    0x009a0310, 0x00000001, 0x009a0210, 0x80000000, 0x009a0300, 0x00000125, 0x0002002e, 0x000003e8,
    0x00070021, 0x009a0200, 0x828f9000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f9000, 0x0002002e,
    0x000003e8, 0x00090021, 0x009a0978, 0x887a3e0f, 0x009a0830, 0x00271091, 0x009a0910, 0x880a0000,
    0x009a0914, 0x880a0000, 0x00020000, 0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f,
    0x0007a120, 0x00020001, 0x00904974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00050021, 0x009a0830, 0x01271091, 0x009a0830, 0x00271091, 0x00030020, 0x00000000, 0x00000000,
    0x00030021, 0x009a0200, 0x028f9800, 0x00020016, 0x00000000,
];

/// Headless `SEQ_COLD_P8_TO_P0`: cold load, P8 (405 MHz) -> P0 (4006 MHz).
///
/// Evidence class: original-driver mmiotrace observation
/// (run42 GP104 COLD stock trace lines 943575-943730).
pub const SEQ_COLD_P8_TO_P0: [u32; 290] = [
    0x00030020, 0x00000001, 0x00000000, 0x00070021, 0x009a0330, 0x00100014, 0x0000d638, 0x00006000,
    0x0000d604, 0x00000001, 0x0002002e, 0x00004e20, 0x00090021, 0x009a0200, 0x028f9000, 0x009a0910,
    0x080c0000, 0x009a0914, 0x080c0000, 0x009a0210, 0x00000000, 0x0002002e, 0x000003e8, 0x00030021,
    0x009a0310, 0x00000001, 0x0002002e, 0x000003e8, 0x000b0021, 0x009a0200, 0x828f9000, 0x009a0314,
    0x00000001, 0x009a0200, 0x028f9000, 0x009a0090, 0x00000061, 0x009a0090, 0xc000007f, 0x0002002e,
    0x000003e8, 0x00290021, 0x009a0698, 0x00000000, 0x009a069c, 0x00000000, 0x009a0824, 0xf78c8fe7,
    0x009a0d40, 0x0001e020, 0x00100750, 0x04000009, 0x00100750, 0x04000001, 0x009a0800, 0x00000000,
    0x001373f0, 0x00000003, 0x009a0830, 0x00679090, 0x001373f4, 0x00010111, 0x001373f4, 0x00010110,
    0x001373f4, 0x00010100, 0x00132020, 0x20030000, 0x00137320, 0x00000000, 0x00132030, 0x10000004,
    0x00132034, 0x09381000, 0x00132024, 0x00053401, 0x0013202c, 0x00000100, 0x00132028, 0x10080010,
    0x00132020, 0x20030001, 0x00020000, 0x00020000, 0x00020001, 0x00137390, 0x00030015, 0x00020000,
    0x0000fa00, 0x000d0021, 0x0013202c, 0x00000300, 0x00132028, 0x10040010, 0x001373f4, 0x00000100,
    0x00132000, 0x98010000, 0x00132004, 0x00010e01, 0x00132000, 0x98010001, 0x00020000, 0x00000002,
    0x00020001, 0x00137390, 0x00030015, 0x00000002, 0x0000fa00, 0x001d0021, 0x001373f4, 0x00001100,
    0x001373f4, 0x00001110, 0x001373ec, 0x00030000, 0x001373f0, 0x00000002, 0x001373f4, 0x00001112,
    0x001373f4, 0x00000012, 0x009a0808, 0x48080070, 0x009a0200, 0x028f1000, 0x009a0824, 0xf78c8fe5,
    0x009a0808, 0x4aa80070, 0x009a0824, 0xf78c8f85, 0x009a1f38, 0x00010000, 0x009a1f34, 0x00010000,
    0x009a0d34, 0x00000000, 0x00020013, 0x0000012c, 0x00050021, 0x009a065c, 0x00000022, 0x009a060c,
    0xfd0020d0, 0x00020013, 0x0000012c, 0x00250021, 0x009a082c, 0x00050000, 0x009a0830, 0x0067a090,
    0x009a0248, 0x992844a7, 0x009a0290, 0x1c78dc58, 0x009a0294, 0x29278299, 0x009a0298, 0x881c0a00,
    0x009a029c, 0x230040ec, 0x009a02a0, 0xd5840032, 0x009a02a8, 0x0200860f, 0x009a02cc, 0x17143900,
    0x009a0614, 0x40044e77, 0x009a0610, 0x40044e77, 0x00100778, 0x82000444, 0x009a0250, 0x00000143,
    0x009a024c, 0x19052635, 0x009a1f30, 0x002c1803, 0x009a08e0, 0x00000000, 0x009a0090, 0x4000007e,
    0x0002002e, 0x000007d0, 0x000d0021, 0x009a0314, 0x00000001, 0x009a0310, 0x00000001, 0x009a0210,
    0x80000000, 0x009a0294, 0x25278299, 0x009a0910, 0xa4010000, 0x009a0914, 0xa4010000, 0x00020000,
    0x00000000, 0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974,
    0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120,
    0x00020001, 0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00090021,
    0x009a0294, 0x29278299, 0x009a0338, 0x00300103, 0x009a0300, 0x00000825, 0x009a0354, 0x00800003,
    0x0002002e, 0x000003e8, 0x000b0021, 0x009a0344, 0x00600118, 0x009a0348, 0x00700000, 0x009a0200,
    0x828f1000, 0x009a0318, 0x00000001, 0x009a0200, 0x028f1000, 0x0002002e, 0x000003e8, 0x00070021,
    0x009a0978, 0x887e1e0f, 0x009a0910, 0xa40e0000, 0x009a0914, 0xa40e0000, 0x00020000, 0x00000000,
    0x00020001, 0x00900974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001, 0x00904974, 0x00030015,
    0x0000000f, 0x0007a120, 0x00020001, 0x00908974, 0x00030015, 0x0000000f, 0x0007a120, 0x00020001,
    0x0090c974, 0x00030015, 0x0000000f, 0x0007a120, 0x0002002e, 0x000003e8, 0x00070021, 0x009a0800,
    0x00000004, 0x009a0910, 0x250c0000, 0x009a0914, 0x250c0000, 0x00030020, 0x00000000, 0x00000000,
    0x00020016, 0x00000000,
];

#[cfg(test)]
mod tests {
    #[test]
    fn p8_entry_guard_matches_only_the_recorded_state() {
        // Values read back in runs 32/33/35 (note 0x4c4701d0 tag 0x0400).
        assert!(super::p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 404_000));
        assert!(!super::p8_entry_state_ok(0x9803_0001, 0x0004_3b01, 404_000));
        assert!(!super::p8_entry_state_ok(0x9801_0002, 0x0005_3401, 404_000));
        assert!(!super::p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 810_000));
        assert!(!super::p8_entry_state_ok(0x9801_0002, 0x0004_3b01, 0));
    }

    use super::*;

    /// Headless rule: no opcode `0x34` instruction and no display-range (0x610000-0x63ffff)
    /// word anywhere in the script.
    fn is_headless(words: &[u32]) -> bool {
        let mut i = 0usize;
        while i < words.len() {
            let size = (words[i] >> 16) as usize;
            if size == 0 || words[i] & 0xffff == 0x34 {
                return false;
            }
            i += size;
        }
        !words
            .iter()
            .any(|&w| (0x0061_0000..0x0064_0000).contains(&w))
    }

    #[test]
    fn headless_check_rejects_opcode_34_and_display_writes() {
        assert!(is_headless(&[0x0003_0020, 1, 0, 0x0001_0016]));
        assert!(!is_headless(&[
            0x0003_0020,
            1,
            0,
            0x0002_0034,
            0,
            0x0001_0016
        ]));
        assert!(!is_headless(&[
            0x0003_0020,
            1,
            0,
            0x0003_0021,
            0x0061_0000,
            0,
            0x0001_0016
        ]));
    }

    fn parses_to_exit(words: &[u32]) -> bool {
        let mut i = 0usize;
        while i < words.len() {
            let size = (words[i] >> 16) as usize;
            if size == 0 {
                return false;
            }
            if words[i] & 0xffff == 0x16 {
                return i + size == words.len();
            }
            i += size;
        }
        false
    }

    #[test]
    fn scripts_are_headless_and_end_in_exit() {
        for script in [
            &SEQ_P8_RETRAIN[..],
            &SEQ_P8_TO_P0,
            &SEQ_P0_TO_P2,
            &SEQ_P2_TO_P5_A,
            &SEQ_P2_TO_P5_B,
            &SEQ_P5_TO_P8,
        ] {
            assert!(parses_to_exit(script));
            assert_eq!(script[0], 0x0003_0020);
            assert_eq!(script[1], 1);
            assert!(script.len() * 4 <= super::super::gp10x_mclk_p0::SEQ_MAX_BYTES);
            assert!(is_headless(script));
        }
    }

    #[test]
    fn p8_to_p0_programs_the_traced_drampll() {
        let pos = SEQ_P8_TO_P0
            .windows(2)
            .position(|w| w == [0x0013_2004, 0x0001_0e01]);
        assert!(pos.is_some());
    }

    #[test]
    fn cold_entry_guard_matches_only_the_power_on_state() {
        assert!(cold_entry_state_ok(0x1801_0000, 0x0004_3b01, 404_492));
        assert!(!cold_entry_state_ok(0x9801_0002, 0x0004_3b01, 404_492));
        assert!(!cold_entry_state_ok(0x1801_0002, 0x0004_3b01, 404_492));
        assert!(!cold_entry_state_ok(0x1801_0000, 0x0004_3b01, 0));
        assert!(!p8_entry_state_ok(0x1801_0000, 0x0004_3b01, 404_492));
    }

    #[test]
    fn training_clean_needs_every_fbp_trained() {
        assert!(training_clean(|_| Some(0x10)));
        assert!(!training_clean(|reg| Some(
            if reg == 0x0090_0974 + 2 * FBP_STRIDE {
                0x0a
            } else {
                0
            }
        )));
        assert!(!training_clean(|reg| {
            if reg == 0x0090_0974 + 3 * FBP_STRIDE {
                None
            } else {
                Some(0)
            }
        }));
        // A PRI-error word has a clear low nibble but is not a training result.
        let pri_error_on_fbp1 = |reg| {
            Some(if reg == 0x0090_0974 + FBP_STRIDE {
                0xbadf_1100
            } else {
                0x10
            })
        };
        assert!(!training_clean(pri_error_on_fbp1));
        assert!(!training_clean(|reg| Some(if reg == 0x0090_0974 {
            u32::MAX
        } else {
            0
        })));
        assert!(training_status_ok(0x10));
        assert!(!training_status_ok(0xbadf_1100));
    }

    #[test]
    fn cold_prewrite_guard_accepts_only_recorded_values() {
        let power_on = |reg| match reg {
            0x0013_71c8 => Some(0x0000_0002),
            0x0013_7c00 => Some(0x0000_0104),
            0x0013_7450 => Some(0x8000_032a),
            _ => None,
        };
        assert!(cold_prewrite_state_ok(power_on));
        // Already at the written value: the skipped write is a no-op.
        assert!(cold_prewrite_state_ok(|reg| match reg {
            0x0013_7450 => Some(0x0000_032a),
            _ => power_on(reg),
        }));
        for bad_reg in [0x0013_71c8, 0x0013_7c00, 0x0013_7450] {
            assert!(!cold_prewrite_state_ok(|reg| if reg == bad_reg {
                Some(0x1234_5678)
            } else {
                power_on(reg)
            }));
            assert!(!cold_prewrite_state_ok(|reg| if reg == bad_reg {
                None
            } else {
                power_on(reg)
            }));
        }
    }

    #[test]
    fn cold_scripts_are_headless_and_end_in_exit() {
        for script in [&SEQ_COLD_LOAD_A[..], &SEQ_COLD_LOAD_B, &SEQ_COLD_P8_TO_P0] {
            assert!(parses_to_exit(script));
            assert_eq!(script[0], 0x0003_0020);
            assert_eq!(script[1], 1);
            assert!(script.len() * 4 <= super::super::gp10x_mclk_p0::SEQ_MAX_BYTES);
            assert!(is_headless(script));
        }
        // The cold switch programs the same DRAMPLL coefficient as the warm one.
        assert!(SEQ_COLD_P8_TO_P0
            .windows(2)
            .any(|w| w == [0x0013_2004, 0x0001_0e01]));
    }

    #[test]
    fn training_patterns_match_the_trace_shape() {
        assert_eq!(
            PATTERN_A
                .iter()
                .filter(|(b, _)| *b != 0 && *b != 0xff)
                .count(),
            0
        );
        assert_eq!(PATTERN_B[0], 0);
        assert_eq!(PATTERN_B[1], 0xffff_ffff);
        assert_eq!(PATTERN_B[255], 0xffff_ffff);
    }

    #[test]
    fn fbpa_050_matches_trace() {
        assert_eq!(fbpa_050_rmw(0xff10_04fd, true), 0xff10_10fd);
        assert_eq!(fbpa_050_rmw(0xff10_10ec, false), 0xff10_04ec);
    }

    #[test]
    fn scope_accepts_only_the_traced_board() {
        let ok = ScopeProbe {
            boot0: 0x1340_00a1,
            pci_id: 0x1b82_10de,
            strap: 0x0040_0080,
            fbp_count: 4,
            fuse_subp0: 0,
        };
        assert!(gp104_gddr5_scope(&ok));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            pci_id: 0x1b81_10de,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            boot0: 0x1320_00a1,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            fuse_subp0: 1,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe { strap: 0x84, ..ok }));
        // A failed strap read must not pass as strap 0 (the mask clears the 0xbad bits).
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: 0xbad0_0000,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: 0xbadf_1100,
            ..ok
        }));
        assert!(!gp104_gddr5_scope(&ScopeProbe {
            strap: u32::MAX,
            ..ok
        }));
    }
}
