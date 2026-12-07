# nvdriver: GTX 1080 Ti testing branch

This branch, `gp102-1080ti`, collects everything that runs a **GeForce GTX 1080 Ti** (GP102, `10de:1b06`) on [nvdriver](https://github.com/nvdriver/nvdriver) at the speed of NVIDIA's own driver, in one place, while the pieces go through review upstream.

**It is not a separate driver.** nvdriver is Eric Hartford's project, and the main repository is its home. Every change here is also an upstream pull request, and this branch shrinks to nothing as they merge. Please report problems on the [main repository's issues](https://github.com/nvdriver/nvdriver/issues), not here.

It is an experimental research driver. Use a spare machine, not your daily one.

## What you get

All measured on an EVGA GTX 1080 Ti SC2 (Linux 7.3.6, NVIDIA 580.178.04 userspace), compared with NVIDIA's own driver on the same card:

| | This branch | NVIDIA's driver |
|---|---|---|
| CUDA, cuDNN 9.5, PyTorch, llama.cpp | works | works |
| Memory clock under CUDA load | 5508 MHz, 425 GB/s | ~5005 MHz (it holds memory in P2 for CUDA) |
| Core clock under load | up to ~1961 MHz | ~1961 MHz |
| PCIe copies to / from the card | ~12.8 / 13.2 GB/s (Gen3) | 12.9 / 13.5 GB/s |
| Qwen2.5-14B Q4_K_M, pp512 / tg128 | ~536 / ~30 tok/s | not yet recorded |
| Qwen4-35B-A3B generation, 32k context | 38.7 tok/s | 37.4 tok/s (memory at ~5005 MHz) |
| Fan | the card's own curve | the card's own curve |

The generation lead over NVIDIA's driver (2 to 3.5% across three configurations, three runs each, same llama.cpp build) comes from the memory clock: NVIDIA's driver holds the memory at about 5005 MHz (P2) while CUDA runs. An NVML memory clock offset lifts it: +750 gave 5386 MHz and held through a test request, while +1000 reached the rated 5508 MHz and then stopped the card with Xid 62 within seconds, both times we tried it; a reboot was needed each time. At 5508 a single request ran at 37.8 tok/s, about even with this branch. One card, one VBIOS. Raw logs: [inference-research](https://github.com/randomchaos7800-hub/inference-research/tree/master/gtx1080ti-nvdriver#rerun-and-lifting-nvidias-memory-clamp-12-06-night-12-07-morning).

A second board (ASUS, a different VBIOS) has confirmed the memory clock, fan curve, PCIe and correctness results. Boost reached the right clock there too. See [#483](https://github.com/nvdriver/nvdriver/pull/483), [#524](https://github.com/nvdriver/nvdriver/pull/524) and [#530](https://github.com/nvdriver/nvdriver/pull/530).

## What's in it, and the switches

The base is upstream PR #332 (the Pascal runtime) plus [#545](https://github.com/nvdriver/nvdriver/pull/545) (the GTX 1080 Ti on top of it). On top of that, each feature has its own module option. The `gp10x_*` options in the table are **off by default** and limited to `10de:1b06`. PCIe retraining is automatic, and `gp102_cold_post` and the other global GP102 parameters below apply to every GP102 card.

One option comes from the #332 runtime, not from this branch: `gp107_pmu_runtime_clock_control` (on by default). On GP102 and GP107 it lets the signed PMU raise the rail and the GPC, XBAR and SYS clocks when CUDA asks for performance, and restore them afterwards; that is the 1080 Ti's base clock raise, and `gp10x_mclk_p0` / `gp10x_boost3` add to it. On other Pascal chips (GP104, GP106) it currently does nothing: the runtime starts without clock control and the card stays at its boot clocks. `=0` forces that path on GP102/GP107 too. Raises show in `dmesg` as bring-up notes `4c4701b3`, restores as `4c4701ae`.

| Option | What it does | Upstream |
|---|---|---|
| `gp10x_mclk_p0=3` | Full GDDR5X memory clock (P0). Per-BDF map: `gp10x_mclk_p0_map=<BDF>=<mode>` | #476 |
| `gp10x_fan_pmu=1` | The card's own fan curve, plus a thermal safety net. `=2` is a dry run: it prints what it would send and sends nothing. Per-BDF map: `gp10x_fan_pmu_map=<BDF>=<mode>` | #483 |
| `gp10x_boost3=1` | GPU Boost 3.0 within the VBIOS voltage, power and thermal limits. It drops to the rated clock on any sensor or firmware error. Per-BDF map: `gp10x_boost3_map=<BDF>=<0\|1>` (and `gp10x_boost3_inject_fault_map=<BDF>=<mode>` for targeted fault injection) | #530 |
| *(automatic)* | PCIe link retrained out of Gen1 at runtime start. `force_pcie_gen=1` pins Gen1; `force_pcie_gen_map=<BDF>=0` leaves a device untouched | #524 |
| `gp102_cold_post=1` | Global opt-in: starts any un-POSTed GP102 card the system firmware never started (no-op on already-POSTed cards; one attempt per PCI device per module load) | #488 |

Global-only GP102 parameters that apply to every GP102 card: `gp102_cold_post`, `gp102_events` (default `3`), and `gp10x_thermal_trip_c` (debug override for the 90 °C safety net).

Boost only runs while CUDA work is running. An idle card sits at its idle clock.

## Install

1. Install NVIDIA's **580.178.04** userspace (keep `driver_version=580.178.04` in the module options until upstream #553 lands) without its kernel modules (`--no-kernel-modules` on the `.run` installer), and keep NVIDIA's `nvidia` module from loading.
2. Clone and check out this branch:
   ```sh
   git clone https://github.com/randomchaos7800-hub/nvdriver.git
   cd nvdriver && git checkout gp102-1080ti
   ```
3. Install with the options you want. If `nvidia_rs` is already loaded from a previous run, stop any GPU applications and unload it (or run `./uninstall.sh`) before rerunning `./install.sh`. A safe first run is the fan dry run, at the default clocks:
   ```sh
   MODPROBE_ARGS="driver_version=580.178.04 gp10x_fan_pmu=2" ./install.sh
   ```
   For the full set, the way the test bench runs it:
   ```sh
   MODPROBE_ARGS="driver_version=580.178.04 gp10x_fan_pmu=1 gp10x_mclk_p0=3 gp10x_boost3=1" ./install.sh
   ```
   `install.sh` extracts the Pascal firmware (`gp107-acr.fw`, `gp107-pmu.fw`) from your local 580.178.04 userspace on its own; there is no separate firmware step.
   If the installer's UVM bridge check fails on your kernel, `BUILD_BRIDGES=0` is how the test bench was first set up.
4. Check that it's alive: `dmesg | grep nvidia_rs`, then `nvidia-smi`, then a small CUDA program. The test bench runs CUDA programs through `tools/rmapi_namespace_launcher.py` (see the main README); that's the tested path. Clocks, power, fan and temperature are in hwmon (`sensors`, or `/sys/class/hwmon/*/` with name `nvdriver`).

`./uninstall.sh` removes it again.

## Recent fixes (2026-12-06)

- **Up to date with upstream master** (56 commits, including #644's DMA batching and #566's shared-pin fix). Same numbers on our bench and gdevenyi's board.
- **Killing CUDA programs no longer wedges the card.** 25 rounds of force-killing running PyTorch jobs on our bench, 10 on gdevenyi's: no hung processes, and the next program starts.
- **Managed memory no longer hangs** when the CPU touches it while the GPU has it mapped (legacy Pascal has no replayable faults).
- **Many CUDA contexts at once no longer stall** (16 to 32 starting together).

## Earlier fixes (2026-12-04)

- **CUDA starts in about 0.3 s instead of 8.5 s.** This adapts dcr000's GP100 interrupt fix (#488).
- **The first unload after boot no longer locks the card.** This combines forkymcforkface's WPR fix (#549) with a fix to our own clock-state check.
- **Two CUDA programs at once no longer hang.** CILP preemption now falls back to CTA.
- **Boost 3.0 fails closed on a power-read error,** and no longer races a starting CUDA context.
- **Tesla P40 BAR1 placement** (greg-a-atkinson). The 1080 Ti is unaffected.

## Known limits

- **Tested on the GTX 1080 Ti** (two boards). One tester has run CUDA on a GTX 1080 (GP104) at boot clocks; other Pascal cards need their own testing.
- **Idle power is higher than stock:** about 25 W at idle, where NVIDIA's driver drops to about 10 W. The card doesn't drop to its lowest power state yet.
- **Multi-GPU silicon validation pending.** Boost 3.0 telemetry/VID caches, fault injection, and per-BDF overrides are now isolated per GPU and unit-tested with two simulated adapters; live two-card silicon testing starts when the second GTX 1080 Ti arrives.
- **CUDA 12.x userspace.** The card runs NVIDIA's 580 userspace; CUDA 13 dropped Pascal as a build target.

## Testing and reporting

If you have a 1080 Ti and a spare Linux box, every board helps. Start with `gp10x_fan_pmu=2` and post the `dmesg` lines on #483. For anything else, open an issue on the [main repository](https://github.com/nvdriver/nvdriver/issues), with your board, VBIOS version (from `nvidia-smi -q`), kernel and the relevant `dmesg` lines.

Credits: Eric Hartford (nvdriver), mstsirkin (#332, the Pascal runtime), festeraeb (#358, GP104/GP106), gdevenyi (second-board testing and stock recordings), dcr000 (P100 work and the regulator guard idea), Scottcjn (review). Bench and write-up: [Boundary Labs](https://boundarylabs.org/open-gpu-driver-1080ti.html).
