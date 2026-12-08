#!/usr/bin/env bash
# Self-verifying VFIO test runner for host `grdosija` (Zotac GTX 1070, 0000:26:00.0).
#
# Safety invariants (enforced before touching lightdm or any PCI sysfs file):
#   1. Auto-discovers the GPU strictly by PCI IDs:
#        vendor=0x10de, device=0x1b81, subsystem_vendor=0x19da, subsystem_device=0x1435, class=0x030000
#   2. Verifies the discovered BDF is 0000:26:00.0 and sibling 0000:26:00.1 is NVIDIA HDA (0x10de / 0x040300).
#   3. Verifies their IOMMU group contains ONLY those two NVIDIA functions (never 0000:01:00.0 NVMe!).
#   4. Guarantees an EXIT trap that unbinds ONLY the verified NVIDIA functions from vfio-pci,
#      clears driver_override, rebinds nvidia + snd_hda_intel, and restarts lightdm.service.
#
# Usage:
#   tools/vm/grdosija_vfio_run.sh check      # Read-only hardware & IOMMU verification (safe while desktop runs)
#   sudo systemd-run --unit=gtx1070-step2 --wait --collect \
#     /home/mrkli/git/nvdriver/tools/vm/grdosija_vfio_run.sh step2
#   sudo systemd-run --unit=gtx1070-step2-3 --wait --collect \
#     /home/mrkli/git/nvdriver/tools/vm/grdosija_vfio_run.sh step2_3
set -euo pipefail

MODE="${1:-check}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${GRDOSIJA_DUMPS_DIR:-/home/mrkli/gtx1070-dumps}"
EXPECTED_GPU_BDF="0000:26:00.0"
EXPECTED_HDA_BDF="0000:26:00.1"

read_hex() {
  tr '[:upper:]' '[:lower:]' < "$1" 2>/dev/null | tr -d '[:space:]'
}

verify_grdosija_gpu() {
  local found=""
  local d bdf v dev sv sd cls
  for d in /sys/bus/pci/devices/*; do
    [ -d "$d" ] || continue
    v="$(read_hex "$d/vendor" || true)"
    dev="$(read_hex "$d/device" || true)"
    sv="$(read_hex "$d/subsystem_vendor" || true)"
    sd="$(read_hex "$d/subsystem_device" || true)"
    cls="$(read_hex "$d/class" || true)"
    if [ "$v" = "0x10de" ] && [ "$dev" = "0x1b81" ] && [ "$sv" = "0x19da" ] && [ "$sd" = "0x1435" ] && [ "$cls" = "0x030000" ]; then
      bdf="$(basename "$d")"
      if [ -n "$found" ]; then
        echo "ABORT: multiple Zotac GTX 1070 devices found ($found, $bdf)" >&2
        exit 1
      fi
      found="$bdf"
    fi
  done

  if [ -z "$found" ]; then
    echo "ABORT: Zotac GTX 1070 (10de:1b81 / 19da:1435 / class 0x030000) not found in /sys/bus/pci/devices" >&2
    exit 1
  fi
  if [ "$found" != "$EXPECTED_GPU_BDF" ]; then
    echo "ABORT: detected Zotac GTX 1070 at $found, expected $EXPECTED_GPU_BDF" >&2
    exit 1
  fi

  local hda_dir="/sys/bus/pci/devices/$EXPECTED_HDA_BDF"
  if [ ! -d "$hda_dir" ] || [ "$(read_hex "$hda_dir/vendor" || true)" != "0x10de" ] || [ "$(read_hex "$hda_dir/class" || true)" != "0x040300" ]; then
    echo "ABORT: sibling $EXPECTED_HDA_BDF is not NVIDIA HDA audio (vendor=0x10de, class=0x040300)" >&2
    exit 1
  fi

  local grp_dir="/sys/bus/pci/devices/$EXPECTED_GPU_BDF/iommu_group/devices"
  if [ ! -d "$grp_dir" ]; then
    echo "ABORT: $EXPECTED_GPU_BDF has no IOMMU group" >&2
    exit 1
  fi
  local members
  members="$(ls -1 "$grp_dir" | sort | tr '\n' ' ' | sed 's/ $//')"
  if [ "$members" != "$EXPECTED_GPU_BDF $EXPECTED_HDA_BDF" ]; then
    echo "ABORT: unexpected IOMMU group members for $EXPECTED_GPU_BDF: [$members]" >&2
    exit 1
  fi

  GPU_BDF="$EXPECTED_GPU_BDF"
  HDA_BDF="$EXPECTED_HDA_BDF"
  echo "VERIFIED: GPU=$GPU_BDF (10de:1b81 / 19da:1435) + HDA=$HDA_BDF (10de:10f0), IOMMU group isolated=[$members]"
}

stage_stock_kmods() {
  mkdir -p "$REPO/target/stock-580-kmods"
  local m src
  for m in nvidia nvidia-uvm; do
    src="$(modinfo -n "$m")"
    case "$src" in
      *.zst) zstd -d -f -q "$src" -o "$REPO/target/stock-580-kmods/${m}.ko" ;;
      *.xz)  xz -d -c "$src" > "$REPO/target/stock-580-kmods/${m}.ko" ;;
      *.gz)  gzip -d -c "$src" > "$REPO/target/stock-580-kmods/${m}.ko" ;;
      *)     cp -f "$src" "$REPO/target/stock-580-kmods/${m}.ko" ;;
    esac
  done
  ls -lh "$REPO/target/stock-580-kmods/"
}

verify_grdosija_gpu

if [ "$MODE" = "check" ]; then
  echo "DRY-RUN CHECK PASS (no services stopped, no PCI drivers modified)"
  exit 0
fi

case "$MODE" in
  step2|step3|step2_3|step4) ;;
  *)
    echo "Usage: $0 {check|step2|step3|step2_3|step4}" >&2
    exit 2
    ;;
esac

if [ "$(id -u)" -ne 0 ]; then
  echo "ABORT: run $MODE as root via: sudo systemd-run --unit=gtx1070-${MODE} --wait --collect $0 $MODE" >&2
  exit 1
fi

mkdir -p "$OUT"
LOG="$OUT/${MODE}-run.log"
exec > >(tee "$LOG") 2>&1

if [ "$MODE" = "step3" ] || [ "$MODE" = "step2_3" ]; then
  stage_stock_kmods
fi

restore_host() {
  echo "=== [RESTORE] Returning verified NVIDIA GPU ($GPU_BDF + $HDA_BDF) to stock nvidia + lightdm ==="
  pkill -KILL -f "qemu-system-x86_64.*${GPU_BDF}" 2>/dev/null || true
  local dev
  for dev in "$GPU_BDF" "$HDA_BDF"; do
    if [ "$(read_hex "/sys/bus/pci/devices/$dev/vendor" || true)" != "0x10de" ]; then
      echo "RESTORE_GUARD: refusing to touch non-NVIDIA device $dev" >&2
      continue
    fi
    [ -e "/sys/bus/pci/drivers/vfio-pci/$dev" ] && echo "$dev" > /sys/bus/pci/drivers/vfio-pci/unbind || true
    echo "" > "/sys/bus/pci/devices/$dev/driver_override" || true
  done
  echo "$GPU_BDF" > /sys/bus/pci/drivers/nvidia/bind || true
  echo "$HDA_BDF" > /sys/bus/pci/drivers/snd_hda_intel/bind || true
  systemctl start lightdm.service || true
  echo "=== [RESTORE DONE] ==="
}
trap restore_host EXIT

echo "=== [PREP] Stopping lightdm ==="
systemctl stop lightdm.service
sleep 2

TAG="${GPU_BDF//:/_}"
TAG="${TAG//./_}"

run_step2() {
  local STEP2_CMD
  STEP2_CMD=$(cat <<'GUEST2'
dump_hwmon() {
  local label="$1"
  echo "=== $label ==="
  for d in /sys/bus/pci/devices/"$GPU_BDF"/hwmon/hwmon* /sys/class/hwmon/hwmon*; do
    [ -d "$d" ] || continue
    grep -qiE 'nvdriver|nvidia' "$d/name" 2>/dev/null || continue
    echo "HWMON_DIR=$d name=$(cat "$d/name" 2>/dev/null)"
    for f in "$d"/pwm* "$d"/temp*_input "$d"/temp*_max "$d"/temp*_crit \
             "$d"/in*_input "$d"/power*_average "$d"/power*_cap \
             "$d"/gpc_clock_mhz "$d"/mem_clock_mhz "$d"/gpu_util_pct "$d"/mem_util_pct "$d"/pstate; do
      [ -r "$f" ] && echo "  $(basename "$f")=$(cat "$f" 2>/dev/null || echo ENODATA)"
    done
    break
  done
}

dump_hwmon HWMON_IDLE

echo "=== GA10X_CUDA_SMOKE ==="
timeout 90 python3 /repo/tools/vm/ga10x_cuda_smoke.py
SMOKE_RC=$?
echo "SMOKE_RC=$SMOKE_RC"

echo "=== SM61_CLOCK_PROBE + HWMON_ACTIVE ==="
timeout 45 python3 - <<'PY'
import ctypes, glob, os, time
cu = ctypes.CDLL("libcuda.so.1")
cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
ptx = (
    ".version 6.0\n.target sm_61\n.address_size 64\n"
    ".visible .entry measure_clock(.param .u64 dst) {\n"
    "  .reg .u64 addr, t0, c0, dt, dc, ans;\n"
    "  .reg .u32 rem;\n"
    "  .reg .pred done;\n"
    "  ld.param.u64 addr, [dst];\n"
    "  mov.u32 rem, 1048576;\n"
    "  mov.u64 t0, %globaltimer;\n"
    "  mov.u64 c0, %clock64;\n"
    "L: mov.u64 dt, %globaltimer; sub.u64 dt, dt, t0;\n"
    "  setp.ge.u64 done, dt, 4000000; @done bra F;\n"
    "  sub.u32 rem, rem, 1; setp.eq.u32 done, rem, 0; @!done bra L;\n"
    "F: mov.u64 dc, %clock64; sub.u64 dc, dc, c0;\n"
    "  mov.u64 ans, 42;\n"
    "  st.global.u64 [addr], dc; st.global.u64 [addr+8], dt; st.global.u64 [addr+16], ans;\n"
    "  ret;\n}\n"
).encode() + b"\x00"
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
assert cu.cuModuleLoadData(ctypes.byref(mod), ptx) == 0
assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"measure_clock") == 0
d_out = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(d_out), 24) == 0
args = (ctypes.c_void_p * 1)(ctypes.addressof(d_out))
buf = (ctypes.c_uint64 * 3)()
for i in range(10):
    if i > 0:
        time.sleep(0.35)
    assert cu.cuMemsetD8_v2(d_out, 0, 24) == 0
    assert cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    assert cu.cuMemcpyDtoH_v2(buf, d_out, 24) == 0
    assert buf[0] > 0 and buf[1] >= 4000000 and buf[2] == 42, f"bad sample {list(buf)}"
    print(f"CLOCK_SAMPLE {i+1}: cycles={buf[0]} ns={buf[1]} MHz={buf[0]*1000.0/buf[1]:.3f}", flush=True)
for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
    try:
        name = open(f"{d}/name").read().strip()
    except OSError:
        continue
    if "nvdriver" not in name.lower() and "nvidia" not in name.lower():
        continue
    print(f"HWMON_ACTIVE {d} ({name}):", flush=True)
    for pat in (
        "pwm*", "temp*_input", "temp*_max", "temp*_crit",
        "in*_input", "power*_average", "power*_cap",
        "gpc_clock_mhz", "mem_clock_mhz", "gpu_util_pct", "mem_util_pct", "pstate",
    ):
        for p in sorted(glob.glob(f"{d}/{pat}")):
            try:
                val = open(p).read().strip()
            except OSError as exc:
                val = f"ERR({exc.errno})"
            print(f"  {os.path.basename(p)}={val}", flush=True)
cu.cuMemFree_v2(d_out)
cu.cuModuleUnload(mod)
cu.cuCtxDestroy_v2(ctx)
print("CLOCK_PROBE_PASS", flush=True)
PY
CLK_RC=$?
echo "CLK_RC=$CLK_RC"
[ "$SMOKE_RC" -eq 0 ] && [ "$CLK_RC" -eq 0 ]
GUEST2
)

  echo "=== [STEP 2: RUST COMPUTE + HWMON + CLOCK on $GPU_BDF] ==="
  set +e
  python3 "$REPO/tools/vm/run_vfio_guest.py" \
    --bdf "$GPU_BDF" \
    --driver rust \
    --rombar-off \
    --timeout 150 \
    --modparams "gp104_runtime_boost=1 gp10x_boost3=1 gp10x_fan_pmu=1" \
    --cmd "$STEP2_CMD"
  local rc=$?
  set -e
  echo "=== [STEP 2 DONE] rc=$rc ==="
  cp -f "$REPO/reports/vfio-guest-${TAG}-rust.log" "$OUT/step2-compute.log" || true
  cp -f "$REPO/reports/vfio-guest-${TAG}-rust.json" "$OUT/step2-compute.json" || true
}

run_step3() {
  local PRE_MMIO STEP3_CMD
  PRE_MMIO=$(cat <<'PRE3'
for dep in $(/usr/bin/modinfo -F depends /repo/target/stock-580-kmods/nvidia.ko /repo/target/stock-580-kmods/nvidia-uvm.ko 2>/dev/null | tr ',' ' ' | sort -u); do
  case "$dep" in
    ""|nvidia*) continue ;;
  esac
  /usr/bin/modprobe "$dep" 2>/dev/null || true
done
mount -t tracefs tracefs /sys/kernel/tracing 2>/dev/null || true
echo 131072 > /sys/kernel/tracing/buffer_size_kb
echo mmiotrace > /sys/kernel/tracing/current_tracer
( /usr/bin/cat /sys/kernel/tracing/trace_pipe & echo $! > /tmp/trace_cat.pid; wait ) | /usr/bin/zstd -1 -q -f -o /repo/target/gtx1070-cold-mmiotrace.txt.zst &
echo $! > /tmp/trace_zstd.pid
echo "MARK: PRE_INSMOD" > /sys/kernel/tracing/trace_marker
echo "PRE_MMIO_OK tracer=$(cat /sys/kernel/tracing/current_tracer)"
PRE3
)

  STEP3_CMD=$(cat <<'GUEST3'
echo "MARK: POST_INSMOD" > /sys/kernel/tracing/trace_marker
nvidia-smi --query-gpu=name,vbios_version,pstate,clocks.gr,clocks.mem --format=csv
echo "MARK: PRE_CUDA_P0" > /sys/kernel/tracing/trace_marker
timeout 120 python3 - <<'PY'
import ctypes, subprocess, time
cu = ctypes.CDLL("libcuda.so.1")
cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
ptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(ptr), 1 << 20) == 0
print("STOCK_CUDA_CTX_OK", flush=True)
time.sleep(1.5)
subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.gr,clocks.mem", "--format=csv"], check=False)
time.sleep(1.5)
cu.cuMemFree_v2(ptr)
cu.cuCtxDestroy_v2(ctx)
PY
ST_RC=$?
echo "MARK: POST_CUDA_P0" > /sys/kernel/tracing/trace_marker
echo nop > /sys/kernel/tracing/current_tracer
sleep 1
kill "$(cat /tmp/trace_cat.pid 2>/dev/null)" 2>/dev/null || true
wait "$(cat /tmp/trace_zstd.pid 2>/dev/null)" 2>/dev/null || true
sync
echo "=== TRACE_STATS ==="
cat /sys/kernel/tracing/per_cpu/cpu0/stats 2>/dev/null || true
ls -lh /repo/target/gtx1070-cold-mmiotrace.txt.zst
/usr/bin/zstd -t /repo/target/gtx1070-cold-mmiotrace.txt.zst && echo "TRACE_ZST_OK"
[ "$ST_RC" -eq 0 ]
GUEST3
)

  echo "=== [STEP 3: STOCK COLD MMIOTRACE on $GPU_BDF] ==="
  set +e
  python3 "$REPO/tools/vm/run_vfio_guest.py" \
    --bdf "$GPU_BDF" \
    --driver stock \
    --rombar-off \
    --timeout 360 \
    --pre-insmod-cmd "$PRE_MMIO" \
    --cmd "$STEP3_CMD"
  local rc=$?
  set -e
  echo "=== [STEP 3 DONE] rc=$rc ==="
  cp -f "$REPO/reports/vfio-guest-${TAG}-stock.log" "$OUT/step3-cold-stock.log" || true
  cp -f "$REPO/reports/vfio-guest-${TAG}-stock.json" "$OUT/step3-cold-stock.json" || true
}

run_step4() {
  local STEP4_CMD
  STEP4_CMD=$(cat <<'GUEST4'
run_bw_and_clock() {
  local phase="$1"
  echo "=== FULL_SPEED_${phase} ==="
  timeout 45 python3 - "$phase" <<'PY'
import ctypes, glob, os, sys, time
phase = sys.argv[1]
cu = ctypes.CDLL("libcuda.so.1")
cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
cu.cuMemcpyDtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
ptx = (
    ".version 6.0\n.target sm_61\n.address_size 64\n"
    ".visible .entry measure_clock(.param .u64 dst) {\n"
    "  .reg .u64 addr, t0, c0, dt, dc, ans;\n"
    "  .reg .u32 rem;\n"
    "  .reg .pred done;\n"
    "  ld.param.u64 addr, [dst];\n"
    "  mov.u32 rem, 1048576;\n"
    "  mov.u64 t0, %globaltimer;\n"
    "  mov.u64 c0, %clock64;\n"
    "L: mov.u64 dt, %globaltimer; sub.u64 dt, dt, t0;\n"
    "  setp.ge.u64 done, dt, 4000000; @done bra F;\n"
    "  sub.u32 rem, rem, 1; setp.eq.u32 done, rem, 0; @!done bra L;\n"
    "F: mov.u64 dc, %clock64; sub.u64 dc, dc, c0;\n"
    "  mov.u64 ans, 42;\n"
    "  st.global.u64 [addr], dc; st.global.u64 [addr+8], dt; st.global.u64 [addr+16], ans;\n"
    "  ret;\n}\n"
).encode() + b"\x00"

assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
assert cu.cuModuleLoadData(ctypes.byref(mod), ptx) == 0
assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"measure_clock") == 0
d_out = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(d_out), 24) == 0
args = (ctypes.c_void_p * 1)(ctypes.addressof(d_out))
buf = (ctypes.c_uint64 * 3)()

# Let Boost 3.0 settle to 1987 MHz while measuring live %clock64
for i in range(6):
    if i > 0:
        time.sleep(0.35)
    assert cu.cuMemsetD8_v2(d_out, 0, 24) == 0
    assert cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    assert cu.cuMemcpyDtoH_v2(buf, d_out, 24) == 0
    assert buf[0] > 0 and buf[1] >= 4000000 and buf[2] == 42
    print(f"{phase}_CLOCK {i+1}: MHz={buf[0]*1000.0/buf[1]:.3f}", flush=True)

# 256 MiB VRAM D2D bandwidth benchmark (20x copies = 10.24 GiB total R+W traffic)
sz = 256 << 20
iters = 20
d_src, d_dst = ctypes.c_uint64(), ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(d_src), sz) == 0
assert cu.cuMemAlloc_v2(ctypes.byref(d_dst), sz) == 0
assert cu.cuMemsetD8_v2(d_src, 0x5a, sz) == 0
stream, ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
assert cu.cuStreamCreate(ctypes.byref(stream), 0) == 0
assert cu.cuEventCreate(ctypes.byref(ev0), 0) == 0
assert cu.cuEventCreate(ctypes.byref(ev1), 0) == 0
assert cu.cuMemcpyDtoDAsync_v2(d_dst, d_src, sz, stream) == 0
assert cu.cuStreamSynchronize(stream) == 0
assert cu.cuEventRecord(ev0, stream) == 0
for _ in range(iters):
    assert cu.cuMemcpyDtoDAsync_v2(d_dst, d_src, sz, stream) == 0
assert cu.cuEventRecord(ev1, stream) == 0
assert cu.cuStreamSynchronize(stream) == 0
ms = ctypes.c_float()
assert cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1) == 0
gbs = (2.0 * sz * iters) / (ms.value * 1e6)
print(f"{phase}_VRAM_D2D: 256MiBx{iters} elapsed_ms={ms.value:.3f} bw={gbs:.2f} GB/s", flush=True)

# Dump active hwmon while at P0
for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
    try:
        name = open(f"{d}/name").read().strip()
    except OSError:
        continue
    if "nvdriver" not in name.lower() and "nvidia" not in name.lower():
        continue
    print(f"{phase}_HWMON {d} ({name}):", flush=True)
    for pat in ("pwm*", "temp*_input", "in*_input", "power*_average", "gpc_clock_mhz", "mem_clock_mhz"):
        for p in sorted(glob.glob(f"{d}/{pat}")):
            try:
                val = open(p).read().strip()
            except OSError as exc:
                val = f"ERR({exc.errno})"
            print(f"  {os.path.basename(p)}={val}", flush=True)

cu.cuEventDestroy_v2(ev0)
cu.cuEventDestroy_v2(ev1)
cu.cuStreamDestroy_v2(stream)
cu.cuMemFree_v2(d_src)
cu.cuMemFree_v2(d_dst)
cu.cuMemFree_v2(d_out)
cu.cuModuleUnload(mod)
cu.cuCtxDestroy_v2(ctx)
print(f"{phase}_PASS", flush=True)
PY
}

run_bw_and_clock COLD_OPEN1
RC1=$?
echo "RC1=$RC1"

run_bw_and_clock WARM_REOPEN2
RC2=$?
echo "RC2=$RC2"

echo "=== STEP4_GA10X_CUDA_SMOKE (FULL SPEED 1987 MHz SM / 4104 MHz MCLK) ==="
timeout 90 python3 /repo/tools/vm/ga10x_cuda_smoke.py
RC3=$?
echo "RC3=$RC3"

[ "$RC1" -eq 0 ] && [ "$RC2" -eq 0 ] && [ "$RC3" -eq 0 ]
GUEST4
)

  echo "=== [STEP 4: FULL-SPEED COLD+WARM 4104 MHz MCLK + 1987 MHz SM on $GPU_BDF] ==="
  set +e
  python3 "$REPO/tools/vm/run_vfio_guest.py" \
    --bdf "$GPU_BDF" \
    --driver rust \
    --rombar-off \
    --timeout 180 \
    --modparams "gp104_runtime_boost=1 gp10x_boost3=1 gp10x_fan_pmu=1 gp10x_mclk_p0=3" \
    --cmd "$STEP4_CMD"
  local rc=$?
  set -e
  echo "=== [STEP 4 DONE] rc=$rc ==="
  cp -f "$REPO/reports/vfio-guest-${TAG}-rust.log" "$OUT/step4-full-speed.log" || true
  cp -f "$REPO/reports/vfio-guest-${TAG}-rust.json" "$OUT/step4-full-speed.json" || true
}

case "$MODE" in
  step2)
    run_step2
    tar -czf "$OUT/step2-logs.tar.gz" -C "$OUT" step2-run.log step2-compute.log step2-compute.json 2>/dev/null || true
    ls -lh "$OUT/step2-logs.tar.gz" 2>/dev/null || true
    ;;
  step3)
    run_step3
    tar -czf "$OUT/step3-logs.tar.gz" -C "$OUT" step3-run.log step3-cold-stock.log step3-cold-stock.json 2>/dev/null || true
    ls -lh "$OUT/step3-logs.tar.gz" "$REPO/target/gtx1070-cold-mmiotrace.txt.zst" 2>/dev/null || true
    ;;
  step2_3)
    run_step2
    run_step3
    tar -czf "$OUT/step2_3-logs.tar.gz" -C "$OUT" \
      step2_3-run.log step2-compute.log step2-compute.json step3-cold-stock.log step3-cold-stock.json 2>/dev/null || true
    ls -lh "$OUT/step2_3-logs.tar.gz" "$REPO/target/gtx1070-cold-mmiotrace.txt.zst" 2>/dev/null || true
    ;;
  step4)
    run_step4
    tar -czf "$OUT/step4-logs.tar.gz" -C "$OUT" step4-run.log step4-full-speed.log step4-full-speed.json 2>/dev/null || true
    ls -lh "$OUT/step4-logs.tar.gz" 2>/dev/null || true
    ;;
esac
