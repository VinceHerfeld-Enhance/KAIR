"""Smoke gates for the arm-R run (catch BROKEN runs only, no closeness-to-baseline test):
  1. no Traceback / CUDA out of memory in either run's stdout;
  2. key differences at load: missing keys exactly encoder.flow_refiner.* (all of the network's refiner keys), no
     unexpected key (step-0 val and smoke both load the init);
  3. no NaN / inf value in the smoke's iteration log lines;
  4. smoke val PSNR >= step-0 val PSNR - 10 dB;
  5. fr_d_* (arm-R logs) present in the smoke's iteration lines; the 200_G.pth checkpoint exists (mid-run save);
  6. the smoke has >= 2 validation lines (mid-run val ran) and its stdout shows no NCCL watchdog timeout.
Also prints, for the report: lr / fr_d_* / fr_export_diff per print step, the step-time / peak-memory lines.
Usage: python gate_smoke.py <step0 run dir> <step0 stdout> <smoke run dir> <smoke stdout> <expected refiner key count>
Exit 0 = PASS."""
import os
import re
import sys

z_dir, z_out, s_dir, s_out, n_ref = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
fails = []


def read(p):
    return open(p, errors="replace").read() if os.path.exists(p) else ""


def key_sections(txt):
    """Parse ModelELVSR._print_different_keys_loading output (first occurrence: rank 0 and 1 print the same)."""
    if "Current net - loaded net:" not in txt:
        return set(), set(), False
    after = txt.split("Current net - loaded net:", 1)[1]
    cur, rest = after.split("Loaded net - current net:", 1)
    miss = {ln.strip() for ln in cur.splitlines() if ln.startswith("  ")}
    unexp = set()
    for ln in rest.splitlines()[1:]:
        if not ln.startswith("  "):
            break
        unexp.add(ln.strip())
    return miss, unexp, True


for name, d, out in (("step0val", z_dir, z_out), ("smoke", s_dir, s_out)):
    txt = read(out)
    log = read(os.path.join(d, "train.log"))
    if not txt:
        fails.append(f"{name}: no stdout {out}")
    if "Traceback" in txt or "out of memory" in txt.lower():
        fails.append(f"{name}: Traceback / OOM in {out}")
    miss, unexp, found = key_sections(txt)
    if not found:
        fails.append(f"{name}: no key-difference listing (init not loaded with G_param_strict false?)")
    bad = sorted(k for k in miss if not k.startswith("encoder.flow_refiner."))
    if bad or unexp or len(miss) != n_ref:
        fails.append(f"{name}: missing {sorted(miss)} (expected {n_ref} encoder.flow_refiner.*), unexpected {sorted(unexp)}")
    print(f"{name}: missing {len(miss)} keys, all encoder.flow_refiner.*: {not bad}; unexpected {sorted(unexp)}")

psnr = {}
for name, d in (("step0val", z_dir), ("smoke", s_dir)):
    m = re.findall(r"Average PSNR: ([0-9.]+) dB; PSNR_Y: ([0-9.]+) dB", read(os.path.join(d, "train.log")))
    if not m:
        fails.append(f"{name}: no validation line")
    else:
        psnr[name] = (float(m[-1][0]), float(m[-1][1]))
        print(f"{name}: val PSNR {m[-1][0]} dB, PSNR_Y {m[-1][1]} dB")
for ln in read(os.path.join(z_dir, "train.log")).splitlines() + read(os.path.join(s_dir, "train.log")).splitlines():
    if "(val):" in ln:
        print(ln.split("> ", 1)[-1] if "> " in ln else ln)
if len(psnr) == 2 and psnr["smoke"][0] < psnr["step0val"][0] - 10:
    fails.append(f"smoke val {psnr['smoke'][0]} < step-0 val {psnr['step0val'][0]} - 10 dB")

slog = read(os.path.join(s_dir, "train.log"))
iters = [ln for ln in slog.splitlines() if "<epoch:" in ln and "lr:" in ln]
if not iters:
    fails.append("smoke: no iteration log line")
for ln in iters:
    if re.search(r":\s*-?(nan|inf)\b", ln, re.I):
        fails.append(f"smoke: non-finite value: {ln.strip()}")
    it = re.search(r"iter:\s*([\d,]+)", ln).group(1)
    vals = dict(re.findall(r"(lr|G_loss|fr_d_\w+|fr_export_diff):\s*([-0-9.e+naif]+)", ln))
    print(f"iter {it}: " + " ".join(f"{k} {v}" for k, v in vals.items()))
if iters and not all("fr_d_backward_1" in ln for ln in iters):
    fails.append("smoke: fr_d_* missing from iteration lines")
for ln in slog.splitlines():
    if "wall:" in ln:
        print(ln.split("> ", 1)[-1] if "> " in ln else ln)
if len(re.findall(r"Average PSNR", slog)) < 2:
    fails.append("smoke: fewer than 2 validation lines (no mid-run validation)")
for name, out in (("step0val", z_out), ("smoke", s_out)):
    if "Watchdog caught collective operation timeout" in read(out):
        fails.append(f"{name}: NCCL watchdog timeout in {out}")
if not os.path.exists(os.path.join(s_dir, "models", "200_G.pth")):
    fails.append("smoke: models/200_G.pth missing")

print("GATE " + ("PASS" if not fails else "FAIL"))
for f in fails:
    print("  - " + f)
sys.exit(0 if not fails else 1)
