#!/bin/bash
#SBATCH --job-name=armR_smoke
#SBATCH --account=xpf@h100
#SBATCH -C h100
#SBATCH --partition=gpu_p6
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=/linkhome/rech/gennip01/ura93tx/storage/rvrt_fr/armR_smoke.%j.out
# Arm R (visown) smoke, 2 GPUs DDP (srun idr_accelerate main_train_elvsr.py, as KAIR/ddp_train.sh):
#  0. code / import provenance, converted-init marker + md5, resolved-option diff vs stvsr_pairin_visown_ft, LR at
#     0 / 37500 / 75000 from KAIR's scheduler (JZ basicsr), DDP sharding check (one epoch of sample indices).
#  1. step-0 validation (jz_armR_visown_75k_step0val: total_iter 1, no update).
#  2. smoke (jz_armR_visown_75k_smoke: 299 updates, save + full val at 100 and 200 (mid-run) and 300, print 20).
#  3. gates (gate_smoke.py): traceback/OOM, keys (missing = exactly the 16 encoder.flow_refiner.*), NaN/inf,
#     smoke val >= step-0 val - 10 dB, fr_d_* logged, 200_G.pth saved.
set -u
source /linkhome/rech/gennip01/ura93tx/Research/KAIR_mergeland/jz_jobs/env.sh
show_code
SC=$S/KAIR_experiments_smoke
Z=$SC/${RUN}_step0val
SM=$SC/${RUN}_smoke
for d in "$Z" "$SM"; do [ -e "$d" ] && { echo "run dir $d exists: not fresh, refusing"; exit 1; }; done
mkdir -p "$SC"  # the smoke root did not exist on JZ: job 625047 could not open its stdout files there
if [ -f "$MARKER" ]; then echo "marker: $(cat $MARKER)"
elif [ -f "$MARKER_TF32" ]; then echo "accepted-TF32 marker:"; cat "$MARKER_TF32"
else echo "no conversion marker ($MARKER or $MARKER_TF32)"; exit 1; fi
md5sum $INIT
SUM=$S/rvrt_fr/visown_init_tensor_md5.json
[ -f "$SUM" ] || python $KW/jz_jobs/ckpt_summary.py $INIT $SUM
cd $KW
python - "$O/stvsr_pairin_visown_ft.json" "$O/${RUN}.json" "$O/${RUN}_smoke.json" "$O/${RUN}_step0val.json" <<'PY'
import json, sys
def flat(d, p=""):
    o = {}
    for k, v in d.items():
        o.update(flat(v, p + k + ".") if isinstance(v, dict) else {p + k: v})
    return o
ref = flat(json.load(open(sys.argv[1])))
for f in sys.argv[2:]:
    new = flat(json.load(open(f)))
    print(f"== {f} vs stvsr_pairin_visown_ft.json")
    for k in sorted(set(ref) | set(new)):
        if ref.get(k, "<absent>") != new.get(k, "<absent>") and k != "_comment":
            print(f"   {k}: {ref.get(k, '<absent>')!r} -> {new.get(k, '<absent>')!r}")
print("reasons (_comment of the full option):", json.load(open(sys.argv[2]))["_comment"])
from basicsr.models.lr_scheduler import CosineAnnealingRestartLR
import basicsr, torch
t = json.load(open(sys.argv[2]))["train"]
p = torch.nn.Parameter(torch.zeros(1))
o = torch.optim.AdamW([p], lr=t["G_optimizer_lr"], betas=t["G_optimizer_betas"])
s = CosineAnnealingRestartLR(o, periods=t["G_scheduler_periods"], restart_weights=t["G_scheduler_restart_weights"],
                             eta_min=t["G_scheduler_eta_min"])
print("basicsr", basicsr.__file__)
for n in (0, 1, 18750, 37500, 56250, 74999, 75000):
    s.step(n)
    print(f"LR at update {n}: {o.param_groups[0]['lr']:.4e}")
PY
echo "==== DDP sharding check $(date)"
srun idr_accelerate $KW/jz_jobs/check_ddp_sampler.py --opt $O/${RUN}_smoke.json 2>&1 | grep -v -i warn | tail -8
echo "==== 1. step-0 val $(date)"
srun idr_accelerate $KW/main_train_elvsr.py --opt $O/${RUN}_step0val.json > $SC/${RUN}_step0val.stdout 2>&1
echo "step0val rc=$?"
echo "==== 2. smoke $(date)"
srun idr_accelerate $KW/main_train_elvsr.py --opt $O/${RUN}_smoke.json > $SC/${RUN}_smoke.stdout 2>&1
echo "smoke rc=$? $(date)"
grep -n -A15 Traceback $SC/${RUN}_smoke.stdout | head -40
echo "==== resolved option saved by KAIR (smoke):"
ls $SM/options/
echo "==== 3. gates"
python $KW/jz_jobs/gate_smoke.py $Z $SC/${RUN}_step0val.stdout $SM $SC/${RUN}_smoke.stdout 16
G=$?
echo "gate rc=$G"
[ "$G" = 0 ] && echo "smoke job $SLURM_JOB_ID passed $(date)" > $S/rvrt_fr/armR_smoke.PASSED
grep -E "find_unused|unused param|static_graph|mark a variable ready" $SC/${RUN}_smoke.stdout | head -5
