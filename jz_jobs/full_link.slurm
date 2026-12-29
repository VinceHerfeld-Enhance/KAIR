#!/bin/bash
#SBATCH --job-name=armR_full
#SBATCH --account=xpf@h100
#SBATCH -C h100
#SBATCH --partition=gpu_p6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --hint=nomultithread
#SBATCH --output=/linkhome/rech/gennip01/ura93tx/storage/rvrt_fr/armR_full.%j.out
# One link of the arm-R (visown) full run jz_armR_visown_75k (qos and time given by submit_full.sh).
# Usage: sbatch [--qos ... --time ...] full_link.slurm <link index>
#   link 0: refuses an existing run dir (fresh run) and needs the smoke gate marker;
#   link >= 1: needs the run dir; KAIR resumes from the last N_G.pth / N_optimizerG.pth in it by itself
#   (find_last_checkpoint), the LR is re-derived from the absolute step (model_base.update_learning_rate).
#   Any link exits at once if the last checkpoint already reached total_iter.
set -u
LINK=${1:?link index}
source /linkhome/rech/gennip01/ura93tx/Research/KAIR_mergeland/jz_jobs/env.sh
echo "link $LINK on $(hostname), job $SLURM_JOB_ID, $(date)"
show_code
RD=$S/KAIR_experiments/$RUN
OPT=$O/$RUN.json
TOTAL=$(python -c "import json; print(json.load(open('$OPT'))['train']['total_iter'])")
if [ "$LINK" = 0 ]; then
  [ -e "$RD" ] && { echo "run dir $RD exists: link 0 must start a fresh run, refusing"; exit 1; }
  [ -f "$S/rvrt_fr/armR_smoke.PASSED" ] || { echo "no smoke gate marker"; exit 1; }
else
  [ -d "$RD/models" ] || { echo "no run dir $RD/models to resume"; exit 1; }
fi
LAST=0
if [ -d "$RD/models" ]; then
  for f in "$RD"/models/*_G.pth; do
    [ -e "$f" ] || continue
    n=$(basename "$f" _G.pth); [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt "$LAST" ] && LAST=$n
  done
fi
echo "last checkpoint: $LAST / $TOTAL"
[ "$LAST" -ge "$TOTAL" ] && { echo "run already complete, nothing to do"; exit 0; }
md5sum $INIT
cd $KW
srun idr_accelerate $KW/main_train_elvsr.py --opt $OPT
echo "train rc=$? $(date)"
grep -E "Average PSNR" $RD/train.log | tail -3
