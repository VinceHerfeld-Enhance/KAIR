#!/bin/bash
# Submit the arm-R full run as a chain of links (login node; light: sbatch only).
# Usage: submit_full.sh t3 <n_links>   -> n links of qos_gpu_h100-t3, 20:00:00 each, chained with afterany
#        submit_full.sh t4             -> one qos_gpu_h100-t4 job (100 h max), no chaining
# Each link resumes from the run's last checkpoint (saved every 5000 updates): a t3 link boundary loses the
# updates since the last save (at most 4999).
set -eu
J=/linkhome/rech/gennip01/ura93tx/Research/KAIR_mergeland/jz_jobs
MODE=${1:?t3|t4}
if [ "$MODE" = t4 ]; then
  sbatch --parsable --qos=qos_gpu_h100-t4 --time=99:59:00 $J/full_link.slurm 0
  exit 0
fi
N=${2:?number of links}
DEP=""
for i in $(seq 0 $((N - 1))); do
  ID=$(sbatch --parsable --qos=qos_gpu_h100-t3 --time=20:00:00 $DEP $J/full_link.slurm $i)
  echo "link $i: job $ID"
  DEP="--dependency=afterany:$ID"
done
