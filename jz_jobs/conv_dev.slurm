#!/bin/bash
#SBATCH --job-name=armR_conv
#SBATCH --account=xpf@h100
#SBATCH -C h100
#SBATCH --partition=gpu_p6
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=/linkhome/rech/gennip01/ura93tx/storage/rvrt_fr/armR_conv.%j.out
# 1. convert_visown_init.py (unmodified, KAIR c5d34e0) with JZ copies of both options -> $INIT + $MARKER (written
#    only if all its checks pass); tensor-level md5 summary of $INIT for comparison with abaca's file.
# 2. arm-R GPU tests (VSR test/test_rvrt_flow_refine.py, real deform_attn + RAFT).
set -u
source /linkhome/rech/gennip01/ura93tx/Research/KAIR_mergeland/jz_jobs/env.sh
show_code
md5sum $CKPT_CR
[ -e "$INIT" ] && { echo "refusing to overwrite existing $INIT"; exit 1; }
cd $KW
echo "==== 1. conversion $(date)"
python scripts/stvsr/convert_visown_init.py --old-opt $O/jz_conv_old_cr_pairin_500k.json \
  --new-opt $O/jz_conv_new_visown_ft.json --ckpt $CKPT_CR --out $INIT --marker $MARKER \
  --val-root $S/datasets/Adobe240/Adobe240_val --clip IMG_0012 --n-lr 6 --crop 64
echo "convert rc=$?"
if [ -f "$MARKER" ]; then
  cat $MARKER
  python $KW/jz_jobs/ckpt_summary.py $INIT $S/rvrt_fr/visown_init_tensor_md5.json
fi
echo "==== 2. arm-R GPU tests $(date)"
cd $VSRW
RVRT_FR_REAL_OP=1 RVRT_OLD_SRC=$S/rvrt_fr/old_rvrt_cdaec50/src/rvrt/network_rvrt.py \
  python -m pytest test/test_rvrt_flow_refine.py -q -s -p no:warnings -p no:cacheprovider 2>&1 | tail -25
echo "tests rc=${PIPESTATUS[0]} $(date)"
