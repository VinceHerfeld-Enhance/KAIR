# Arm R (visown) Jean Zay environment: sourced by every jz_jobs/*.slurm. Module init first (sbatch from a non-login
# ssh shell has no `module`; job 620981 failed on it), then the documented order: arch/h100, pytorch-gpu, venv.
[ "$(type -t module)" = function ] || source /etc/profile.d/z_modules.sh
module purge
module load arch/h100
module load pytorch-gpu/py3/2.8.0
H=/linkhome/rech/gennip01/ura93tx
S=$H/storage
source $S/.venv/bin/activate
export PYTHONNOUSERSITE=1
export WANDB_MODE=offline
# Allocator-only (as KAIR's ddp_4_train_chain.sh); no numerical effect.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VSRW=$H/Research/VSR_mergeland
RVW=$H/Research/RVRT_flowrefine
KW=$H/Research/KAIR_mergeland
export PYTHONPATH=$VSRW/src:$RVW/src:$KW
CKPT_CR=$S/checkpoints/cr_pairin_500k_500000_G.pth
INIT=$S/checkpoints/cr_pairin_500k_visown_init_G.pth
MARKER=$S/checkpoints/cr_pairin_500k_visown_init.PASSED
# Written by hand on the coordinator's decision when the converter's only failing check was the TF32 crop bound
# (job 624759: 1.050e-3 vs 1e-3; fp32 at the same-code floor). Never a copy of MARKER.
MARKER_TF32=$S/checkpoints/cr_pairin_500k_visown_init.convert.ACCEPTED_TF32
O=$KW/options/stvsr
RUN=jz_armR_visown_75k
show_code() {
  for r in "$VSRW" "$RVW" "$KW"; do
    echo "== $r $(git -C $r rev-parse HEAD) $(git -C $r rev-parse --abbrev-ref HEAD)"
    git -C $r status --short --untracked-files=no | grep -v -e __pycache__ -e egg-info
  done
  python -c "import vsr, rvrt.network_rvrt as r, vsr.research_models.stvsr_model as m, models.select_network as k; print('vsr.__path__', list(vsr.__path__)); print('stvsr_model', m.__file__); print('rvrt', r.__file__); print('select_network', k.__file__)"
}
