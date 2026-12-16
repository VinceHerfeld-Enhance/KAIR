# Shared environment of the merged-landing fine-tunes (arms A/B/C; sourced). Same venv and RVRT as cr_pairin_500k and
# visown_ft; VSR = worktree VSR_mergeland (branch merged-landing), KAIR = worktree KAIR_mergeland (branch
# merged-landing = visown-ft fcb78f8 + the merge commits). Init = visown_ft's converted init.
VSRW=/srv/storage/thoth1@storage4.grenoble.grid5000.fr/vherfeld/worktrees/VSR_mergeland
KW=/srv/storage/thoth1@storage4.grenoble.grid5000.fr/vherfeld/worktrees/KAIR_mergeland
INIT=/home/vherfeld/storage/vherfeld/checkpoints/visown_ft_init/cr_pairin_500k_visown_init_G.pth
MARKER=/home/vherfeld/storage/vherfeld/jobs/visown_ft/convert.PASSED
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
case "$cap" in 8.9|12.0) ;; *) echo "GPU compute capability $cap not supported by deform_attn build; aborting"; exit 1;; esac
source /home/vherfeld/venv-py312/bin/activate
export PYTHONPATH=$VSRW/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR=/home/vherfeld/torch_ext_mlft_${OAR_JOB_ID:-x}
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "VSR: $(git -C $VSRW log -1 --oneline) dirty=$(git -C $VSRW status --short --untracked-files=no | grep -v __pycache__ | wc -l)"
echo "KAIR: $(git -C $KW log -1 --oneline) dirty=$(git -C $KW status --short --untracked-files=no | grep -v __pycache__ | wc -l)"
echo "RVRT: $(git -C /home/vherfeld/Research/RVRT log -1 --oneline)"
cd $KW
python3 -c "import vsr.research_models.stvsr_model as a, vsr.research_models.merged_landing as b, vsr.research_models.architectures as c, models.select_network as e, models.model_elvsr as f, importlib.util
for m in (a, b, c, e, f): print('module', m.__name__, m.__file__)
assert a.__file__.startswith('$VSRW/src/'), 'stvsr_model does not resolve to VSR_mergeland'
assert e.__file__.startswith('$KW/'), 'select_network does not resolve to KAIR_mergeland'
print('rvrt spec', importlib.util.find_spec('rvrt'))" || exit 1
