# Shared environment of the visown fine-tune jobs (sourced). Same venv and VSR checkout as cr_pairin_500k and the
# pairin codec fine-tune (VSR worktree VSR_cr500k @ b1dbb3d); KAIR = worktree KAIR_visown_ft (branch visown-ft:
# d8e5670 + the runtime edits that trained cr_pairin_500k, committed, + these files).
VSRW=/srv/storage/thoth1@storage4.grenoble.grid5000.fr/vherfeld/worktrees/VSR_cr500k
KW=/srv/storage/thoth1@storage4.grenoble.grid5000.fr/vherfeld/worktrees/KAIR_visown_ft
J=/home/vherfeld/storage/vherfeld/jobs/visown_ft
INIT=/home/vherfeld/storage/vherfeld/checkpoints/visown_ft_init/cr_pairin_500k_visown_init_G.pth
MARKER=$J/convert.PASSED
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
case "$cap" in 8.9|12.0) ;; *) echo "GPU compute capability $cap not supported by deform_attn build; aborting"; exit 1;; esac
source /home/vherfeld/venv-py312/bin/activate
export PYTHONPATH=$VSRW/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "VSR: $(git -C $VSRW log -1 --oneline) dirty=$(git -C $VSRW status --short --untracked-files=no | wc -l)"
echo "KAIR: $(git -C $KW log -1 --oneline) dirty=$(git -C $KW status --short --untracked-files=no | wc -l)"
cd $KW
python3 -c "import vsr.research_models.stvsr_model as a, vsr.research_models.architectures as b, vsr.utils.splatting as c, vsr.video_models.model_loading_functions as d, models.select_network as e, models.model_elvsr as f
for m in (a, b, c, d, e, f): print('module', m.__name__, m.__file__)"
