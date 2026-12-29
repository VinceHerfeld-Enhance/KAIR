"""DDP data-sharding check, launched like the trainer (srun idr_accelerate ... --opt X). Builds the train DataLoader
with main_train_elvsr's own kwargs and seeding (set_seed(seed + rank)), prepares it with Accelerate exactly as the
trainer does, and draws ONE FULL EPOCH of SAMPLE INDICES (the dataset is wrapped so no frame is decoded).
Pass: per-rank batch size = global / world_size; the ranks' index sets are disjoint and their union covers the dataset
up to the drop_last remainder (= one permutation sharded across ranks, not independent per-rank shuffles); the second
epoch's order differs from the first. Prints PASS / FAIL on rank 0."""
import argparse
import os
import sys

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.getcwd())
import main_train_elvsr as M  # noqa: E402
from data.select_dataset import define_Dataset  # noqa: E402
from utils import utils_option as option  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--opt", required=True)
args = ap.parse_args()
opt = option.parse(args.opt, is_train=True)
acc = Accelerator()
rank, ws = acc.process_index, acc.num_processes
set_seed(opt["train"]["manual_seed"] + rank)
dopt = opt["datasets"]["train"]
ds = define_Dataset(dopt)


class Idx(Dataset):
    def __len__(self):
        return len(ds)

    def __getitem__(self, i):
        return i


dopt["_num_samples"] = len(ds)
kw = M._build_dataloader_kwargs(dopt, opt["train"].get("runtime", {}), phase="train", world_size=ws)
kw = {k: v for k, v in kw.items() if k not in ("worker_init_fn", "persistent_workers", "prefetch_factor")}
kw["num_workers"] = 0
loader = acc.prepare(DataLoader(Idx(), **kw))
loader_t = type(loader).__name__


def epoch(e):
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(e)
    return [b.cpu().tolist() for b in loader]


got0, got1 = epoch(0), epoch(1)
allr = acc.gather_for_metrics([[got0, got1]], use_gather_object=True)
if rank == 0:
    gb = dopt["dataloader_batch_size"]
    print(f"loader {loader_t}, world_size {ws}, per-rank batch {kw['batch_size']} (global {gb}), dataset {len(ds)}")
    for r, (g0, _) in enumerate(allr):
        print(f"rank {r}: {len(g0)} batches, first {g0[:3]}")
    sets = [set(x for b in g0 for x in b) for g0, _ in allr]
    n_idx = sum(len(b) for g0, _ in allr for b in g0)
    union = set().union(*sets)
    overlap = sum(len(a & b) for i, a in enumerate(sets) for b in sets[i + 1:])
    covered = len(ds) - len(union)
    same_order = all(g0 == g1 for g0, g1 in allr)
    # Accelerate's even_batches may repeat up to one global batch at the epoch end so all ranks step equally.
    ok = (len(allr) == ws and kw["batch_size"] * ws == gb and overlap <= gb and n_idx - len(union) <= gb
          and covered < 2 * gb and not same_order)
    print(("PASS" if ok else "FAIL") + f": cross-rank overlap {overlap}, indices drawn {n_idx}, distinct {len(union)}, "
          f"not covered {covered} (< 2 x global batch {gb}; overlap / repeats allowed <= {gb}: even_batches), epoch-1 order == epoch-0: {same_order}")
