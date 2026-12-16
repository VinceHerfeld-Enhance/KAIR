# Prints the LR as KAIR's scheduler computes it (basicsr CosineAnnealingRestartLR, stepped to the absolute update
# as model_base does) at 0 / 25 / 50 / 75 / 100 % of total_iter, and the save/val intervals. Usage: lrcheck.py <opt.json>
import json
import sys

import torch
from basicsr.models.lr_scheduler import CosineAnnealingRestartLR

t = json.load(open(sys.argv[1]))["train"]
p = torch.nn.Parameter(torch.zeros(1))
o = torch.optim.AdamW([p], lr=t["G_optimizer_lr"], betas=t["G_optimizer_betas"], weight_decay=t["G_optimizer_wd"])
s = CosineAnnealingRestartLR(
    o, periods=t["G_scheduler_periods"], restart_weights=t["G_scheduler_restart_weights"], eta_min=t["G_scheduler_eta_min"]
)
T = t["total_iter"]
print(f"total_iter {T} optimizer updates, periods {t['G_scheduler_periods']}, eta_min {t['G_scheduler_eta_min']}")
for n in (0, T // 4, T // 2, 3 * T // 4, T):
    s.step(n)
    print(f"LR at optimizer update {n:>7d} ({100 * n / T:5.1f} %): {s.get_last_lr()[0]:.6e}")
print(
    f"checkpoint_test (validation) every {t['checkpoint_test']} iterations, checkpoint_save every {t['checkpoint_save']}, "
    f"print every {t['checkpoint_print']}"
)
