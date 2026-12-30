"""Generate the arm-R (visown) Jean Zay option JSONs. Run from the KAIR root:
    python jz_jobs/make_armR_opts.py <resolved cr_pairin_500k option json (cr_pairin_500k_261127_115714.json)>

Writes (options/stvsr/):
  jz_conv_old_cr_pairin_500k.json  resolved cr_pairin_500k option, JZ data paths + root      } inputs of
  jz_conv_new_visown_ft.json       stvsr_pairin_visown_ft.json, same JZ data paths + root   } convert_visown_init.py
  jz_armR_visown_75k{,_smoke,_step0val}.json   the arm-R run (RON) and its smoke / step-0 validation
The two conversion inputs differ from their originals ONLY in data / checkpoint paths and path.root (identical in
both), so convert_visown_init.py's unmodified config check sees exactly the visown_ft change set.
RON = stvsr_pairin_visown_ft + every change in CHANGES (key, value, reason), also written into its _comment."""
import copy
import json
import re
import sys

J = "/linkhome/rech/gennip01/ura93tx/storage"
D = J + "/datasets/Adobe240"
CONV_INIT = J + "/checkpoints/cr_pairin_500k_visown_init_G.pth"
DATA = {
    "datasets.train.dataroot_gt": D + "/Adobe240_split/lmdb/train_hr.lmdb",
    "datasets.train.dataroot_lq": D + "/Adobe240_split/lmdb/train_lr.lmdb",
    "datasets.train.meta_info_file": D + "/Adobe240_split/meta_info_Adobe240_train_GT.txt",
    "datasets.test.dataroot_gt": D + "/Adobe240_val/hr",
    "datasets.test.dataroot_lq": D + "/Adobe240_val/lr",
    "datasets.test.test_list_dir": D + "/Adobe240_val/val_list",
    "path.root": J + "/KAIR_experiments",
}


def put(d, dotted, v):
    ks = dotted.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = v


cr = json.loads(re.sub(r"(?m)^\s*//.*$", "", open(sys.argv[1]).read()))
vis = json.load(open("options/stvsr/stvsr_pairin_visown_ft.json"))

old = copy.deepcopy(cr)
new = copy.deepcopy(vis)
for k, v in DATA.items():
    put(old, k, v)
    put(new, k, v)
put(new, "path.pretrained_netG", CONV_INIT)
json.dump(old, open("options/stvsr/jz_conv_old_cr_pairin_500k.json", "w"), indent=2)
json.dump(new, open("options/stvsr/jz_conv_new_visown_ft.json", "w"), indent=2)

CHANGES = [(k, v, "Jean Zay path") for k, v in DATA.items()] + [
    ("task", "jz_armR_visown_75k", "new run directory"),
    ("path.pretrained_netG", CONV_INIT, "cr_pairin_500k_visown_init_G.pth re-made on JZ by convert_visown_init.py "
     "(function-preserving conversion of cr_pairin_500k 500000_G.pth, md5 5c7833f9)"),
    ("gpu_ids", [0, 1], "2 GPUs; utils_option.parse exports CUDA_VISIBLE_DEVICES from gpu_ids before Accelerate"),
    ("datasets.train.dataloader_batch_size", 4, "GLOBAL batch, KAIR divides by world_size: 2 per GPU (visown_ft: 3, 1 GPU)"),
    ("datasets.train.dataloader_num_workers", 32, "global, 16 per rank (24 CPUs per GPU); no numeric effect"),
    ("train.total_iter", 75000, "run card: 75k optimizer updates (visown_ft: 100k)"),
    ("train.G_scheduler_periods", [75000], "one cosine to eta_min 1e-7 over the run"),
    ("train.G_param_strict", False, "by-name load (ModelELVSR.load_network): new keys encoder.flow_refiner.* only"),
    ("netG.rvrt_flow_refine", True, "THE change: arm R, RVRT adjacent-flow refinement (RVRT flow-refine b87f864)"),
]
ron = copy.deepcopy(vis)
for k, v, _ in CHANGES:
    put(ron, k, v)
t = ron["train"]
assert t["teacher_flow_p0"] == 0.0 and t["fix_iter"] == 200000 and t["fix_keys"] == ["optical_flow_model"]
assert t["G_optimizer_lr"] == 1e-4 and t["G_optimizer_betas"] == [0.9, 0.99] and t["G_scheduler_eta_min"] == 1e-7
assert t["G_scheduler_restart_weights"] == [1] and t["checkpoint_save"] == 5000 and t["checkpoint_test"] == 5000
assert ron["netG"]["vis_traj_shared_coefficients"] is False and not ron["netG"].get("mid_anchor")
ron["_comment"] = ("Arm R with visown (user-approved 2026-12-29), no control run: stvsr_pairin_visown_ft + "
                   + "; ".join(f"{k} = {json.dumps(v)} ({r})" for k, v, r in CHANGES))
out = {"jz_armR_visown_75k": ron}
s = copy.deepcopy(ron)
s["task"] += "_smoke"
s["path"]["root"] = J + "/KAIR_experiments_smoke"
s["train"].update(total_iter=300, checkpoint_print=20, checkpoint_save=100, checkpoint_test=100)
s["_comment"] = ("SMOKE of jz_armR_visown_75k: total_iter 300 (299 updates), save + full val at 100 and 200 (MID-RUN, "
                 "rank-0-only, as every 5000 in the full run) and at the end (300), print 20; else identical.")
out[s["task"]] = s
z = copy.deepcopy(s)
z["task"] = "jz_armR_visown_75k_step0val"
z["train"]["total_iter"] = 1
z["_comment"] = "STEP-0 VAL of jz_armR_visown_75k: total_iter 1 (no update; save + full val of the init)."
out[z["task"]] = z
for name, o in out.items():
    json.dump(o, open(f"options/stvsr/{name}.json", "w"), indent=2)
print("wrote", ["jz_conv_old_cr_pairin_500k", "jz_conv_new_visown_ft"] + list(out))
