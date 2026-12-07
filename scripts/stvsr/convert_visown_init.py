"""Function-preserving conversion of a shared-z STVSRNet checkpoint to its own-z-dictionary twin.

Source: a bspline STVSRNet trained with ``traj_direct_coefficients=True`` and
``vis_traj_shared_coefficients=True`` (z read out of the trajectory's own coefficients through
``bspline_flow.final_linear_z_traj``):

    z(t) = sum_i (a_i * coef_x_i + b_i * coef_y_i) * B(dil_i * (t - knot_i)) + c

Target: the same network with ``vis_traj_shared_coefficients=False`` (z gets its own
``to_params_vis`` / ``t_dilation_vis`` / ``final_linear_vis``):

    z(t) = sum_i w_i * coef_z_i * B(dil_z_i * (t - knot_z_i)) + c_z

coef_x, coef_y, knot, coef_z and knot_z are all 1x1 convs of the same stem output, so the target
reproduces the source exactly (up to float reassociation) with
    to_params_vis[coef_z]  = a * to_params[coef_x] + b * to_params[coef_y]   (weights and biases)
    to_params_vis[knot_z]  = to_params[knot]
    t_dilation_vis         = t_dilation
    final_linear_vis       = weight 1, bias c.

Steps: build both networks with KAIR's define_G from their option JSONs, load the checkpoint BY NAME,
list the missing / unexpected keys (stop unless they are exactly the expected sets), convert, save,
reload strictly, then measure the head-level and model-level difference on real Adobe240 val frames.
Also prints the resolved-config diff and the LR schedule. Writes ``--marker`` only if every check passes.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import OrderedDict

import cv2
import numpy as np
import torch

sys.path.insert(0, os.getcwd())  # KAIR root (the job cds there)
from utils import utils_option as option  # noqa: E402
from models.select_network import define_G  # noqa: E402

EXPECTED_MISSING = {
    "bspline_flow.to_params_vis.weight",
    "bspline_flow.to_params_vis.bias",
    "bspline_flow.t_dilation_vis.weight",
    "bspline_flow.final_linear_vis.weight",
    "bspline_flow.final_linear_vis.bias",
}
EXPECTED_UNEXPECTED = {"bspline_flow.final_linear_z_traj.weight", "bspline_flow.final_linear_z_traj.bias"}
# Leaf keys allowed to differ between the old resolved options and the new parsed ones.
ALLOWED_DIFF = {
    "task", "opt_path", "rank", "world_size",
    "path.pretrained_netG", "path.pretrained_optimizerG", "path.task", "path.log", "path.options",
    "path.models", "path.images",
    "netG.vis_traj_shared_coefficients", "netG.vis_basis",
    "train.teacher_flow_p0", "train.fix_iter", "train.total_iter", "train.G_scheduler_periods",
}


def fail(msg):
    print(f"CHECK FAILED: {msg}", flush=True)
    sys.exit(2)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def build(opt_path):
    opt = option.parse(opt_path, is_train=True)
    torch.manual_seed(0)
    return opt, define_G(opt)


def load_ckpt(path):
    from vsr.video_models.model_loading_functions import _drop_retired_state_dict_keys

    sd = torch.load(path, map_location="cpu")
    wrapped = "params" in sd
    if wrapped:
        sd = sd["params"]
    return _drop_retired_state_dict_keys(sd, model_name="G"), wrapped


def convert(sd, net_old, net_new):
    bf = net_old.bspline_flow
    if bf.n_hypotheses != 1:
        fail(f"n_hypotheses={bf.n_hypotheses}; conversion written for 1")
    P, bsf = bf._pdim, bf.bspline_features
    W = sd["bspline_flow.to_params.weight"].double()  # [3P, C, 1, 1] = (coef_x, coef_y, knot)
    b = sd["bspline_flow.to_params.bias"].double()
    wz = sd["bspline_flow.final_linear_z_traj.weight"].double()  # [1, 2*bsf, 1, 1] = (a, b)
    bz = sd["bspline_flow.final_linear_z_traj.bias"]
    if W.shape[0] != 3 * P or wz.shape != (1, 2 * bsf, 1, 1):
        fail(f"unexpected shapes to_params {tuple(W.shape)} final_linear_z_traj {tuple(wz.shape)}")
    a, bb = wz[0, :bsf, 0, 0], wz[0, bsf:, 0, 0]
    Wv = torch.cat([a.view(-1, 1, 1, 1) * W[:P] + bb.view(-1, 1, 1, 1) * W[P:2 * P], W[2 * P:]], 0)
    bv = torch.cat([a * b[:P] + bb * b[P:2 * P], b[2 * P:]], 0)
    ref = net_new.state_dict()
    new = OrderedDict()
    for k, v in ref.items():
        if k in sd:
            new[k] = sd[k]
    new["bspline_flow.to_params_vis.weight"] = Wv.float()
    new["bspline_flow.to_params_vis.bias"] = bv.float()
    new["bspline_flow.t_dilation_vis.weight"] = sd["bspline_flow.t_dilation.weight"].clone()
    new["bspline_flow.final_linear_vis.weight"] = torch.ones_like(ref["bspline_flow.final_linear_vis.weight"])
    new["bspline_flow.final_linear_vis.bias"] = bz.clone()
    new = OrderedDict((k, new[k]) for k in ref)  # exact key order of the new model
    for k in ref:
        if ref[k].shape != new[k].shape or ref[k].dtype != new[k].dtype:
            fail(f"{k}: converted {tuple(new[k].shape)} {new[k].dtype} vs model {tuple(ref[k].shape)} {ref[k].dtype}")
    print(f"z readout: |a| max {a.abs().max():.4g}, |b| max {bb.abs().max():.4g}, bias c {bz.item():.6g}")
    return new


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        fail(f"cannot read {path}")
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1)


def kair_pad(lq, ws=8):
    """KAIR model_elvsr test() padding: flip-pad H, W up to the next window multiple."""
    h, w = lq.shape[-2:]
    hp, wp = (h // ws + 1) * ws - h, (w // ws + 1) * ws - w
    lq = torch.cat([lq, torch.flip(lq[..., -hp:, :], [3])], 3)
    return torch.cat([lq, torch.flip(lq[..., :, -wp:], [4])], 4)


def psnr(x, y):
    mse = torch.mean((x.clamp(0, 1) - y) ** 2).item()
    return 10 * math.log10(1.0 / mse)


@torch.no_grad()
def head_check(net_old, net_new, dev):
    bo, bn = net_old.bspline_flow, net_new.bspline_flow
    g = torch.Generator().manual_seed(1)
    feat_nc = next(bo.net.parameters()).shape[1]  # stem input width (first conv's in_channels)
    fl = torch.randn(2, feat_nc, 24, 24, generator=g).to(dev)
    fr = torch.randn(2, feat_nc, 24, 24, generator=g).to(dev)
    po, pn = bo.predict(fl, fr), bn.predict(fl, fr)
    dflow, dz, zmax = 0.0, 0.0, 0.0
    for k in range(9):
        o = bo.evaluate(po, torch.tensor(k / 8.0, device=dev))
        n = bn.evaluate(pn, torch.tensor(k / 8.0, device=dev))
        dflow = max(dflow, (o[0] - n[0]).abs().max().item(), (o[1] - n[1]).abs().max().item())
        dz = max(dz, (o[2] - n[2]).abs().max().item(), (o[3] - n[3]).abs().max().item())
        zmax = max(zmax, o[2].abs().max().item(), o[3].abs().max().item())
    return dflow, dz, zmax


@torch.no_grad()
def model_check(net_old, net_new, lq, gt, dev, label):
    lq = lq.to(dev)
    out_o1 = net_old(lq).float().cpu()
    out_o2 = net_old(lq).float().cpu()
    out_n = net_new(lq).float().cpu()
    H, W = gt.shape[-2:]
    out_o1, out_o2, out_n = (x[..., :H, :W] for x in (out_o1, out_o2, out_n))
    floor = (out_o1 - out_o2).abs().max().item()
    diff = (out_o1 - out_n).abs().max().item()
    mean = (out_o1 - out_n).abs().mean().item()
    p_o, p_n = psnr(out_o1, gt), psnr(out_n, gt)
    print(
        f"[{label}] out {tuple(out_o1.shape)}: max|new-old| {diff:.3e} (mean {mean:.3e}); "
        f"old-vs-old floor {floor:.3e}; PSNR old {p_o:.4f} new {p_n:.4f} dB",
        flush=True,
    )
    return diff, floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-opt", required=True)
    ap.add_argument("--new-opt", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--marker", required=True)
    ap.add_argument("--val-root", required=True)
    ap.add_argument("--clip", default="IMG_0012")
    ap.add_argument("--n-lr", type=int, default=6)
    ap.add_argument("--crop", type=int, default=64)
    args = ap.parse_args()

    import vsr.research_models.stvsr_model as m1
    import vsr.research_models.architectures as m2
    import vsr.utils.splatting as m3
    import vsr.video_models.model_loading_functions as m4
    import models.select_network as k1
    import models.model_elvsr as k2

    for m in (m1, m2, m3, m4, k1, k2):
        print(f"module {m.__name__}: {m.__file__}")

    # ---- resolved-config diff --------------------------------------------------------------------
    old_resolved = json.load(open(args.old_opt))
    new_opt = option.parse(args.new_opt, is_train=True)
    fo, fn = flatten(old_resolved), flatten(json.loads(json.dumps(new_opt)))
    changed = sorted(k for k in set(fo) | set(fn) if fo.get(k, "<absent>") != fn.get(k, "<absent>"))
    print("resolved config diff (old cr_pairin_500k -> new):")
    for k in changed:
        print(f"  {k}: {fo.get(k, '<absent>')!r} -> {fn.get(k, '<absent>')!r}")
    bad = [k for k in changed if k not in ALLOWED_DIFF]
    if bad:
        fail(f"unintended config changes: {bad}")
    t = new_opt["train"]
    if not t["fix_iter"] > t["total_iter"]:
        fail("fix_iter must exceed total_iter (RAFT frozen for the whole run)")

    # ---- LR schedule (KAIR's scheduler, stepped to the absolute step as model_base does) ----------
    from basicsr.models.lr_scheduler import CosineAnnealingRestartLR

    p = torch.nn.Parameter(torch.zeros(1))
    optim = torch.optim.AdamW([p], lr=t["G_optimizer_lr"], betas=t["G_optimizer_betas"], weight_decay=t["G_optimizer_wd"])
    sch = CosineAnnealingRestartLR(optim, periods=t["G_scheduler_periods"],
                                   restart_weights=t["G_scheduler_restart_weights"], eta_min=t["G_scheduler_eta_min"])
    T = t["total_iter"]
    for n in (0, 1, T // 4, T // 2, 3 * T // 4, T - 1, T):
        sch.step(n)
        print(f"LR at optimizer update {n:>7d} ({100 * n / T:5.1f} %): {sch.get_last_lr()[0]:.4e}")

    # ---- build both networks, load by name --------------------------------------------------------
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, net_old = build(args.old_opt)
    _, net_new = build(args.new_opt)
    sd, wrapped = load_ckpt(args.ckpt)
    print(f"checkpoint {args.ckpt}: {len(sd)} tensors, params-wrapped={wrapped}")
    net_old.load_state_dict(sd, strict=True)
    print("old (shared-z) network loads the checkpoint strictly: OK")

    new_keys, ck_keys = set(net_new.state_dict()), set(sd)
    missing, unexpected = sorted(new_keys - ck_keys), sorted(ck_keys - new_keys)
    print("missing (in new model, not in checkpoint):")
    for k in missing:
        print(f"  {k} {tuple(net_new.state_dict()[k].shape)}")
    print("unexpected (in checkpoint, not in new model):")
    for k in unexpected:
        print(f"  {k} {tuple(sd[k].shape)}")
    shape_bad = [k for k in new_keys & ck_keys if net_new.state_dict()[k].shape != sd[k].shape]
    print(f"common keys with a shape mismatch: {shape_bad}")
    if set(missing) != EXPECTED_MISSING or set(unexpected) != EXPECTED_UNEXPECTED or shape_bad:
        fail("key sets differ from the expected own-z-dictionary change")

    new_sd = convert(sd, net_old, net_new)
    net_new.load_state_dict(new_sd, strict=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"params": new_sd} if wrapped else new_sd, args.out)
    sd2, _ = load_ckpt(args.out)
    if list(sd2) != list(net_new.state_dict()):
        fail("saved key list != new model key list")
    net_new.load_state_dict(sd2, strict=True)
    md5 = hashlib.md5(open(args.out, "rb").read()).hexdigest()
    print(f"saved {args.out} ({len(sd2)} tensors, md5 {md5}); reloads strictly into the new model: OK")

    net_old.to(dev).eval()
    net_new.to(dev).eval()

    # ---- head-level check (fp32, TF32 off) ---------------------------------------------------------
    dflow, dz, zmax = head_check(net_old, net_new, dev)
    print(f"[head, random stem input, tau=k/8] max|flow new-old| {dflow:.3e}; max|z new-old| {dz:.3e} (max|z| {zmax:.3g})")
    if dflow > 1e-5 or dz > 1e-4 * max(1.0, zmax):
        fail("head-level mismatch")

    # ---- model-level check on real frames ----------------------------------------------------------
    names = [l.strip() for l in open(os.path.join(args.val_root, "val_list", f"{args.clip}_im_list.txt")) if l.strip()]
    names = names[: args.n_lr]
    lq = torch.stack([read_rgb(os.path.join(args.val_root, "lr", args.clip, n)) for n in names])[None]
    i0, i1 = int(names[0][:-4]), int(names[-1][:-4])
    gt = torch.stack([read_rgb(os.path.join(args.val_root, "hr", args.clip, f"{i:05d}.png")) for i in range(i0, i1 + 1)])[None]
    h, w = lq.shape[-2:]
    c = args.crop
    y0, x0 = (h - c) // 2, (w - c) // 2
    lq_c = lq[..., y0:y0 + c, x0:x0 + c]
    gt_c = gt[..., 4 * y0:4 * (y0 + c), 4 * x0:4 * (x0 + c)]
    print(f"clip {args.clip}: LR keyframes {names[0]}..{names[-1]} ({lq.shape[1]}), GT frames {i0}..{i1} ({gt.shape[1]})")
    results = {}
    results["crop_fp32"] = model_check(net_old, net_new, lq_c, gt_c, dev, f"crop {c}x{c} @({y0},{x0}), fp32")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    results["crop_tf32"] = model_check(net_old, net_new, lq_c, gt_c, dev, f"crop {c}x{c}, TF32 (training numerics)")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        results["full_fp32"] = model_check(net_old, net_new, kair_pad(lq), gt, dev, f"full frame {h}x{w} (KAIR pad), fp32")
    except torch.cuda.OutOfMemoryError:
        print("[full frame] skipped: CUDA OOM")
        torch.cuda.empty_cache()
    for k, (diff, floor) in results.items():
        if diff > max(1e-3, 10 * floor):
            fail(f"{k}: new-vs-old output diff {diff:.3e} exceeds max(1e-3, 10x floor {floor:.3e})")

    with open(args.marker, "w") as f:
        f.write(f"{args.out} {md5}\n")
    print(f"ALL CHECKS PASSED; marker {args.marker}")


if __name__ == "__main__":
    main()
