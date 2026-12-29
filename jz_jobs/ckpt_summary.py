"""Tensor-level summary of a checkpoint: md5 of every tensor (key, dtype, shape, raw bytes) and one combined md5 over
the sorted keys. Comparable across machines where the file md5 is not (pickle metadata).
Usage: python ckpt_summary.py <ckpt> <out.json>"""
import hashlib
import json
import sys

import torch

sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = sd.get("params", sd)
out, tot = {}, hashlib.md5()
for k in sorted(sd):
    t = sd[k].contiguous()
    h = hashlib.md5(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode() + t.numpy().tobytes()).hexdigest()
    out[k] = h
    tot.update(h.encode())
vis = {k: v for k, v in out.items() if any(s in k for s in ("to_params_vis", "t_dilation_vis", "final_linear_vis"))}
res = {"file": sys.argv[1], "n_tensors": len(out), "combined_md5": tot.hexdigest(), "visown_keys": vis, "all": out}
json.dump(res, open(sys.argv[2], "w"), indent=1)
print("tensors", len(out), "combined md5", res["combined_md5"])
for k, v in vis.items():
    print(" ", k, v)
