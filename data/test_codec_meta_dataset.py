"""VideoRecurrentTrainDataset(codec_meta=True): result["codec_meta"] [n_lq, 13] holds the compression metadata of
exactly the LR frames in result["L"], in the same order (tsf subsampling, random reverse), from
<dataroot_lq>/<clip>/meta.json; clips without the file give zeros (availability 0).
Run: PYTHONPATH=<VSR>/src:<KAIR> python data/test_codec_meta_dataset.py"""
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset_video_train import VideoRecurrentTrainDataset  # noqa: E402
from vsr.utils.codec_meta import frame_features, _from_json  # noqa: E402

T, LR, S = 12, 16, 4


def make(root: Path):
    rng = np.random.RandomState(0)
    for clip, with_meta in (("000", True), ("001", False)):
        for d, size in (("gt", LR * S), ("lq", LR)):
            (root / d / clip).mkdir(parents=True)
            for i in range(T):
                # the LR frame's pixel (0, 0) red channel encodes its frame index: frames can be identified in L
                a = (rng.rand(size, size, 3) * 200).astype(np.uint8)
                a[0, 0, :] = 10 * i  # all channels: independent of BGR / RGB order
                Image.fromarray(a).save(root / d / clip / f"{i:08d}.png")
        if with_meta:
            types = list("IBBBPBBBPBBB")
            meta = dict(type=types, key=[t == "I" for t in types], bytes=[3000 - 100 * i for i in range(T)],
                        decode_idx=list(range(T)), qp_mean=[20.0 + i for i in range(T)], qp_std=[1.0] * T)
            (root / "lq" / clip / "meta.json").write_text(json.dumps(dict(
                structure="phone", codec="x265", height=LR, width=LR,
                windows=[dict(phase=0, frames=[f"{i:08d}.png" for i in range(T)], meta=meta)])))
            ref = frame_features(_from_json(meta), LR, LR, "x265")
    (root / "meta_info.txt").write_text("".join(f"{c} {T} ({LR * S},{LR * S},3) 0\n" for c in ("000", "001")))
    return ref


def main():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ref = make(root)
        for tsf, reverse in ((1, False), (2, False), (3, True)):
            opt = dict(name="test", test_mode=False, dataroot_gt=str(root / "gt"), dataroot_lq=str(root / "lq"), meta_info_file=str(root / "meta_info.txt"),
                       io_backend=dict(type="disk"), num_frame=7 if tsf != 2 else 9, gt_size=LR * S, scale=S,
                       interval_list=[1], random_reverse=reverse, use_hflip=False, use_rot=False, tsf=tsf,
                       filename_tmpl="08d", filename_ext="png", codec_meta=True)
            ds = VideoRecurrentTrainDataset(opt)
            random.seed(0)
            seen_rev = False
            for idx in range(len(ds)):
                for _ in range(6):
                    r = ds[idx]
                    lq, cm = r["L"], r["codec_meta"]
                    assert cm.shape == (lq.shape[0], 13), (cm.shape, lq.shape)
                    frames = [int(round(float(lq[t, 0, 0, 0]) * 255 / 10)) for t in range(lq.shape[0])]
                    steps = np.diff(frames)
                    assert (np.abs(steps) == tsf).all(), frames
                    seen_rev |= bool(steps[0] < 0)
                    if r["key"].startswith("000"):
                        for t, f in enumerate(frames):
                            assert float(cm[t, -1]) == 1.0
                            np.testing.assert_allclose(cm[t, :12].numpy(), ref[f], rtol=1e-6)
                    else:
                        assert float(cm.abs().sum()) == 0.0
            assert seen_rev == reverse
            print(f"tsf {tsf} reverse {reverse}: ok")
        # validation dataset: meta.json in the clip folder is NOT a frame; rows follow the frames
        from data.dataset_video_test import VideoRecurrentTestDataset

        for cache in (False, True):
            vt = VideoRecurrentTestDataset(dict(dataroot_gt=str(root / "gt"), dataroot_lq=str(root / "lq"),
                                                cache_data=cache, io_backend=dict(type="disk"), num_frame=-1,
                                                codec_meta=True))
            for i in range(len(vt)):
                r = vt[i]
                assert r["L"].shape[0] == T and r["codec_meta"].shape == (T, 13), (r["L"].shape, r["codec_meta"].shape)
                if r["folder"] == "000":
                    np.testing.assert_allclose(r["codec_meta"][:, :12].numpy(), ref, rtol=1e-6)
                    assert (r["codec_meta"][:, -1] == 1).all()
                else:
                    assert float(r["codec_meta"].abs().sum()) == 0.0
        print("validation dataset: ok")
    print("CODEC_META_DATASET_OK")


if __name__ == "__main__":
    main()
