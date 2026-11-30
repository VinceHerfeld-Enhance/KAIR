"""ModelELVSR.test with codec metadata: through temporal chunking (num_frame_testing), the whole-clip mirror padding,
pad_seq / flip_seq and spatial patches (size_patch_testing), every network call receives, for each input frame, THAT
frame's metadata, and the output equals the metadata-free path when the network ignores it.
Run: PYTHONPATH=<VSR>/src:<KAIR> python models/test_codec_meta_validation.py"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.model_elvsr import ModelELVSR  # noqa: E402

T, H, W, S = 11, 40, 56, 4  # frames larger than the patches, patches larger than the 20-px overlap


class Stub(torch.nn.Module):
    """x4 bicubic of the frames; checks that codec_meta[:, t, 0] == the frame's id (encoded in pixel value)."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, codec_meta=None):
        self.calls += 1
        if codec_meta is not None:
            ids = x[:, :, 0].mean((-1, -2))  # each frame is constant: its id / 100 (+ mirror padding keeps ids)
            assert torch.allclose(codec_meta[..., 0], ids, atol=1e-6), (codec_meta[..., 0], ids)
            assert torch.allclose(codec_meta[..., 1], ids * 2, atol=1e-6)
        b, d, c, h, w = x.shape
        return F.interpolate(x.reshape(b * d, c, h, w), scale_factor=S, mode="nearest").view(b, d, c, h * S, w * S)


def make(val, train=None, meta=True):
    m = ModelELVSR.__new__(ModelELVSR)
    m.opt = {"val": val, "scale": S, "netG": {}}
    m.opt_train = train or {}
    m.tsf, m.use_amp = 1, False
    m.netG = Stub()
    ids = torch.arange(T, dtype=torch.float32) / 100
    m.L = ids.view(1, T, 1, 1, 1).expand(1, T, 3, H, W).clone()
    m.codec_meta = torch.stack([ids, 2 * ids] + [torch.zeros(T)] * 10 + [torch.ones(T)], -1)[None] if meta else None
    return m


def main():
    cases = [
        ({}, {}),
        ({"num_frame_testing": 4, "num_frame_overlapping": 2}, {}),
        ({"size_patch_testing": 32, "test_window_size": [2, 8, 8]}, {}),
        ({"num_frame_testing": 5, "num_frame_overlapping": 2, "size_patch_testing": 32, "test_window_size": [2, 8, 8]},
         {"pad_seq": True}),
        ({}, {"flip_seq": True}),
    ]
    for val, train in cases:
        a, b = make(val, train, meta=True), make(val, train, meta=False)
        a.test()
        b.test()
        assert a.netG.calls > 0 and a.E.shape == b.E.shape == (1, T, 3, H * S, W * S), (a.E.shape, b.E.shape)
        assert torch.equal(a.E, b.E)
        assert a.L.shape[2] == 3 and a._meta_ch == 0  # restored
        print(f"ok {val} {train} ({a.netG.calls} calls)")
    print("CODEC_META_VALIDATION_OK")


if __name__ == "__main__":
    main()
