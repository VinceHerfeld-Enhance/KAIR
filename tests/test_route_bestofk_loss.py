"""KAIR best-of-K loss on the trainer's sparse-GT path (gt_indices is None, E 1:1 with H).

Regression test for the bug where ``ModelELVSR._compute_route_bestofk_loss`` returned None whenever
``gt_indices`` was None, which is what ``main_train_elvsr.py`` always sets on the sparse-GT path, so the
ROUTE / GSPLIT runs (3217246 / 3217247) trained without best-of-K.

Run (CPU, from KAIR/, with the VSR checkout's src and test dirs on the path):
    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:<VSR>/src:<VSR>/test <VSR>/.venv/bin/python -m pytest tests/test_route_bestofk_loss.py -q
``models.model_plain`` is stubbed (its import chain needs the full KAIR training stack); only the
ModelELVSR method under test is exercised.

Expected: a finite, non-None loss; route_bok_win_c{1,2,3} logged and summing to 1; after backward, every
(group, candidate) slice of group_delta has non-zero gradient (the all-on-candidate-k renders reach the c2 / c3
residuals even though the routed forward picks c1 everywhere at step 0). Failure = None / NaN / missing grad.
"""
import sys
import types
from collections import OrderedDict

import pytest
import torch

if "models.model_plain" not in sys.modules:
    stub = types.ModuleType("models.model_plain")
    stub.ModelPlain = type("ModelPlain", (), {})
    sys.modules["models.model_plain"] = stub

from models.model_elvsr import ModelELVSR  # noqa: E402
from stvsr_harness import LR, SF, build_net, inputs  # noqa: E402
from test_route_groups import BASE  # noqa: E402


@pytest.mark.parametrize("G", [1, 4])
def test_bestofk_loss_with_gt_indices_none(G):
    net = build_net(**dict(BASE, route_candidates=3, splat_groups=G))
    net.train()
    net.zero_grad(set_to_none=True)
    lqs, steps = inputs()
    out = net(lqs, interp_steps=steps, out_size=(LR * SF, LR * SF))
    assert net._route_renders is not None
    torch.manual_seed(0)
    fake = types.SimpleNamespace(
        netG=net, get_bare_model=lambda m: m, E=out, H=torch.rand_like(out), gt_indices=None,
        log_dict=OrderedDict())
    loss = ModelELVSR._compute_route_bestofk_loss(fake)
    assert loss is not None and torch.isfinite(loss) and loss.requires_grad
    wins = [fake.log_dict[f"route_bok_win_c{k}"] for k in (1, 2, 3)]
    assert abs(sum(wins) - 1.0) < 1e-6
    loss.backward()
    g = net.group_delta.weight.grad.view(G, 3, 2, -1)
    for gi in range(G):
        for k in range(3):
            assert g[gi, k].abs().max() > 0, (gi, k)
