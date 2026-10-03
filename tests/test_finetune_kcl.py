"""KCL fine-tuning pieces on synthetic wells: batching, well-level averaging, and learning a separable task."""

import argparse

import numpy as np
import pytest
import torch

from src.data.kcl import KCLWell
from src.models.spike_encoder import SpikeEncoder
from src.training.finetune_kcl import (WellClassifier, WellData, WholeWellClassifier, predict_wells, run_label, stack,
                                       train_fold)


def well(label, rate, n_units=16, n_bins=3000, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rate, (n_units, n_bins)).astype(np.uint8)
    pos = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(-1, 2)[:n_units] * 350.0
    w = KCLWell("x", f"AP9_{seed}", f"s{seed}", f"line{label}", "1", 15, "AP9", None)
    return WellData(counts, np.full(n_units, rate, np.float32), pos.astype(np.float32), True, label, w)


def test_stack_pads_units():
    t = stack([(well(0, 0.1, n_units=3), 0), (well(1, 0.1, n_units=16), 100)], 50, "cpu")
    assert t["counts"].shape == (2, 16, 50) and t["unit_mask"].sum(1).tolist() == [3, 16]
    assert t["counts"][0, 3:].sum() == 0 and t["has_pos"].all()


def test_predict_wells_averages_every_window():
    torch.manual_seed(0)
    model = WellClassifier(SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0), 3)
    logits = predict_wells(model, [well(0, 0.1), well(1, 0.3, seed=1)], 500, "cpu")
    assert logits.shape == (2, 3)
    d = well(0, 0.1)
    with torch.no_grad():
        model.eval()
        manual = torch.stack([model(stack([(d, s)], 500, "cpu"))[0] for s in range(0, 3000, 500)]).mean(0)
    assert np.allclose(logits[0], manual.numpy(), atol=1e-5)
    # quick-check mode: first and last of the 6 windows only
    two = predict_wells(model, [d], 500, "cpu", max_windows=2)
    model.eval()  # predict_wells hands the model back in training mode
    with torch.no_grad():
        ends = torch.stack([model(stack([(d, s)], 500, "cpu"))[0] for s in (0, 2500)]).mean(0)
    assert np.allclose(two[0], ends.numpy(), atol=1e-5)


def whole_well_model(n_classes=3):
    torch.manual_seed(0)
    return WholeWellClassifier(SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0), n_classes).eval()


def test_whole_well_any_number_and_order_of_windows():
    model = whole_well_model()
    d = well(0, 0.1)
    with torch.no_grad():
        z = model.embed_windows(stack([(d, s) for s in range(0, 3000, 500)], 500, "cpu"))  # 6 windows
        assert z.shape == (6, 16)
        full = model.classify(z[None])
        assert torch.allclose(full, model.classify(z[torch.randperm(6)][None]), atol=1e-5)  # order doesn't matter
        assert model.classify(z[:2][None]).shape == (1, 3)  # nor does the count


def test_whole_well_forward_groups_windows_by_well():
    model = whole_well_model()
    a, b = well(0, 0.1), well(1, 0.3, seed=1)
    items = [(a, 0), (a, 500), (a, 1000), (b, 0), (b, 500), (b, 1000)]
    with torch.no_grad():
        both = model(stack(items, 500, "cpu"), 2)
        one = [model.classify(model.embed_windows(stack(items[i : i + 3], 500, "cpu"))[None])[0] for i in (0, 3)]
    assert both.shape == (2, 3) and torch.allclose(both, torch.stack(one), atol=1e-5)


def test_predict_wells_whole_well_sees_every_window():
    model = whole_well_model()
    d = well(0, 0.1)
    logits = predict_wells(model, [d, well(1, 0.3, seed=1)], 500, "cpu", batch_size=4)  # 6 windows over 2 chunks
    model.eval()
    with torch.no_grad():
        manual = model.classify(model.embed_windows(stack([(d, s) for s in range(0, 3000, 500)], 500, "cpu"))[None])
    assert logits.shape == (2, 3) and np.allclose(logits[0], manual[0].numpy(), atol=1e-5)


def test_run_labels_keep_old_names_and_never_collide():
    ckpt = "checkpoints/enc_multi_excl{batch}.pt"
    assert run_label("encoder", "scratch", False, ckpt)[0] == "scratch"  # existing result files keep their names
    assert run_label("encoder", "pretrained", True, ckpt)[0] == "pretrained_frozen_enc_multi_exclfold"
    tags = {run_label(m, i, f, ckpt)[0] for m in ("encoder", "well") for i in ("scratch", "pretrained") for f in (False, True)}
    assert len(tags) == 8 and "well_pretrained_enc_multi_exclfold" in tags


@pytest.mark.parametrize("model", ["encoder", "well"])
def test_learns_bursty_vs_steady_wells(tmp_path, model):
    """Two 'cell lines' with the same mean rate: one fires in synchronous bursts, one steadily."""
    rng = np.random.default_rng(0)

    def bursty(seed):
        d = well(0, 0.05, seed=seed)
        events = rng.random(3000) < 0.01
        d.counts = (rng.poisson(0.01, d.counts.shape) + events * rng.poisson(4, d.counts.shape)).astype(np.uint8)
        d.rate = np.full(16, d.counts.mean(), np.float32)
        return d

    train = [bursty(i) for i in range(4)] + [well(1, 0.05, seed=10 + i) for i in range(4)]
    torch.manual_seed(0)
    ckpt = tmp_path / "enc.pt"
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    torch.save({"config": enc.config, "state_dict": enc.state_dict()}, ckpt)
    args = argparse.Namespace(seed=0, model=model, init="scratch", ckpt=ckpt, freeze=False, lr=3e-3, steps=60, batch_size=16,
                              wells_per_batch=4, windows_per_well=4, n_bins=200, log_every=1000)
    model = train_fold(train, 2, args, "cpu")
    test = [bursty(100), well(1, 0.05, seed=200)]
    assert predict_wells(model, test, 200, "cpu").argmax(1).tolist() == [0, 1]


def test_cnn_competitor_runs_on_fixed_channels():
    from src.training.finetune_kcl import CNNClassifier
    model = CNNClassifier(16, 4).eval()
    out = predict_wells(model, [well(0, 0.1), well(1, 0.3, seed=1)], 500, "cpu", max_windows=2)
    assert out.shape == (2, 4)
