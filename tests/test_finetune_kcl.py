"""KCL fine-tuning pieces on synthetic wells: batching, well-level averaging, and learning a separable task."""

import argparse

import numpy as np
import pytest
import torch

from src.data.kcl import KCLWell
from src.models.spike_encoder import SpikeEncoder
from src.training.finetune_kcl import (FEATURE_LR_SCALE, WellClassifier, WellData, WholeWellClassifier, optimizer_groups,
                                       predict_wells, run_label, stack, train_fold)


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
    gentle = run_label("well", "pretrained", False, ckpt, encoder_lr_scale=0.1)
    feats = run_label("well", "pretrained", True, ckpt, features=True)
    assert gentle[0] == "well_pretrained_enc_multi_exclfold_elr0.1" and "encoder lr x0.1" in gentle[1]
    assert feats[0] == "well_pretrained_frozen_enc_multi_exclfold_feat" and "9 activity features" in feats[1]
    assert not {gentle[0], feats[0]} & tags


def test_feature_term_is_linear_and_scaled_by_training_wells():
    torch.manual_seed(0)
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    assert not any(k.startswith("feat") for k in WholeWellClassifier(enc, 3).state_dict())  # unchanged without --features
    model = WholeWellClassifier(enc, 3, n_features=9).eval()
    train_feats = np.random.default_rng(0).normal(5.0, 2.0, (40, 9))
    model.set_feature_scaling(train_feats)
    assert np.allclose(model.feat_mean.numpy(), train_feats.mean(0), atol=1e-5)
    z = torch.randn(1, 6, 16)
    f = torch.as_tensor(train_feats[:1], dtype=torch.float32)
    with torch.no_grad():
        model.feat_head.weight.zero_()
        base = model.classify(z, f)
        model.feat_head.weight.fill_(1.0)
        extra = model.classify(z, f) - base
    expected = ((f - model.feat_mean) / model.feat_std).sum()
    assert torch.allclose(extra, expected.expand(1, 3), atol=1e-5)


def test_optimizer_groups_scale_encoder_and_features():
    torch.manual_seed(0)
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    model = WholeWellClassifier(enc, 3, n_features=9)
    groups = {g["name"]: g for g in optimizer_groups(model, 1e-3, encoder_lr_scale=0.1)}
    assert groups["encoder"]["lr"] == pytest.approx(1e-4) and groups["features"]["lr"] == pytest.approx(1e-3 * FEATURE_LR_SCALE)
    rest = {id(p) for p in groups["rest"]["params"]}
    assert all(id(p) in rest for p in enc.pool.parameters())  # pooling is never pretrained: full learning rate
    assert all(id(p) not in rest for p in enc.blocks.parameters())
    for name, p in enc.named_parameters():  # frozen: only the pooling and the new layers remain
        p.requires_grad = name.startswith("pool.")
    names = [g["name"] for g in optimizer_groups(model, 1e-3, encoder_lr_scale=0.1)]
    assert names == ["features", "rest"]


def test_ordinal_head_gives_valid_ordered_probabilities():
    torch.manual_seed(0)
    model = WholeWellClassifier(SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0), 4, ordinal=True).eval()
    with torch.no_grad():
        model.threshold_gaps.fill_(-5.0)  # even negative raw gaps keep the cut points in order
        th = model.thresholds()
        assert (th[1:] > th[:-1]).all() and th.shape == (3,)
        scores = torch.linspace(-6, 6, 25)[:, None]
        p = model.ordinal_log_probs(scores).exp()
    assert torch.allclose(p.sum(1), torch.ones(25), atol=1e-5) and (p >= 0).all()
    expected_day = p @ torch.arange(4.0)
    assert (expected_day[1:] >= expected_day[:-1] - 1e-6).all()  # a higher age score never means a younger well
    assert run_label("well", "pretrained", True, "checkpoints/enc_multi_excl{batch}.pt", ordinal=True)[0].endswith("_ord")


def test_augment_batch_drops_electrodes_per_well_and_thins_spikes():
    from src.training.finetune_kcl import augment_batch
    torch.manual_seed(0)
    a, b = well(0, 0.5, n_units=16), well(1, 0.5, n_units=3, seed=1)
    K = 4
    t = stack([(a, s) for s in range(0, 2000, 500)] + [(b, s) for s in range(0, 2000, 500)], 500, "cpu")
    out = augment_batch(t, 2, p_drop=0.5)
    assert out["counts"].shape == t["counts"].shape and (out["counts"] <= t["counts"]).all()
    assert out["counts"].sum() < 0.95 * t["counts"].sum()  # thinning keeps 70-100% (and dropout removes more)
    mask = out["unit_mask"].view(2, K, -1)
    assert (mask == mask[:, :1]).all()  # the same electrodes in every window of a well
    assert mask[:, 0].any(1).all()  # never all of a well's electrodes
    assert not mask[1, 0, 3:].any()  # padding stays padding
    assert (out["counts"][~out["unit_mask"]] == 0).all()
    assert (out["rate"][out["unit_mask"]] <= t["rate"][out["unit_mask"]] + 1e-9).all()
    assert run_label("well", "pretrained", True, "x.pt", augment=True)[0].endswith("_aug")
    for _ in range(20):  # even at p_drop=1 a well keeps its electrodes rather than losing all of them
        assert augment_batch(t, 2, p_drop=1.0)["unit_mask"].view(2, K, -1)[:, 0].any(1).all()


def test_ensemble_averages_probabilities():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from kcl_ensemble import combine
    net, base = np.array([[0.8, 0.2], [0.1, 0.9]]), np.array([[0.4, 0.6], [0.3, 0.7]])
    assert np.allclose(combine(net, base, 0.5), [[0.6, 0.4], [0.2, 0.8]])
    assert np.allclose(combine(net, base, 1.0), net)


def test_whole_well_learns_from_features_when_spikes_carry_no_label(tmp_path):
    """Spike trains are identical in distribution; only the activity features tell the classes apart."""
    def with_feats(label, seed):
        d = well(label, 0.05, seed=seed)
        # Only feature 0 varies (and carries the label): pure-noise features would be blown up to the signal's
        # scale by standardization and, with 12 training wells, fitted as if they mattered.
        d.feats = np.zeros(9, np.float32)
        d.feats[0] = (3.0 if label else -3.0) + np.random.default_rng(seed).normal(0, 0.5)
        return d

    train = [with_feats(i % 2, i) for i in range(12)]
    torch.manual_seed(0)
    ckpt = tmp_path / "enc.pt"
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    torch.save({"config": enc.config, "state_dict": enc.state_dict()}, ckpt)
    args = argparse.Namespace(seed=0, model="well", init="pretrained", ckpt=ckpt, freeze=True, lr=3e-3, steps=60,
                              batch_size=16, wells_per_batch=4, windows_per_well=2, n_bins=200, log_every=1000,
                              features=True, encoder_lr_scale=1.0)
    model = train_fold(train, 2, args, "cpu")
    test = [with_feats(0, 100), with_feats(1, 101)]
    assert predict_wells(model, test, 200, "cpu").argmax(1).tolist() == [0, 1]


@pytest.mark.parametrize("model, loss", [("encoder", "ce"), ("well", "ce"), ("well", "ordinal")])
def test_learns_bursty_vs_steady_wells(tmp_path, model, loss):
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
                              wells_per_batch=4, windows_per_well=4, n_bins=200, log_every=1000, loss=loss)
    model = train_fold(train, 2, args, "cpu")
    test = [bursty(100), well(1, 0.05, seed=200)]
    assert predict_wells(model, test, 200, "cpu").argmax(1).tolist() == [0, 1]


def test_cnn_competitor_runs_on_fixed_channels():
    from src.training.finetune_kcl import CNNClassifier
    model = CNNClassifier(16, 4).eval()
    out = predict_wells(model, [well(0, 0.1), well(1, 0.3, seed=1)], 500, "cpu", max_windows=2)
    assert out.shape == (2, 4)
