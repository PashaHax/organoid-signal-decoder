"""Channel-count-independent encoder + pretraining data: shapes, unit-order invariance, padding, masking, learning."""

import csv

import numpy as np
import pytest
import torch

from src.data.pretrain import PretrainRecording, load_pretrain_recordings, mask_batch, sample_batch
from src.data.spike_format import RecordingMeta, SpikeRecording
from src.models.spike_encoder import SpikeEncoder, masked_poisson_nll


def small_model(**kw):
    torch.manual_seed(0)
    return SpikeEncoder(d=16, depth=2, heads=2, dropout=0.0, **kw).eval()


def inputs(B=2, U=5, T=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    counts = torch.poisson(torch.full((B, U, T), 0.3), generator=g)
    rate = torch.full((B, U), 0.3)
    mask = torch.zeros(B, U, T, dtype=torch.bool)
    mask[:, 0] = True
    return counts, rate, mask, torch.ones(B, U, dtype=torch.bool)


def test_shapes_for_any_unit_count():
    m = small_model()
    for U in (1, 3, 300):
        counts, rate, mask, um = inputs(U=U)
        assert m(counts, rate, mask, um).shape == (2, U, 40)
        assert m.embed(counts, rate, um).shape == (2, 16)


def test_unit_order_does_not_matter():
    m = small_model()
    counts, rate, mask, um = inputs(U=6)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    out, out_p = m(counts, rate, mask, um), m(counts[:, perm], rate[:, perm], mask[:, perm], um[:, perm])
    assert torch.allclose(out[:, perm], out_p, atol=1e-5)  # outputs move with their units
    assert torch.allclose(m.embed(counts, rate, um), m.embed(counts[:, perm], rate[:, perm], um[:, perm]), atol=1e-5)


def test_padding_units_are_ignored():
    m = small_model()
    counts, rate, mask, um = inputs(U=4)
    pad = lambda x, v: torch.cat([x, torch.full((2, 3, *x.shape[2:]), v, dtype=x.dtype)], 1)
    out = m(counts, rate, mask, um)
    out_padded = m(pad(counts, 7.0), pad(rate, 1.0), pad(mask, False), pad(um, False))
    assert torch.allclose(out, out_padded[:, :4], atol=1e-5)
    assert torch.allclose(m.embed(counts, rate, um), m.embed(pad(counts, 7.0), pad(rate, 1.0), pad(um, False)), atol=1e-5)


def test_hidden_bins_do_not_leak_into_the_input():
    m = small_model()
    counts, rate, mask, um = inputs()
    changed = counts.clone()
    changed[mask] += 5  # alter only what is hidden
    assert torch.allclose(m(counts, rate, mask, um), m(changed, rate, mask, um))


def test_positions_are_used_when_present():
    m = small_model()
    counts, rate, mask, um = inputs()
    pos = torch.rand(2, 5, 2) * 1000
    with_pos = m(counts, rate, mask, um, pos, torch.tensor([True, False]))
    without = m(counts, rate, mask, um)
    assert not torch.allclose(with_pos[0], without[0]) and torch.allclose(with_pos[1], without[1])


def test_absolute_rate_is_visible():
    """Same pattern relative to each unit's average, different average rate: the model must tell them apart."""
    m = small_model()
    counts, rate, mask, um = inputs()
    slow, fast = m.embed(counts, rate, um), m.embed(counts * 4, rate * 4, um)
    assert not torch.allclose(slow, fast, atol=1e-4)


def test_window_must_be_whole_patches():
    counts, rate, mask, um = inputs(T=42)
    with pytest.raises(ValueError):
        small_model()(counts, rate, mask, um)


def fake_recs(n=3, units=(3, 8, 20), bins=500):
    rng = np.random.default_rng(0)
    return [PretrainRecording(counts=rng.poisson(0.2, (u, bins)).astype(np.uint8), rate=np.full(u, 0.2, np.float32),
                              positions_um=rng.uniform(0, 1000, (u, 2)).astype(np.float32) if i else None,
                              subject=f"sub-X{i}", session=f"s{i}") for i, u in zip(range(n), units)]


def test_sample_batch_pads_and_caps_units():
    b = sample_batch(fake_recs(), np.random.default_rng(0), batch_size=16, n_bins=100, max_units=10)
    assert b["counts"].shape[0] == 16 and b["counts"].shape[2] == 100 and b["counts"].shape[1] <= 10
    n_real = b["unit_mask"].sum(1)
    assert set(n_real) <= {3, 8, 10}
    for i in range(16):  # padding is empty
        assert b["counts"][i, n_real[i]:].sum() == 0 and b["unit_mask"][i, : n_real[i]].all()


def test_mask_keeps_context():
    b = sample_batch(fake_recs(), np.random.default_rng(1), batch_size=32, n_bins=100)
    m = mask_batch(b, np.random.default_rng(2), patch=5)
    assert not (m & ~b["unit_mask"][..., None]).any()  # padding never hidden
    for i in range(32):
        real = b["unit_mask"][i]
        assert not m[i, real].all(axis=1).all()  # some unit is not hidden as a whole
        assert not m[i, real].reshape(real.sum(), 20, 5).all(axis=(0, 2)).all()  # some patch is not hidden
    only_units = mask_batch(b, np.random.default_rng(3), unit_frac=0.25, time_frac=0.0)
    assert np.array_equal(only_units.all(axis=2), only_units.any(axis=2))  # whole units only


def test_duplicate_recordings_load_once(tmp_path):
    rows = []
    for i, (subject, seed) in enumerate([("sub-A", 0), ("sub-A", 0), ("sub-B", 1)]):
        rng = np.random.default_rng(seed)
        rec = SpikeRecording(spike_times=[np.sort(rng.uniform(0, 10, 20)) for _ in range(3)], duration_s=10.0,
                             meta=RecordingMeta("001603", subject, f"s{i}"))
        path = rec.save(tmp_path / f"s{i}.npz")
        rows.append({"dataset": "001603", "subject": subject, "content_hash": rec.content_hash(), "path": str(path)})
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    recs = load_pretrain_recordings(["001603"], manifest=manifest)
    assert [r.session for r in recs] == ["s0", "s2"]
    assert [r.session for r in load_pretrain_recordings(["001603"], exclude_subjects={"sub-A"}, manifest=manifest)] == ["s2"]


def test_learns_to_predict_a_hidden_unit_from_its_neighbours():
    """Units 1-3 copy unit 0's bursts; after a little training, hiding unit 1 should beat its mean rate."""
    rng = np.random.default_rng(0)
    T = 20_000
    drive = np.repeat(rng.random(T // 10) < 0.1, 10) * 1.5 + 0.02
    counts = np.stack([rng.poisson(drive) for _ in range(4)]).astype(np.uint8)
    recs = [PretrainRecording(counts=counts, rate=counts.mean(1).astype(np.float32), positions_um=None,
                              subject="sub-S", session="s")]
    torch.manual_seed(0)
    model = SpikeEncoder(d=16, depth=2, heads=2, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    brng = np.random.default_rng(1)

    def batch_loss(m, frac_rng):
        b = sample_batch(recs, frac_rng, 16, 50)
        mask = mask_batch(b, frac_rng, unit_frac=0.25, time_frac=0.0)
        t = {k: torch.from_numpy(v) for k, v in b.items()}
        out = m(t["counts"], t["rate"], torch.from_numpy(mask), t["unit_mask"])
        zero = masked_poisson_nll(torch.zeros_like(out), t["counts"], t["rate"], torch.from_numpy(mask))
        return masked_poisson_nll(out, t["counts"], t["rate"], torch.from_numpy(mask)), zero

    for _ in range(150):
        loss, _ = batch_loss(model, brng)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        loss, rate_only = batch_loss(model, np.random.default_rng(99))
    assert loss < 0.8 * rate_only


def kcl_manifest(tmp_path):
    rows = []
    for i, (ds, subject, batch, seed) in enumerate([("kcl", "AP2_A1", "1", 0), ("kcl", "AP5_B2", "2", 1),
                                                    ("kcl", "AP8_C3", "3", 2), ("001603", "sub-HO1", None, 3)]):
        rng = np.random.default_rng(seed)
        rec = SpikeRecording(spike_times=[np.sort(rng.uniform(0, 10, 30)) for _ in range(2)], duration_s=10.0,
                             meta=RecordingMeta(ds, subject, f"s{i}", extra={"batch": batch} if batch else {}))
        path = rec.save(tmp_path / f"s{i}.npz")
        rows.append({"dataset": ds, "subject": subject, "content_hash": rec.content_hash(), "path": str(path)})
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return manifest


def test_pretraining_never_sees_reserved_or_held_out_kcl_batches(tmp_path):
    m = kcl_manifest(tmp_path)
    everything = load_pretrain_recordings(["kcl", "001603"], manifest=m)
    assert sorted(r.subject for r in everything) == ["AP2_A1", "AP5_B2", "sub-HO1"]  # batch 3 always out
    fold = load_pretrain_recordings(["kcl", "001603"], exclude_kcl_batches={"1"}, manifest=m)
    assert sorted(r.subject for r in fold) == ["AP5_B2", "sub-HO1"]
    assert {r.dataset for r in fold} == {"kcl", "001603"}


def test_balanced_sampling_gives_each_dataset_equal_share():
    """'big' has ~100x more recording time than 'small'; balanced sampling still splits windows ~50/50."""
    recs = fake_recs(n=3, units=(3, 5, 7), bins=500)  # unit count identifies the source recording
    recs[0].dataset, recs[1].dataset, recs[2].dataset = "big", "big", "small"
    recs[0].counts = np.zeros((3, 100_000), np.uint8)
    rng = np.random.default_rng(0)

    def small_share(balance):
        n = [int(k) for _ in range(100) for k in sample_batch(recs, rng, 16, 100, balance_datasets=balance)["unit_mask"].sum(1)]
        return n.count(7) / len(n)

    assert 0.4 < small_share(True) < 0.6
    assert small_share(False) < 0.05
