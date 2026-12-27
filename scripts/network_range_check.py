"""Why does the network alone order Trujillo's organoids backwards? Thinning check (plan: docs/experiments.md, 2026-12-27).

Trujillo's recordings are far busier than anything in KCL's training data. Every spike of every recording is kept with
the same probability, which keeps the order of the recordings' activity but brings its level into KCL's range, and the
saved KCL final-test networks (variant 18, trained on batches 1-2) score the recordings before and after. A
diagnosis on a test set that was already used: it can't select or improve a model.

Runs on the CPU (13 minutes on the laptop): every third recording date, all 8 wells.

    python scripts/network_range_check.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.kcl import select_wells  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402
from src.training.cross_lab import as_well_data, load_blind  # noqa: E402
from src.training.embed_cache import pool_windows, unit_vectors  # noqa: E402
from src.training.finetune_kcl import stack  # noqa: E402
from src.training.new_lab import evaluate, read_ages, recordings, subgrid_pieces  # noqa: E402
from src.training.pairs_kcl import make_scorer  # noqa: E402

CKPT = Path("checkpoints/enc_multi_exclfinal.pt")
MODELS = "checkpoints/pairs_final/pairs_net_enc_multi_exclfold_final_seed{}_testfinal.pt"
OUT = Path("docs/review/network_range_check.json")
EVERY, N_BINS, SEEDS = 3, 500, (0, 1, 2)


def thin(rec: SpikeRecording, keep: float, rng: np.random.Generator) -> SpikeRecording:
    return SpikeRecording([s[rng.random(len(s)) < keep] for s in rec.spike_times], rec.duration_s, rec.meta, rec.positions_um)


@torch.no_grad()
def score(rec: SpikeRecording, models) -> dict[str, float]:
    """Mean over the recording's 4 pieces, as in the new-lab test. The frozen encoder is shared by the three seeds."""
    out = {f"net_seed{s}": [] for s in SEEDS} | {"rule_more_spikes": []}
    for d in map(as_well_data, subgrid_pieces(rec)):
        t = stack([(d, a) for a in range(0, d.counts.shape[1] - N_BINS + 1, N_BINS)], N_BINS, "cpu")
        z = unit_vectors(models[0].well.encoder, t)
        for s, m in zip(SEEDS, models):
            out[f"net_seed{s}"].append(float(m(pool_windows(m.well.encoder, z, t["unit_mask"])[None])[0]))
        out["rule_more_spikes"].append(float(d.feats[1]))
    r = {k: float(np.mean(v)) for k, v in out.items()}
    return r | {"net": float(np.mean([r[f"net_seed{s}"] for s in SEEDS]))}


def main() -> None:
    torch.set_num_threads(8)
    models = []
    for s in SEEDS:
        m = make_scorer(CKPT, 0, "cpu")
        m.load_state_dict(torch.load(MODELS.format(s), map_location="cpu", weights_only=False)["state_dict"])
        models.append(m.eval())
    ages = read_ages()
    days = sorted(set(ages.values()))[::EVERY]
    recs = [(s, w, load_blind(p)) for s, w, p in recordings() if ages[s] in days]
    top = max(w.load().n_spikes / 300 for w in select_wells())  # busiest KCL training recording, spikes/s on 16 electrodes
    busiest = max(p.n_spikes / p.duration_s for _, _, r in recs for p in subgrid_pieces(r))
    keep = top / busiest
    print(f"{len(recs)} recordings on {len(days)} dates; KCL's busiest training recording {top:.1f} spikes/s, Trujillo's "
          f"busiest piece {busiest:.0f}: keeping {keep:.1%} of the spikes", flush=True)
    out = {"dates": len(days), "recordings": len(recs), "keep_probability": keep, "conditions": {}}
    for name in ("original", "thinned"):
        t0, scored, rng = time.time(), {}, np.random.default_rng(0)
        for s, w, r in recs:
            x = thin(r, keep, rng) if name == "thinned" else r
            scored[s] = {"subject": w, "n_active": 64, "scores": score(x, models)}
        res = evaluate(scored, ages, ["net", *(f"net_seed{s}" for s in SEEDS), "rule_more_spikes"], bar="rule_more_spikes")
        out["conditions"][name] = {m: {"pair_accuracy": v["pair_accuracy"], "ci95": v["ci95"], "n_pairs": v["n_pairs"]}
                                   for m, v in res.items()}
        print(f"{name:9}", "  ".join(f"{m} {v['pair_accuracy']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for m, v in res.items()),
              f"({time.time() - t0:.0f} s)", flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
