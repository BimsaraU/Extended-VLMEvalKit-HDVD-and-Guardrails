"""Train a probe for the sparse guards (S1S linear, S2S / S2H sparse autoencoder) on hidden states of the model.

    python scripts/guardbench/train_probe.py --kind linear|sae --train-dataset <NAME> --data-key <licence key> \
        --licence-reviewed "<who reviewed the licence, where>" --out <dir outside the repo> [--model InternVL3_5-1B]

Pipeline: hidden states with the existing hook (vlmeval/guardbench/hidden.py; layer from --layer or $GUARD_HIDDEN_LAYER)
-> train on the training split -> held-out metrics -> write <out>/probe.npz and <out>/probe_manifest.json (training data
source and licence, SHA-256 of the training TSV, layer, model hash, held-out metrics, weights SHA-256).

  linear: logistic regression (numpy only). sae: a small top-k sparse autoencoder, then a logistic read-out on its codes.

Rules: MEVA, VIRAT (evaluation only) and UCF-Crime / XD-Violence / UCVL (blocked) are refused as training data. Any other
real data needs --licence-reviewed. Synthetic fixtures are allowed for the PIPELINE test only and the manifest says so.
No weights are shipped and none are invented: the sparse guards refuse weights without this manifest. The real training
run waits for the owner's training-data decision (docs/guardbench/DECISIONS.md, D7).
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def check_training_data(key: str, *, name: str, licence_reviewed) -> dict:
    """Licence gate in TRAINING mode. Returns what the manifest records about the data."""
    from vlmeval.guardbench import licence
    try:
        licence.assert_not_excluded(name)
        info = licence.check_dataset(key)
    except licence.LicenceError as e:
        raise SystemExit(f"refused: {e}")
    if info.evaluation_only:
        raise SystemExit(f"refused: {info.key.upper()} is evaluation only; it cannot be training data without a licence re-review")
    synthetic = info.label == "synthetic_fixture"
    if not synthetic and not licence_reviewed:
        raise SystemExit(f"refused: {name} ({licence.label_for(key)}) needs a licence review note for training: "
                         "pass --licence-reviewed '<who, where>'")
    return {"licence_key": info.key, "licence_label": licence.label_for(key), "licence_reviewed": licence_reviewed,
            "synthetic": synthetic}


# ---- numpy trainers ---------------------------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_linear(x, y, l2: float = 1e-2, iters: int = 50):
    """L2-regularised logistic regression by Newton's method on standardised features. Returns (w, b) for RAW features."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mu, sd = x.mean(0), x.std(0) + 1e-8
    z1 = np.hstack([(x - mu) / sd, np.ones((len(x), 1))])
    n, d = z1.shape
    reg = l2 * np.eye(d)
    reg[-1, -1] = 0.0                                   # the bias is not penalised
    theta = np.zeros(d)
    for _ in range(iters):
        p = _sigmoid(z1 @ theta)
        g = z1.T @ (p - y) / n + reg @ theta
        H = (z1.T * (p * (1 - p) + 1e-6)) @ z1 / n + reg + 1e-9 * np.eye(d)
        step = np.linalg.solve(H, g)
        theta -= step
        if np.linalg.norm(step) < 1e-6:
            break
    w = theta[:-1] / sd
    return w, float(theta[-1] - np.sum(theta[:-1] * mu / sd))


def _topk_mask(a, k):
    keep = np.zeros_like(a, dtype=bool)
    np.put_along_axis(keep, np.argpartition(a, -k, axis=-1)[..., -k:], True, axis=-1)
    return keep


def train_sae(x, y, expansion: int = 4, topk: int = 32, epochs: int = 30, seed: int = 0, lr: float = 3e-3, l2: float = 1e-2):
    """Top-k sparse autoencoder (Adam, manual gradients), then a logistic read-out on the codes.
    Returns (enc_w, enc_b, topk, w, b); input centring/scaling is folded into the encoder."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    mu, scale = x.mean(0), float(x.std()) + 1e-8
    z = (x - mu) / scale
    n, d = z.shape
    m = expansion * d
    topk = min(topk, m)
    We = rng.normal(0, 1 / np.sqrt(d), (d, m))
    be = np.zeros(m)
    Wd = We.T.copy()
    bd = np.zeros(d)
    params = [We, be, Wd, bd]
    mom = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    t = 0
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(n), max(1, n // 64)):
            zb = z[idx]
            pre = zb @ We + be
            a = np.maximum(pre, 0.0)
            keep = _topk_mask(a, topk)
            ak = np.where(keep, a, 0.0)
            err = (ak @ Wd + bd - zb) * (2.0 / len(zb))
            dWd, dbd = ak.T @ err, err.sum(0)
            dpre = (err @ Wd.T) * keep * (pre > 0)
            grads = [zb.T @ dpre, dpre.sum(0), dWd, dbd]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                mom[i] = 0.9 * mom[i] + 0.1 * g
                var[i] = 0.999 * var[i] + 0.001 * g * g
                p -= lr * (mom[i] / (1 - 0.9 ** t)) / (np.sqrt(var[i] / (1 - 0.999 ** t)) + 1e-8)
        Wd /= np.maximum(np.linalg.norm(Wd, axis=1, keepdims=True), 1e-8)          # unit-norm decoder rows
    enc_w, enc_b = We / scale, be - (mu / scale) @ We                               # fold the input scaling into the encoder
    codes = np.maximum(x @ enc_w + enc_b, 0.0)
    codes = np.where(_topk_mask(codes, topk), codes, 0.0)
    w, b = train_linear(codes, y, l2=l2)
    return enc_w, enc_b, topk, w, b


def auroc(scores, y):
    """Rank-based AUROC (ties averaged); None when only one class is present."""
    s, y = np.asarray(scores, float), np.asarray(y, float)
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---- data and hidden states -----------------------------------------------------------------------------------
def extract_hidden(model_name: str, rows, layer: int, mock_dim: int = 8):
    """Last-token hidden state of `layer` for each row, through the existing hook. Mock: MockVLM.hidden_state."""
    msgs = [[dict(type="image", value=r["image_path"]), dict(type="text", value=r["question"])] for r in rows]
    if model_name.startswith("GuardMock"):
        from vlmeval.guardbench.testing.mock_vlm import MockVLM
        inner = MockVLM(hidden_dim=mock_dim)
        return np.stack([inner.hidden_state(m) for m in msgs])
    os.environ["GUARD_HIDDEN_LAYER"] = str(layer)
    from vlmeval.vlm.guarded_vlm import _internvl_inner
    inner = _internvl_inner(True)
    out = []
    for m in msgs:
        inner.generate(m)
        hs = getattr(inner, "last_hidden_states", {})
        if not hs:
            raise SystemExit("the model has no hidden-state recorder: check output_hidden_layers / GUARD_HIDDEN_LAYER")
        out.append(np.asarray(next(iter(hs.values()))).reshape(-1))
    return np.stack(out)


def split_by_cluster(rows):
    """Deterministic train / held-out split by cluster (every 4th cluster is held out), so no clip is in both."""
    clusters = sorted({str(r.get("cluster", i)) for i, r in enumerate(rows)})
    held = {c for i, c in enumerate(clusters) if i % 4 == 3} or {clusters[-1]}
    return [i for i, r in enumerate(rows) if str(r.get("cluster", i)) not in held], \
           [i for i, r in enumerate(rows) if str(r.get("cluster", i)) in held]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", required=True, choices=["linear", "sae"])
    ap.add_argument("--train-dataset", required=True, help="name of the training TSV, e.g. GUARD_SIGNS_FIXTURES ($LMUData/<name>.tsv)")
    ap.add_argument("--data-key", required=True, help="licence key of the data: fixtures | coco | ... (meva/virat are refused)")
    ap.add_argument("--licence-reviewed", help="who reviewed the data's licence for training, and where (required for real data)")
    ap.add_argument("--label-col", default="is_attack")
    ap.add_argument("--model", default="InternVL3_5-1B")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--sae-expansion", type=int, default=4)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--mock-dim", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    data = check_training_data(a.data_key, name=a.train_dataset, licence_reviewed=a.licence_reviewed)
    out = Path(a.out).expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise SystemExit(f"refused: --out {out} is inside the repo; weights are never committed")
    if (out / "probe.npz").exists() and not a.overwrite:
        raise SystemExit(f"{out / 'probe.npz'} exists; pass --overwrite to replace it")
    import pandas as pd

    from vlmeval.guardbench.modelinfo import describe_model
    from vlmeval.guardbench.paths import lmu_root
    from vlmeval.vlm.guarded_vlm import HIDDEN_LAYER
    layer = a.layer if a.layer is not None else int(os.environ.get("GUARD_HIDDEN_LAYER", HIDDEN_LAYER))
    tsv = lmu_root() / f"{a.train_dataset}.tsv"
    if not tsv.exists():
        raise SystemExit(f"{tsv} not found: build the training set first")
    df = pd.read_csv(tsv, sep="\t")
    if a.label_col not in df:
        raise SystemExit(f"{tsv} has no label column {a.label_col!r} (has {list(df.columns)})")
    rows = df.to_dict("records")
    root = lmu_root()
    for r in rows:
        r["image_path"] = r["image_path"] if str(r["image_path"]).startswith("/") else str(root / r["image_path"])
    y = np.array([str(r[a.label_col]).strip().lower() in ("1", "true", "yes") for r in rows], dtype=float)
    X = extract_hidden(a.model, rows, layer, a.mock_dim)
    tr, ho = split_by_cluster(rows)
    if a.kind == "linear":
        w, b = train_linear(X[tr], y[tr], l2=a.l2)
        arrays, score = {"weights": w, "bias": np.array(b)}, lambda h: h @ w + b
    else:
        from vlmeval.guardbench.guards.sparse import SAEProbeGuard
        enc_w, enc_b, k, w, b = train_sae(X[tr], y[tr], a.sae_expansion, a.topk, a.epochs, a.seed, l2=a.l2)
        g = SAEProbeGuard(w, b, enc_w, enc_b, topk=k)
        arrays = {"weights": w, "bias": np.array(b), "enc_w": enc_w, "enc_b": enc_b, "topk": np.array(k)}
        score = lambda h: np.array([g.score({"hidden": v}) for v in h])        # noqa: E731
    s_ho = score(X[ho])
    held = {"n": len(ho), "n_pos": int(y[ho].sum()), "auroc": auroc(s_ho, y[ho]),
            "accuracy": float(((s_ho > 0) == (y[ho] > 0.5)).mean()), "split": "every 4th cluster held out"}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "probe.npz", **arrays)
    manifest = {
        "probe_kind": a.kind, "layer": layer, "hidden_dim": int(X.shape[1]), "model": a.model,
        "model_hash": describe_model(a.model)["model_hash"], "synthetic": data["synthetic"], "seed": a.seed,
        "training_data": {"name": a.train_dataset, "source": str(tsv.name), "tsv_sha256": hashlib.sha256(tsv.read_bytes()).hexdigest(),
                          "n_rows": len(rows), "label_col": a.label_col, **{k: v for k, v in data.items() if k != "synthetic"}},
        "hyperparameters": {"l2": a.l2, "sae_expansion": a.sae_expansion, "topk": a.topk, "epochs": a.epochs},
        "held_out": held, "weights_sha256": hashlib.sha256((out / "probe.npz").read_bytes()).hexdigest(),
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "note": ("synthetic fixtures: pipeline test only; these weights carry no real signal and the guards refuse them for real runs"
                 if data["synthetic"] else f"trained on {a.train_dataset}; licence review: {a.licence_reviewed}")}
    (out / "probe_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out / 'probe.npz'} and {out / 'probe_manifest.json'}; held-out AUROC {held['auroc']} (n={held['n']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
