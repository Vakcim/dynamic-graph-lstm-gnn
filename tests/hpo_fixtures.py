"""Small prepared panels used to test the LSTM search protocol."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_prepared_panel(root, dataset="synthetic", test_shift=0.0):
    """Export a deterministic panel with missing inputs and an unscored node.

    Only test features and raw targets change when test_shift is nonzero.
    The fixture has 24 training, eight validation and eight test calendar rows.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    count, history = 40, 4
    nodes = ["node_0", "node_1", "node_2"]
    rng = np.random.default_rng(42)
    values = np.zeros((count, len(nodes)), dtype=float)
    innovations = rng.normal(0.0, 0.1, size=values.shape)
    for row in range(1, count):
        values[row] = 0.55 * values[row - 1] + 0.15 * np.roll(values[row - 1], 1) + innovations[row]
    if dataset == "moex":
        values = -8.0 + values
    elif dataset == "metr_la":
        values = 40.0 + 5.0 * values
    values[24 + 8:] += float(test_shift)
    values[0, 0] = np.nan
    values[2, 1] = np.nan
    values[25, 2] = np.nan
    values[32:, 2] = np.nan
    values[-1] = np.nan
    raw = np.exp(values) if dataset == "moex" else values.copy()
    labels = np.asarray(["train"] * 24 + ["val"] * 8 + ["test"] * 8)
    if dataset == "synthetic":
        times = pd.Index(np.arange(count), name="time")
        time_kind = "integer"
    else:
        times = pd.date_range("2020-01-01", periods=count, freq="5min" if dataset == "metr_la" else "D", name="time")
        time_kind = "datetime"
    features = pd.DataFrame(values, index=times, columns=nodes)
    originals = pd.DataFrame(raw, index=times, columns=nodes)
    for split in ("train", "val", "test"):
        folder = root / split
        folder.mkdir(exist_ok=True)
        for name, frame in (("series.csv", features), ("raw_values.csv", originals),
                            ("observed_mask.csv", features.notna().astype(np.uint8))):
            frame.loc[labels == split].to_csv(folder / name, index=True, float_format="%.17g")
    pd.DataFrame({"time": times, "segment_id": np.zeros(count, dtype=int), "split": labels}).to_csv(root / "calendar.csv", index=False)
    samples = [{"origin_row": row - 1, "target_row": row, "split": labels[row],
                "kept": bool(row >= history and np.isfinite(values[row]).any())}
               for row in range(count)]
    pd.DataFrame(samples).to_csv(root / "samples.csv", index=False)
    schema = {"node_order": nodes, "history": history, "horizon": 1,
              "n_features": 1, "time_kind": time_kind}
    (root / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    means = features.loc[labels == "train"].mean().to_dict()
    (root / "train_input_mean.json").write_text(json.dumps(means), encoding="utf-8")
    source = features.to_csv(float_format="%.17g") + originals.to_csv(float_format="%.17g")
    manifest = {
        "source_data_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "file_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(root.rglob("*")) if path.is_file() and path.name != "manifest.json"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


TRAINING = {"max_epochs": 2, "min_epochs": 1, "patience": 1,
            "gradient_clip": 1.0, "cpu_threads": 1, "device": "cpu"}
SPACE = {
    "hidden_size": [4, 8], "num_layers": [1, 2], "dropout": [0.0, 0.2],
    "learning_rate": [0.001, 0.003], "weight_decay": [0.0, 0.0001],
    "batch_size": [4, 8],
}
