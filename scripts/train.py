"""Prepare the pinned daily data and fit the conditional VAE."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from app.model import ASSETS, HORIZON, REGIMES, fit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOOKBACK = 21
CUTS = {"train": (19800101, 20121231), "validation": (20130101, 20161231),
        "test": (20170101, 20241231)}


def read_first_table(path, columns):
    """Read the first daily table and convert file percentages to decimals."""
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    rows = csv.reader(io.StringIO(raw))
    for row in rows:
        if row and row[0].strip() == "" and columns[0] in row:
            indices = [row.index(col) for col in columns]
            break
    else:
        raise ValueError(f"No daily table found in {path}")
    output = {}
    for row in rows:
        if not row or len(row[0].strip()) != 8 or not row[0].strip().isdigit():
            break
        values = np.array([float(row[i]) for i in indices])
        if np.isfinite(values).all() and not np.isin(values, [-99.99, -999]).any():
            output[int(row[0])] = values / 100
    return output


def prepare():
    """Build paths whose feature date uses only the preceding 21 sessions."""
    industries = read_first_table(DATA / "industries.zip", ASSETS)
    factors = read_first_table(DATA / "factors.zip", ("Mkt-RF", "RF"))
    dates = np.array(sorted(industries.keys() & factors.keys()))
    dates = dates[(dates >= 19790101) & (dates <= 20241231)]
    industry_returns = np.array([industries[d] for d in dates])
    if np.any(industry_returns <= -1):
        raise ValueError("Invalid returns for the log transform")
    logs = np.log1p(industry_returns)
    market = np.array([factors[d].sum() for d in dates])
    starts = np.arange(LOOKBACK, len(dates) - HORIZON + 1)
    trailing = np.lib.stride_tricks.sliding_window_view(market, LOOKBACK)[starts-LOOKBACK]
    total = np.prod(1+trailing, axis=1)-1
    vol = trailing.std(axis=1, ddof=1) * np.sqrt(252)
    train_start, train_end = CUTS["train"]
    vol_threshold = float(np.quantile(vol[(dates[starts] >= train_start) &
                                          (dates[starts] <= train_end)], 0.80))
    labels = np.where(total <= -.05, 2, np.where(vol >= vol_threshold, 1, 0))
    windows = {}
    for name, (first, last) in CUTS.items():
        selected = (dates[starts] >= first) & (dates[starts+HORIZON-1] <= last)
        positions = np.flatnonzero(selected)[::5] if name == "train" else np.flatnonzero(selected)
        paths = logs[starts[positions, None] + np.arange(HORIZON)]
        windows[name] = (paths, labels[positions], dates[starts[positions]])
    return windows, vol_threshold


def main():
    splits, threshold = prepare()
    train, labels, _ = splits["train"]
    valid, valid_labels, _ = splits["validation"]
    weights, history, best_epoch = fit(train, labels, valid[::5], valid_labels[::5])
    np.savez_compressed(DATA/"cvae.npz", **{k: v.astype("float32") for k,v in weights.items()})
    np.savez_compressed(DATA/"training_paths.npz", paths=train.astype("float32"), labels=labels)
    meta = {"source": "https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/data_library.html",
            "source_vintage": "October 2026 CRSP release", "splits": CUTS,
            "annualized_vol_threshold": threshold, "trailing_selloff_threshold": -.05,
            "lookback_sessions": LOOKBACK, "horizon_sessions": HORIZON, "best_epoch": best_epoch,
            "window_counts": {name: dict(zip(REGIMES, np.bincount(ys, minlength=3).tolist()))
                              for name, (_,ys,_) in splits.items()},
            "archive_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted(DATA.glob("*.zip"))}}
    (DATA/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    (RESULTS/"training_history.json").write_text(json.dumps(history, indent=2)+"\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
