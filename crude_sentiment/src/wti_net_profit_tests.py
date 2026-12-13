"""Usage: python wti_net_profit_tests.py PROJECT_DIR VERIFIED_OHLC_CSV OUTPUT_DIR"""
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def verify(path, expected_sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"Input hash mismatch: {path}")


def bootstrap_indices(n, draws, block, seed):
    rng = np.random.default_rng(seed + block)
    restart = rng.random((draws, n)) < 1 / block
    starts = rng.integers(n, size=(draws, n))
    indices = starts.copy()
    for i in range(1, n):
        indices[:, i] = np.where(restart[:, i], starts[:, i], (indices[:, i - 1] + 1) % n)
    return indices


def report(x, indices, two_sided=False):
    mean = float(np.mean(x))
    samples = x[indices].mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    centered = samples - mean
    extreme = abs(centered) >= abs(mean) if two_sided else centered >= mean
    return dict(mean_usd=mean, ci_low=float(lower), ci_high=float(upper),
                p_raw=(1 + int(extreme.sum())) / (len(samples) + 1))


def adjust(rows):
    highest = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p_raw"])):
        highest = max(highest, (len(rows) - rank) * row["p_raw"])
        row["p_holm"] = min(highest, 1.)


def export(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(project, source, out):
    archived = json.loads((project / "data/wti_next_day_open_close_v1/metrics.json").read_text())
    verify(source, archived["ohlc_sha256"])
    for name, expected in archived["previous_test_sha256"].items():
        verify(project / name, expected)
    with source.open(encoding="utf-8-sig") as stream:
        bars = {r["date"]: (round(float(r["open"]), 2), round(float(r["close"]), 2))
                for r in csv.DictReader(stream)}
    cfg = archived["bootstrap"]
    groups = {}
    cost = archived["reference_cost_bps_per_side"]
    with (project / "data/wti_next_day_sentiment_trades_v1/test_daily.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["timing"] != "same_close" or float(r["cost_bps_per_side"]) != cost:
                continue
            key = (r["model"], r["input"])
            date = r["next_price_date"]
            entry, close = bars[date]
            if date != r["exit_date"] or abs(close - float(r["next_close"])) >= .005:
                raise ValueError(f"Session mismatch for {key} on {date}")
            position = int(r["signal"])
            gross = position * archived["barrels"] * (close - entry)
            fees = abs(position) * archived["barrels"] * (abs(entry) + abs(close)) * cost / 10000
            daily = groups.setdefault(key, {})
            if date in daily:
                raise ValueError(f"Duplicate session for {key} on {date}")
            daily[date] = gross - fees
    n = archived["eligible_sessions"]
    if len(groups) != 12:
        raise ValueError("Expected 12 combinations of models and inputs")
    dates = sorted(next(iter(groups.values())))
    if len(dates) != n or any(sorted(group) != dates for group in groups.values()):
        raise ValueError("Strategy calendars differ from the archived sample")
    pnl = {key: np.array([group[d] for d in dates]) for key, group in groups.items()}
    indices = bootstrap_indices(n, cfg["draws"], 10, cfg["seed_base"])
    cells = []
    for (model, inputs), x in pnl.items():
        stats = archived["models"][model][inputs]["trading"][str(cost)]
        row = dict(model=model, inputs=inputs, sessions=n, trades=stats["trade_count"],
                   net_usd=float(sum(x)), **report(x, indices))
        np.testing.assert_allclose(row["net_usd"], stats["net_usd"], rtol=1e-8)
        cells.append(row)
    adjust(cells)
    for row in cells:
        ref = archived["versus_flat"][row["model"] + ":" + row["inputs"]]
        np.testing.assert_allclose([row["mean_usd"],row["ci_low"],row["ci_high"],row["p_raw"],row["p_holm"]],
                                   [ref["mean"],*ref["ci95"]["10"],ref["p_one_sided_block10"],ref["holm_p"]])
    cells.sort(key=lambda r: -r["net_usd"])
    for i, row in enumerate(cells, 1):
        row["rank"] = i
    pairs = []
    for a, b in itertools.combinations(pnl, 2):
        pairs.append(dict(left=":".join(a), right=":".join(b),
                          **report(pnl[a] - pnl[b], indices, two_sided=True)))
    adjust(pairs)
    out.mkdir(parents=True, exist_ok=True)
    export(out / "wti_profit_vs_flat_12.csv", cells)
    export(out / "wti_profit_pairwise_66.csv", pairs)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
