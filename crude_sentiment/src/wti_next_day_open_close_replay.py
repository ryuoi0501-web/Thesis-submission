"""Replay frozen one-day WTI signals at the next session's open and close."""
import argparse
import csv
from collections import defaultdict
from datetime import date
from math import isfinite
from pathlib import Path

import wti_next_day_sentiment_trades as study

DEFAULT_OUT = study.ROOT / "data/local_only/wti_next_day_open_close_v1/metrics.json"
COMPARISONS = (
    ("finbert", "price_only"), ("crudebert", "price_only"), ("crudebert", "finbert"),
    ("finbert", "news_metadata"), ("crudebert", "news_metadata"),
)


def load_signals():
    frozen_path = study.OUT / "frozen.json"
    test_path = study.OUT / "test.json"
    daily_path = study.OUT / "test_daily.csv"
    frozen = study.read_json(frozen_path)
    baseline = study.read_json(test_path)
    if baseline["frozen_sha256"] != study.sha(frozen_path):
        raise ValueError("Frozen manifest does not match the previous test")
    study.verify(baseline["output_sha256"])
    with daily_path.open(newline="", encoding="utf-8") as stream:
        groups = group_signals(csv.DictReader(stream), baseline["n"], baseline["span"])
    return frozen, baseline, groups, {str(path.relative_to(study.ROOT)): study.sha(path) for path in [frozen_path, test_path, daily_path]}


def group_signals(rows, expected_count, span):
    groups = defaultdict(list)
    for row in rows:
        if row["timing"] != "same_close" or float(row["cost_bps_per_side"]) != study.COST:
            continue
        decision, target = row["decision_date"], row["next_price_date"]
        if not span[0] <= decision < target == row["exit_date"] <= span[1]:
            raise ValueError(f"Unexpected session dates: {decision}, {target}")
        position = int(row["signal"])
        if position not in (-1, 0, 1):
            raise ValueError(f"Invalid position: {position}")
        groups[row["model"], row["input"]].append({
            "decision_date": decision, "session_date": target, "signal": position,
            "reference_close": float(row["reference_close"]), "next_close": float(row["next_close"]),
            "previous_net_usd": float(row["net_usd"]),
            "news_complete_nonempty": row["news_complete_nonempty"] == "True",
        })
    if set(groups) != {(model, name) for model in study.MODELS for name in study.INPUTS}:
        raise ValueError("Incomplete model/input coverage")
    calendar = None
    for group in groups.values():
        group.sort(key=lambda row: row["decision_date"])
        signature = [(r["decision_date"], r["session_date"], r["reference_close"],
                      r["next_close"], r["news_complete_nonempty"]) for r in group]
        if len(group) != expected_count or len({r["session_date"] for r in group}) != expected_count:
            raise ValueError("Unexpected number of distinct sessions")
        if calendar is None:
            calendar = signature
        if signature != calendar:
            raise ValueError("Strategies do not share the same dates and reference prices")
    return groups


def read_bars(path, required_dates):
    bars = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = {field.strip().lower(): field for field in reader.fieldnames or ()}
        if not {"date", "open", "close"} <= fields.keys():
            raise ValueError("OHLC CSV needs date, open, and close columns")
        for row in reader:
            session = date.fromisoformat(row[fields["date"]].strip()).isoformat()
            if session not in required_dates:
                continue
            if session in bars:
                raise ValueError(f"Duplicate OHLC session: {session}")
            prices = [float(row[fields[key]]) for key in ("open", "close")]
            if any(not isfinite(price) for price in prices):
                raise ValueError(f"Nonfinite OHLC price: {session}")
            bars[session] = tuple(round(price, 2) for price in prices)
    missing = required_dates - bars.keys()
    if missing:
        raise ValueError(f"Missing OHLC sessions: {', '.join(sorted(missing))}")
    return bars


def trade(row, bar, bps, position):
    entry, exit_price = bar
    size = study.BARRELS
    gross = position * size * (exit_price - entry)
    costs = abs(position) * size * (abs(entry) + abs(exit_price)) * bps / 10000
    return {"decision_date": row["session_date"], "entry": entry, "exit": exit_price,
            "signal": position, "gross_usd": gross, "cost_usd": costs, "net_usd": gross - costs}


def infer_paired(records):
    contrasts = {}
    for model in study.MODELS:
        for left, right in COMPARISONS:
            differences = [a["net_usd"] - b["net_usd"] for a, b in
                           zip(records[model, left], records[model, right], strict=True)]
            contrasts[f"{model}:{left}-{right}"] = study.estimate(differences)
    vs_flat = {f"{model}:{name}": study.estimate([r["net_usd"] for r in trades])
               for (model, name), trades in records.items()}
    for family in (contrasts, vs_flat):
        p_values = {key: value["p_one_sided_block10"] for key, value in family.items()}
        for key, adjusted in study.holm(p_values).items():
            family[key]["holm_p"] = adjusted
    return contrasts, vs_flat


def evaluate(groups, bars, baseline):
    calendar = groups["ridge", "price_only"]
    close_mismatch = [r["session_date"] for r in calendar
                      if abs(bars[r["session_date"]][1] - r["next_close"]) > .005]
    results, central = {}, {}
    for (model, name), group in groups.items():
        reports = {}
        for bps in study.COSTS:
            records = [trade(r, bars[r["session_date"]], bps, r["signal"]) for r in group]
            reports[str(bps)] = study.trade_stats(records)
            if bps == study.COST:
                central[model, name] = records
        previous = baseline["models"][model][name]
        previous_net = sum(r["previous_net_usd"] for r in group)
        current = reports[str(study.COST)]
        if abs(previous_net - previous["trading"]["same_close"][str(study.COST)]["net_usd"]) > 1e-6:
            raise ValueError("Previous test capture does not reconcile")
        overnight = sum(r["signal"] * study.BARRELS *
                        (bars[r["session_date"]][0] - r["reference_close"]) for r in group)
        results.setdefault(model, {})[name] = {
            "trading": reports,
            "complete_news_trading": study.trade_stats([record for r, record in zip(group, central[model, name], strict=True)
                                                         if r["news_complete_nonempty"]]),
            "unchanged_close_to_close_forecast": previous["forecast"],
            "previous_close_to_close_net_usd": previous_net,
            "removed_signed_overnight_gross_usd": overnight,
            "difference_in_net_usd": current["net_usd"] - previous_net,
        }
    benchmarks = {str(bps): {name: study.trade_stats([trade(r, bars[r["session_date"]], bps, position)
                                                     for r in calendar])
                             for name, position in (("flat", 0), ("daily_long", 1), ("daily_short", -1))}
                  for bps in study.COSTS}
    paired, vs_flat = infer_paired(central)
    return {
        "eligible_sessions": len(calendar),
        "first_decision": calendar[0]["decision_date"],
        "execution_span": [calendar[0]["session_date"], calendar[-1]["session_date"]],
        "complete_nonempty_news_sessions": sum(r["news_complete_nonempty"] for r in calendar),
        "close_matches_eia_to_cent": len(calendar) - len(close_mismatch),
        "close_mismatch_sessions": close_mismatch,
        "models": results, "benchmarks": benchmarks, "paired_inputs": paired, "versus_flat": vs_flat,
        "bootstrap": {"kind": "paired stationary by session", "blocks": study.BLOCKS, "draws": study.DRAWS,
                      "seed_base": study.SEED, "holm_families": {"paired_inputs": len(paired), "versus_flat": len(vs_flat)}},
        "sharpe_reason": baseline["sharpe_reason"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ohlc", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Source, version, and original file name")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    frozen, baseline, groups, previous_hashes = load_signals()
    required_dates = {r["session_date"] for r in groups["ridge", "price_only"]}
    result = evaluate(groups, read_bars(args.ohlc, required_dates), baseline)
    study.write_json(args.output, {
        "execution": "next exchange session open to that same session close",
        "ohlc_source": args.source, "ohlc_sha256": study.sha(args.ohlc),
        "previous_test_sha256": previous_hashes, "code_sha256": study.sha(Path(__file__)),
        "barrels": frozen["barrels_per_trade"], "reference_cost_bps_per_side": study.COST,
        "threshold_multiplier": frozen["threshold_multiplier"],
        **result,
    })
    print(f"{result['eligible_sessions']} sessions, {result['close_matches_eia_to_cent']} EIA close matches. {args.output}")


if __name__ == "__main__":
    main()
