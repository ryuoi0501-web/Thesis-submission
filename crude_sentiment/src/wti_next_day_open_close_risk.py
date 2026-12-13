"""Evaluate risk for the archived next-session open-to-close WTI replay."""
import argparse
from pathlib import Path

import numpy as np

import wti_next_day_open_close_replay as replay
import wti_next_day_sentiment_trades as study


DIRECTORY = study.ROOT / "data/wti_next_day_open_close_v1"


def tail_losses(pnl):
    """Historical 95% VaR and ES in dollars. Integrate exactly 5% of the sample mass."""
    losses = np.sort(-pnl, axis=-1)[..., ::-1]
    whole, remainder = divmod(losses.shape[-1], 20)
    var = losses[..., whole]
    total = losses[..., :whole].sum(axis=-1) + (remainder / 20) * var
    return var, total / (losses.shape[-1] / 20)


def summarize(trades, draws):
    stats = study.trade_stats(trades)
    pnl = np.array([t["net_usd"] for t in trades])
    active = np.array([t["signal"] != 0 for t in trades])
    wins = (pnl > 0) & active
    sampled_active = active[draws].sum(axis=1)
    sampled_wins = wins[draws].sum(axis=1)
    usable = sampled_active > 0
    if not usable.any():
        raise ValueError("The winning-trade probability is undefined without active trades")
    win_ci = np.quantile(sampled_wins[usable] / sampled_active[usable], [.025, .975])
    # P(win | active) > 0.5 iff E[win - 0.5 * active] > 0.
    observed = wins.sum() - 0.5 * active.sum()
    centered = sampled_wins - 0.5 * sampled_active - observed
    win_p = (1 + np.count_nonzero(centered >= observed)) / (1 + len(draws))
    var, es = tail_losses(pnl)
    _, sampled_es = tail_losses(pnl[draws])
    es_ci = np.quantile(sampled_es, [.025, .975])
    worst = int(np.argmin(pnl))
    return {
        **{k: stats[k] for k in (
            "eligible_days", "trade_count", "no_trade_days", "winning_trades", "losing_trades",
            "flat_trades", "win_rate_active", "net_usd", "mean_net_usd_per_eligible_day",
            "mean_net_per_trade_usd", "mean_win_usd", "mean_loss_usd", "profit_factor",
            "stdev_daily_net_usd", "max_drawdown_usd",
        )},
        "win_rate_ci95_low": win_ci[0], "win_rate_ci95_high": win_ci[1],
        "win_p_gt_half": win_p, "worst_session": trades[worst]["decision_date"],
        "worst_session_net_usd": pnl[worst],
        "downside_deviation_usd": np.sqrt(np.mean(np.minimum(pnl, 0) ** 2)),
        "historical_var95_usd": var, "historical_es95_usd": es,
        "es95_ci95_low_usd": es_ci[0], "es95_ci95_high_usd": es_ci[1],
        "active_es95_usd": tail_losses(pnl[active])[1],
    }


def evaluate(ohlc):
    reference = study.read_json(DIRECTORY / "metrics.json")
    _, _, groups, hashes = replay.load_signals()
    if hashes != reference["previous_test_sha256"] or study.sha(ohlc) != reference["ohlc_sha256"]:
        raise ValueError("Input files differ from the archived open-to-close experiment")
    dates = {r["session_date"] for r in groups["ridge", "price_only"]}
    bars = replay.read_bars(ohlc, dates)
    cost = reference["reference_cost_bps_per_side"]
    draws = study.stationary_indices(len(dates), 10)
    rows = []
    for (model, inputs), group in groups.items():
        trades = [replay.trade(r, bars[r["session_date"]], cost, r["signal"]) for r in group]
        row = summarize(trades, draws)
        previous = reference["models"][model][inputs]["trading"][str(cost)]
        for k in row.keys() & previous.keys():
            np.testing.assert_allclose(row[k], previous[k], err_msg=f"{model}/{inputs}: {k}")
        np.testing.assert_allclose(row["worst_session_net_usd"], previous["worst_day"]["net_usd"])
        if row["worst_session"] != previous["worst_day"]["decision_date"]:
            raise ValueError("Worst session differs from the historical record")
        profit_test = reference["versus_flat"][f"{model}:{inputs}"]
        rows.append({"model": model, "input": inputs, **row, "profit_p_holm": profit_test["holm_p"]})
    adjusted = study.holm({i: r["win_p_gt_half"] for i, r in enumerate(rows)})
    for i, row in enumerate(rows):
        row["win_p_gt_half_holm"] = adjusted[i]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ohlc", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=DIRECTORY / "risk_metrics.csv")
    args = parser.parse_args()
    results = evaluate(args.ohlc)
    study.write_csv(args.output, results, list(results[0]))
