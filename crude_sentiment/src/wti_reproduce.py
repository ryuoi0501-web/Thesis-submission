"""Rebuild the fixed-model forecasts and open-to-close results in a fresh local directory."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import wti_next_day_open_close_replay as replay
import wti_next_day_open_close_risk as risk
import wti_next_day_sentiment_trades as study
import wti_net_profit_tests as inference

OHLC = study.ROOT / 'data/kaggle_wti_v191/Crude_Oil_data.csv'


def check_forecasts(stage, manifest, output):
    span = study.SPANS[stage]
    rows = study.decision_rows(study.states_for(span[1]), span)
    predictions = study.forecast_models(rows, manifest)
    archived = study.read_json(study.OUT / f'{stage}.json')
    study.verify(archived['output_sha256'])
    daily = study.read_csv(study.OUT / f'{stage}_daily.csv')
    central = [r for r in daily if r['timing'] == 'same_close' and float(r['cost_bps_per_side']) == study.COST]
    forecasts = []
    for model, inputs in predictions.items():
        for name, estimates in inputs.items():
            expected = [r for r in central if (r['model'], r['input']) == (model, name)]
            if len(estimates) != len(expected):
                raise ValueError('Forecast sample size mismatch')
            for row, estimate, ref in zip(rows, estimates, expected, strict=True):
                threshold = 2 * study.COST / 10000 * abs(row['price'])
                signal = int(estimate > threshold) - int(estimate < -threshold)
                if row['date'] != ref['decision_date'] or signal != int(ref['signal']):
                    raise ValueError(f'{stage}/{model}/{name}: position or date mismatch')
            np.testing.assert_allclose(estimates, [float(r['predicted_change']) for r in expected],
                                       rtol=1e-5, atol=1e-5)
            mae = study.forecast_metrics(rows, estimates)['mae']
            np.testing.assert_allclose(mae, archived['models'][model][name]['forecast']['mae'], atol=1e-5)
            forecasts.append(dict(model=model, input=name, sessions=len(rows), mae=mae))
    study.write_csv(output / f'{stage}_mae.csv', forecasts, list(forecasts[0]))
    return central


def position_changes(daily):
    conditions = {}
    for row in daily:
        key = row['model'], row['input']
        conditions.setdefault(key, {})[row['decision_date']] = (int(row['signal']), float(row['predicted_change']))
    rows = []
    for model in study.MODELS:
        for control in ('news_metadata', 'price_only'):
            for augmented in ('finbert', 'crudebert'):
                base, news = conditions[model, control], conditions[model, augmented]
                if base.keys() != news.keys():
                    raise ValueError('Different decision calendars')
                pairs = [(base[d][0], news[d][0]) for d in base]
                rows.append(dict(model=model, control=control, augmented=augmented, days=len(pairs),
                                 unchanged_position=sum(a == b for a,b in pairs),
                                 flat_to_active=sum(a == 0 and b != 0 for a,b in pairs),
                                 active_to_flat=sum(a != 0 and b == 0 for a,b in pairs),
                                 long_to_short=pairs.count((1,-1)), short_to_long=pairs.count((-1,1)),
                                 opposite_forecast_sign=sum(base[d][1]*news[d][1] < 0 for d in base)))
    return rows


def verify_table(path):
    def read(file):
        with file.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    for row, expected in zip(read(path), read(risk.DIRECTORY / path.name), strict=True):
        if row.keys() != expected.keys():
            raise ValueError(f'Unexpected columns: {path}')
        for key, value in row.items():
            if value == expected[key]:
                continue
            np.testing.assert_allclose(float(value), float(expected[key]), rtol=1e-8, atol=1e-8,
                                       err_msg=f'{path.name}: {key}')


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, baseline, groups, source_hashes = replay.load_signals()
    study.verify(study.read_json(study.ROOT / 'data/reproduction.json')['sha256'])
    reference = study.read_json(risk.DIRECTORY / 'metrics.json')
    if study.sha(OHLC) != reference['ohlc_sha256'] or source_hashes != reference['previous_test_sha256']:
        raise ValueError('Archive or Kaggle v191 checksum mismatch')
    local = study.ROOT / 'data/local_only'
    local.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='replay-', dir=local))
    check_forecasts('validation', manifest, output)
    daily = check_forecasts('test', manifest, output)
    dates = {r['session_date'] for r in groups['ridge', 'price_only']}
    metrics = replay.evaluate(groups, replay.read_bars(OHLC, dates), baseline)
    # The archive also contains the provenance of the original run.
    for key, value in metrics.items():
        if value != reference[key]:
            # JSON dictionaries can acquire numeric differences across NumPy/BLAS builds.
            compare_metrics(value, reference[key], key)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    for filename, rows in [('risk_metrics.csv', risk.evaluate(OHLC)),
                           ('wti_sentiment_position_changes.csv', position_changes(daily))]:
        study.write_csv(output / filename, rows, list(rows[0]))
    inference.main(study.ROOT, OHLC, output)
    for filename in ('risk_metrics.csv', 'wti_sentiment_position_changes.csv', 'wti_profit_vs_flat_12.csv',
                     'wti_profit_pairwise_66.csv'):
        verify_table(output / filename)
    print(f"Verified 12 strategies, {len(dates)} test sessions and 66 pairs. Results: {output}")


def compare_metrics(value, expected, key):
    if isinstance(value, dict):
        if value.keys() != expected.keys():
            raise ValueError(f'{key}: different fields')
        for field in value:
            compare_metrics(value[field], expected[field], f'{key}.{field}')
    elif isinstance(value, (list, tuple)):
        for a,b in zip(value, expected, strict=True):
            compare_metrics(a, b, key)
    elif isinstance(value, (int,float)):
        np.testing.assert_allclose(value, expected, rtol=1e-8, atol=1e-8, err_msg=key)
    elif value != expected:
        raise ValueError(f'{key}: {value!r} differs from {expected!r}')


if __name__ == '__main__':
    main()
