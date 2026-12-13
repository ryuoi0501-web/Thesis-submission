"""Fixed-model inference and statistics for the final WTI comparison."""
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import numpy as np
import torch
from safetensors.numpy import load as restore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/wti_next_day_sentiment_trades_v1'
SPANS = {'validation': ('2023-07-03','2023-09-29'), 'test': ('2023-10-02','2024-04-05')}
MODELS = ('ridge','gru','bigru')
INPUTS = ('price_only','news_metadata','finbert','crudebert')
COST = 3.3
COSTS = (0.,3.3,6.6)
BARRELS = 1000
BLOCKS = (5,10,20)
DRAWS = 2000
SEED = 20261120
SEEDS = (7,42,2026)
HORIZONS = (1,3)
ORIGIN = '2022-07-01'
WINDOW = 5
PRICE_FEATURES = ('price_deviation','change_1','change_5','volatility')
RESIDUAL_FEATURES = ('residual','residual_change')
NEWS_FEATURES = ('volume','missing','incomplete')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(manifest):
    for name, expected in manifest.items():
        if sha(ROOT / name) != expected:
            raise ValueError('Input or implementation checksum mismatch: ' + name)

def write_new(path, content):
    with path.open('xb') as stream:
        stream.write(content)

def write_json(path, value):
    write_new(path, (json.dumps(value, indent=2) + '\n').encode())

def read_csv(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def write_csv(path,rows,fields):
    import io
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
    write_new(path,buf.getvalue().encode('utf-8'))

def mean(values):
    return sum(values)/len(values) if values else None

def class_metrics(actual,predicted):
    if len(actual)!=len(predicted):raise ValueError('length mismatch')
    labels=[(a,p) for a,p in zip(actual,predicted) if a!=0]
    confusion={str(a):{str(p):0 for p in (-1,0,1)} for a in (-1,1)}
    for a,p in labels:
        if a not in (-1,1) or p not in (-1,0,1):raise ValueError('invalid direction')
        confusion[str(a)][str(p)]+=1
    result={'confusion':confusion,'flat_actual':len(actual)-len(labels),
            'accuracy_nonflat_actual':mean([int(a==p) for a,p in labels]),
            'abstention_rate_nonflat_actual':mean([int(p==0) for _,p in labels])}
    for label,name in ((1,'up'),(-1,'down')):
        tp=sum(a==label and p==label for a,p in labels);support=sum(a==label for a,_ in labels);pred_support=sum(p==label for _,p in labels)
        precision=tp/pred_support if pred_support else None;recall=tp/support if support else None
        f1=2*tp/(support+pred_support) if support else None
        result[name]={'support':support,'precision':precision,'recall':recall,'f1':f1}
    return result

def summary(trades):
    n=len(trades);gross=sum(t['gross_usd'] for t in trades);cost=sum(t['cost_usd'] for t in trades)
    pnl=[t['net_usd'] for t in trades];active=[t for t in trades if t['signal']]
    eq=peak=dd=0.
    for value in pnl:eq+=value;peak=max(peak,eq);dd=max(dd,peak-eq)
    return {'eligible_days':n,'trade_count':len(active),'long_count':sum(t['signal']==1 for t in trades),
            'short_count':sum(t['signal']==-1 for t in trades),'gross_usd':gross,'cost_usd':cost,'net_usd':sum(pnl),
            'mean_net_usd_per_eligible_day':sum(pnl)/n if n else None,'max_drawdown_usd':dd,
            'win_rate_active':sum(t['net_usd']>0 for t in active)/len(active) if active else None}

def holm(items):
    adjusted = {}
    maximum = 0.
    for i,(name,p) in enumerate(sorted(items.items(),key=lambda item:item[1])):
        maximum = max(maximum,(len(items)-i)*p)
        adjusted[name] = min(1.,maximum)
    return adjusted

def previous_day(day):
    return (dt.date.fromisoformat(day)-dt.timedelta(days=1)).isoformat()

def make_states(prices, scores):
    dates = [day for day, _ in prices]
    levels = np.array([value for _,value in prices])
    rows = []
    history = []
    surprises = []
    residual_history = []
    for i,(day,p) in enumerate(prices):
        if day < ORIGIN:
            continue
        if i < 25:
            raise ValueError('insufficient price history')
        # All complete UTC dates between successive settlements, including weekends.
        batch_dates = []
        batch = previous_day(day)
        while batch >= dates[i-1]:
            batch_dates.append(batch)
            batch = previous_day(batch)
        items = [scores[d] for d in batch_dates]
        total = sum(int(item['headlines_total']) for item in items)
        sums = {}
        for label in ('crudebert','finbert'):
            sums[label] = sum(int(x['headlines_total'])*float(x[f'mean_{label}_score'])
                              for x in items if int(x['headlines_total']))
        amount = sums['crudebert']
        history.append(amount)
        trailing = np.array(history[-5:])
        sigma = trailing.std()
        surprise = float((amount-trailing.mean())/sigma) if sigma>1e-9 else 0.
        surprises.append(surprise)
        reference = levels[i-20:i+1]
        relative = np.diff(reference)/np.maximum(abs(reference[:-1]),1.)
        residual = float(p-np.mean(levels[i-4:i+1]))
        residual_change = residual-residual_history[-1] if residual_history else 0.
        residual_history.append(residual)
        rows.append({
            'date':day,'last_news':max(batch_dates),'first_price':dates[i-20],'price':float(p),
            'price_deviation':float(p-levels[i-19:i+1].mean()),
            'change_1':float(p-levels[i-1]),'change_5':float(p-levels[i-5]),
            'volatility':float(np.std(np.diff(reference))),'risk':float(np.sqrt(np.mean(relative**2))),
            'residual':residual,'residual_change':residual_change,
            'volume':float(np.log1p(total)),'missing':float(total==0),
            'incomplete':float(any(item['coverage_status']!='complete' for item in items)),
            'mean':float(amount/total) if total else 0.,'surprise':surprise,
            'cumulative':float(sum(surprises[-15:])),
            'finbert_sign':float(sums['finbert']),
        })
    if not all(s['last_news']<s['date'] for s in rows):
        raise ValueError('news timestamps are not before decision date')
    return rows

def columns(branch,sentiment):
    base = {'price':PRICE_FEATURES,'residual':RESIDUAL_FEATURES,
            'both':PRICE_FEATURES+RESIDUAL_FEATURES}[branch]
    if sentiment=='price_only':
        return base+('zero',)*(len(NEWS_FEATURES)+1)
    return base+NEWS_FEATURES+(sentiment,)

def matrix(rows,names):
    return np.array([[[0. if name=='zero' else state[name] for name in names] for state in row['window']]
                     for row in rows],dtype=np.float32)

class Recurrent(torch.nn.Module):
    def __init__(self,n_features,bidirectional):
        super().__init__()
        directions = 2 if bidirectional else 1
        self.sequence = torch.nn.GRU(n_features,8,batch_first=True,bidirectional=bidirectional)
        self.head = torch.nn.Sequential(torch.nn.Linear(directions*8,8),torch.nn.ReLU(),
                                        torch.nn.Linear(8,4),torch.nn.ReLU(),torch.nn.Linear(4,len(HORIZONS)))

    def forward(self,x):
        _, hidden = self.sequence(x)
        return self.head(hidden.transpose(0,1).flatten(1))

def predict_unit(unit,rows):
    names = columns(unit['branch'],unit['sentiment'])
    t = unit['tensors']
    x = (matrix(rows,names)-t['x_mean'])/t['x_sigma']
    if unit['kind']=='ridge':
        prediction = x.reshape(len(x),-1) @ t['coef'].T+t['intercept']
    else:
        samples = []
        for seed in SEEDS:
            model = Recurrent(len(names),unit['kind']=='bigru')
            prefix = f'{seed}.'
            model.load_state_dict({name[len(prefix):]:torch.from_numpy(value.copy())
                                   for name,value in t.items() if name.startswith(prefix)})
            with torch.inference_mode():
                samples.append(model(torch.from_numpy(x)).numpy())
        prediction = np.mean(samples,axis=0)
    return prediction*t['y_sigma']+t['y_mean']

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def decision_rows(states, span):
    rows = []
    for i in range(WINDOW - 1, len(states) - 1):
        state, following = states[i : i + 2]
        if not (span[0] <= state["date"] < following["date"] <= span[1]):
            continue
        later = states[i + 2] if i + 2 < len(states) and states[i + 2]["date"] <= span[1] else None
        window = states[i - WINDOW + 1 : i + 1]
        if any(not (s["last_news"] < s["date"] <= state["date"]) for s in window):
            raise ValueError("News inputs are not dated before their decision date")
        rows.append({
            "date": state["date"], "next_date": following["date"], "price": state["price"],
            "next_price": following["price"], "later_date": later["date"] if later else None,
            "later_price": later["price"] if later else None,
            "state": state, "window": window,
        })
    return rows

def forecast_models(rows, manifest):
    return {
        model: {name: predict_unit({**unit, "tensors": restore((ROOT / unit["file"]).read_bytes())}, rows)[:, 0]
                for name, unit in inputs.items()}
        for model, inputs in manifest["units"].items()
    }

def forecast_metrics(rows, predictions):
    changes = np.array([row["next_price"] - row["price"] for row in rows])
    errors = predictions - changes
    direction = class_metrics(np.sign(changes).astype(int).tolist(),
                                         np.sign(predictions).astype(int).tolist())
    f1 = [direction[key]["f1"] for key in ("up", "down")]
    recall = [direction[key]["recall"] for key in ("up", "down")]
    return {
        "n": len(rows), "mae": float(np.mean(abs(errors))), "mse": float(np.mean(errors ** 2)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))), "mean_error": float(np.mean(errors)),
        "mape_percent": float(100 * np.mean(abs(errors / np.array([row["next_price"] for row in rows])))),
        "macro_f1": float(np.mean(f1)) if None not in f1 else None,
        "balanced_accuracy": float(np.mean(recall)) if None not in recall else None,
        "direction": direction,
    }

def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None

def trade_stats(records):
    base = summary(records)
    active = [r for r in records if r["signal"]]
    wins = [r["net_usd"] for r in active if r["net_usd"] > 0]
    losses = [r["net_usd"] for r in active if r["net_usd"] < 0]
    best = max(active, key=lambda r: r["net_usd"], default=None)
    worst = min(active, key=lambda r: r["net_usd"], default=None)
    pnl = np.array([r["net_usd"] for r in records])
    by_month = {}
    for row in records:
        by_month.setdefault(row["decision_date"][:7], []).append(row["net_usd"])
    return {
        **base, "no_trade_days": len(records) - len(active), "winning_trades": len(wins),
        "losing_trades": len(losses), "flat_trades": len(active) - len(wins) - len(losses),
        "profit_factor": float(sum(wins)/-sum(losses)) if losses else None,
        "mean_net_per_trade_usd": mean_or_none([r["net_usd"] for r in active]),
        "mean_win_usd": mean_or_none(wins), "mean_loss_usd": mean_or_none(losses),
        "stdev_daily_net_usd": float(np.std(pnl, ddof=1)) if len(pnl) > 1 else None,
        "long_net_usd": sum(r["net_usd"] for r in active if r["signal"] == 1),
        "short_net_usd": sum(r["net_usd"] for r in active if r["signal"] == -1),
        "best_day": {k: best[k] for k in ("decision_date", "net_usd")} if best else None,
        "worst_day": {k: worst[k] for k in ("decision_date", "net_usd")} if worst else None,
        "net_ex_best_day_usd": base["net_usd"] - best["net_usd"] if best else 0.,
        "half_net_usd": [float(x.sum()) for x in np.array_split(pnl, 2)],
        "monthly_net_usd": {month: sum(values) for month, values in by_month.items()},
        "direction_after_threshold": class_metrics(
            [int(np.sign(r["exit"]-r["entry"])) for r in records], [r["signal"] for r in records]),
    }

def stationary_indices(n, block):
    rng = np.random.default_rng(SEED + block)
    reset = rng.random((DRAWS, n)) < 1 / block
    starts = rng.integers(n, size=(DRAWS, n))
    indices = starts.copy()
    for t in range(1, n):
        indices[:, t] = np.where(reset[:, t], starts[:, t], (indices[:, t-1]+1) % n)
    return indices

def estimate(values, mask=None):
    x = np.asarray(values, dtype=float)
    selected = np.ones(len(x), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    avg = float(x[selected].mean())
    intervals = {}
    main = None
    for block in BLOCKS:
        indices = stationary_indices(len(x), block)
        retained = selected[indices]
        count = retained.sum(axis=1)
        draws = (x[indices] * retained).sum(axis=1)[count > 0] / count[count > 0]
        low, high = np.quantile(draws, [.025, .975]).tolist()
        intervals[str(block)] = [low, high]
        if block == 10:
            main = draws
    p = (1+np.count_nonzero(main-avg >= avg)) / (len(main)+1)
    return {"n": int(selected.sum()), "mean": avg, "ci95": intervals, "p_one_sided_block10": float(p)}

def states_for(end):
    prices = [(row['date'], float(row['contract1'])) for row in read_csv(ROOT / 'data/raw_market/market_raw.csv') if row['contract1'] and row['date'] <= end]
    dates = [date for date, _ in prices]
    if dates != sorted(set(dates)) or not all(math.isfinite(value) for _, value in prices):
        raise ValueError('Invalid EIA price calendar')
    scores = {row['batch_date_utc']: row for row in read_csv(ROOT / 'data/gdelt_sentiment_20190923_20260921_merged/daily_sentiment.csv')}
    states = make_states(prices, scores)
    for state in states:
        count = round(np.expm1(state['volume']))
        state['finbert_mean'] = state['finbert_sign'] / count if count else 0.
        if not -1.000001 <= state['finbert_mean'] <= 1.000001:
            raise ValueError('Invalid FinBERT daily mean')
    return states
