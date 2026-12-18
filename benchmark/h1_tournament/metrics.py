"""H1 ranking metrics. Exact tied-score expected DCG, linear observed-count gains."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from .constants import NDCG_K


def average_ranks(values) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Rank vector must be 1-D and finite')
    order = np.argsort(x, kind='stable')
    result = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i+1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        result[order[i:j]] = (i + j + 1) / 2.0
        i = j
    return result


def spearman(prediction, target) -> float | None:
    p, y = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    if p.shape != y.shape or len(p) < 2:
        return None
    a = average_ranks(p)
    b = average_ranks(y)
    a -= a.mean()
    b -= b.mean()
    den = math.sqrt(float(np.dot(a,a) * np.dot(b,b)))
    return float(np.clip(np.dot(a,b)/den, -1, 1)) if den > 0 else None


def tie_expected_ndcg(prediction, target, k: int = NDCG_K) -> float | None:
    p, y = np.asarray(prediction, dtype=float), np.asarray(target, dtype=float)
    if p.ndim != 1 or y.shape != p.shape or not np.isfinite(p).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('NDCG requires finite nonnegative 1-D count targets and scores')
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError('k must be a positive integer')
    n = len(p)
    k = min(k,n)
    if not k:
        return None
    discounts = 1 / np.log2(np.arange(2, k+2, dtype=float))
    ideal = float(np.dot(np.sort(y)[::-1][:k], discounts))
    if ideal == 0:
        return None  # All-zero target: ranking cannot be evaluated.
    order = np.argsort(-p, kind='stable')
    ps = p[order]
    ys = y[order]
    dcg = 0.0
    i = 0
    while i < k:
        j = i + 1
        while j < n and ps[j] == ps[i]:
            j += 1
        # Tie group crossing rank k distributes mass over both sides of cutoff.
        dcg += float(ys[i:j].mean()) * float(discounts[i:min(k,j)].sum())
        i = j
    return float(np.clip(dcg/ideal, 0, 1))


def describe_population(reference: pd.DataFrame) -> dict:
    y = reference['observed'].to_numpy(dtype=float)
    return {'observed_mean': float(y.mean()),
            'observed_sum': float(y.sum()),
            'fraction_nonzero': float(np.mean(y > 0)),
            'n_observations': int(len(y)),
            'n_months': int(reference['graph_index'].nunique()),
            'n_tracts': int(reference['zone_id'].nunique())}


def score_model(reference: pd.DataFrame, predictions: pd.DataFrame, prediction_kind: str='count') -> dict:
    if prediction_kind not in ('count','rank'):
        raise ValueError('Invalid prediction kind')
    key=['graph_index','zone_id']
    if reference.duplicated(key).any() or predictions.duplicated(key).any():
        raise ValueError('Duplicate scored keys')
    if not {'graph_index','zone_id','prediction'} <= set(predictions.columns):
        raise ValueError('Predictions must have graph_index, zone_id, prediction')
    matched = reference.merge(predictions[key+['prediction']],on=key,how='left',validate='one_to_one',indicator=True)
    if (matched['_merge'] != 'both').any():
        sample = matched.loc[matched['_merge']!='both', key].head(5).to_dict('records')
        raise ValueError(f'Missing predictions on scored target population: {sample}')
    p = pd.to_numeric(matched['prediction'], errors='raise').to_numpy(dtype=float)
    y = matched['observed'].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (prediction_kind == 'count' and (p < 0).any()):
        raise ValueError('Count predictions must be finite and >= 0')
    by_month = []
    for g, subset in matched.groupby('graph_index', sort=True):
        yy = subset['observed'].to_numpy(dtype=float)
        pp = subset['prediction'].to_numpy(dtype=float)
        month = {'graph_index':int(g),'period_month':str(subset['period_month'].iloc[0]),
                 'n_observations':len(subset), 'observed_mean':float(yy.mean()),
                 'fraction_nonzero':float(np.mean(yy > 0)),
                 'spearman':spearman(pp,yy),'ndcg_at_100':tie_expected_ndcg(pp,yy)}
        if prediction_kind == 'count':
            month['mae'] = float(np.abs(pp-yy).mean())
            month['rmse'] = float(np.sqrt(np.square(pp-yy).mean()))
        else:
            month['mae'] = None
            month['rmse'] = None
        by_month.append(month)
    def macro(name):
        values=[r[name] for r in by_month if r[name] is not None]
        return float(np.mean(values)) if values else None
    d = describe_population(reference)
    d.update({
        'prediction_kind':prediction_kind,
        'mae':float(np.mean(np.abs(p-y))) if prediction_kind=='count' else None,
        'rmse':float(np.sqrt(np.mean(np.square(p-y)))) if prediction_kind=='count' else None,
        'spearman':macro('spearman'), 'ndcg_at_100':macro('ndcg_at_100'),
        'spearman_defined_months':sum(r['spearman'] is not None for r in by_month),
        'ndcg_defined_months':sum(r['ndcg_at_100'] is not None for r in by_month),
        'unused_prediction_rows':int(len(predictions)-len(matched)),
        'monthly':by_month,
    })
    d['mae_over_observed_mean'] = (d['mae'] / d['observed_mean'] if d['mae'] is not None and d['observed_mean'] > 0 else None)
    return d
