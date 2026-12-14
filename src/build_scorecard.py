from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'loans.csv'
OUT = ROOT / 'outputs'
FIG = ROOT / 'figures'
SEED = 20261204

TARGET = 'default'
DATE_COL = 'application_date'
ID_COL = 'loan_id'
OOT_CUTOFF = '2025-01-01'

NUM_FEATURES = ['age', 'monthly_income', 'loan_amount', 'loan_term_months', 'bureau_score',
                'delinq_12m', 'credit_utilization_pct', 'debt_to_income_pct']
CAT_FEATURES = ['employment_type', 'home_status', 'loan_purpose']
FEATURES = NUM_FEATURES + CAT_FEATURES

# Score scaling: 600 points at 50:1 good/bad odds, PDO 20
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20
FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def _woe_from_grouped(g):
    total_bad = g['bad'].sum()
    total_good = g['good'].sum()
    g = g.copy()
    g['dist_bad'] = (g['bad'] + 0.5) / (total_bad + 0.5 * len(g))
    g['dist_good'] = (g['good'] + 0.5) / (total_good + 0.5 * len(g))
    g['woe'] = np.log(g['dist_good'] / g['dist_bad'])
    g['iv'] = (g['dist_good'] - g['dist_bad']) * g['woe']
    return g


def _is_monotonic(x):
    d = np.diff(x)
    return np.all(d >= -1e-8) or np.all(d <= 1e-8)


def bin_numeric(series, y, n_bins=5):
    x = series.astype(float)
    try:
        cats = pd.qcut(x, q=n_bins, duplicates='drop')
    except Exception:
        cats = pd.cut(x, bins=min(n_bins, max(2, x.nunique(dropna=True))))
    df = pd.DataFrame({'x': x, 'y': y.values, 'bin': cats})

    for _ in range(30):
        grouped = df.groupby('bin', observed=True).agg(count=('y', 'size'), bad=('y', 'sum')).reset_index()
        grouped['good'] = grouped['count'] - grouped['bad']
        grouped = _woe_from_grouped(grouped)
        grouped = grouped.sort_values('bin').reset_index(drop=True)
        if len(grouped) <= 2 or _is_monotonic(grouped['woe'].values):
            break
        woes = grouped['woe'].values
        diffs = np.diff(woes)
        maj = 1 if (diffs >= 0).sum() >= (diffs <= 0).sum() else -1
        bad_idx = np.where(np.sign(diffs) != maj)[0]
        if len(bad_idx) == 0:
            bad_idx = np.where(np.abs(diffs) > 0)[0]
        if len(bad_idx) == 0:
            break
        i = int(bad_idx[0])
        cats_list = grouped['bin'].tolist()
        left, right = cats_list[i], cats_list[i + 1]
        new_interval = pd.Interval(float(left.left), float(right.right), closed=right.closed)
        df['bin'] = df['bin'].apply(lambda v, l=left, r=right, n=new_interval: n if (v == l or v == r) else v)
        df['bin'] = pd.Categorical(df['bin'])

    grouped = df.groupby('bin', observed=True).agg(count=('y', 'size'), bad=('y', 'sum')).reset_index()
    grouped['good'] = grouped['count'] - grouped['bad']
    grouped = _woe_from_grouped(grouped)
    grouped = grouped.sort_values(by='bin', key=lambda s: s.map(lambda b: b.left if isinstance(b, pd.Interval) else 0)).reset_index(drop=True)
    grouped['label'] = grouped['bin'].astype(str)
    return grouped


def bin_categorical(series, y):
    df = pd.DataFrame({'x': series.astype(str).fillna('Missing'), 'y': y.values})
    grouped = df.groupby('x', observed=True).agg(count=('y', 'size'), bad=('y', 'sum')).reset_index()
    grouped['good'] = grouped['count'] - grouped['bad']
    grouped = _woe_from_grouped(grouped)
    grouped = grouped.rename(columns={'x': 'label'})
    return grouped


def build_binning(train):
    tables = []
    bin_maps = {}
    for col in NUM_FEATURES:
        g = bin_numeric(train[col], train[TARGET], n_bins=5)
        g['feature'] = col
        g['type'] = 'numeric'
        g['bad_rate'] = g['bad'] / g['count']
        tables.append(g[['feature', 'type', 'label', 'count', 'bad', 'good', 'bad_rate', 'woe', 'iv']])
        bspec = []
        for _, row in g.iterrows():
            b = row['bin']
            if isinstance(b, pd.Interval):
                bspec.append({'left': float(b.left), 'right': float(b.right), 'closed': b.closed,
                              'label': row['label'], 'woe': float(row['woe'])})
        bin_maps[col] = {'type': 'numeric', 'bins': bspec}
    for col in CAT_FEATURES:
        g = bin_categorical(train[col], train[TARGET])
        g['feature'] = col
        g['type'] = 'categorical'
        g['bad_rate'] = g['bad'] / g['count']
        tables.append(g[['feature', 'type', 'label', 'count', 'bad', 'good', 'bad_rate', 'woe', 'iv']])
        bin_maps[col] = {'type': 'categorical', 'map': {str(r['label']): float(r['woe']) for _, r in g.iterrows()},
                         'default_woe': float(g['woe'].mean())}
    all_bins = pd.concat(tables, ignore_index=True)
    iv = all_bins.groupby('feature', as_index=False)['iv'].sum().rename(columns={'iv': 'total_iv'}).sort_values('total_iv', ascending=False)
    return all_bins, iv, bin_maps


def apply_woe(df, col, spec):
    if spec['type'] == 'numeric':
        s = df[col].astype(float)
        out = pd.Series(np.nan, index=df.index, dtype=float)
        for b in spec['bins']:
            left, right, closed = b['left'], b['right'], b['closed']
            if closed == 'right':
                mask = (s > left) & (s <= right)
            else:
                mask = (s >= left) & (s < right)
            out[mask] = b['woe']
        if spec['bins']:
            lowest = spec['bins'][0]['woe']
            highest = spec['bins'][-1]['woe']
            out = out.where(~out.isna(), np.where(s <= spec['bins'][0]['left'], lowest, highest))
        return out.fillna(0.0)
    s = df[col].astype(str).fillna('Missing')
    return s.map(spec['map']).fillna(spec.get('default_woe', 0.0))


def transform_woe(df, bin_maps):
    out = pd.DataFrame(index=df.index)
    for col in FEATURES:
        out[f'woe_{col}'] = apply_woe(df, col, bin_maps[col])
    return out


def score_points(model, bin_maps, feature_names):
    n = len(feature_names)
    alpha = float(model.intercept_[0])
    coefs = dict(zip(feature_names, model.coef_[0]))
    rows = []
    for col in FEATURES:
        fname = f'woe_{col}'
        beta = coefs.get(fname, 0.0)
        spec = bin_maps[col]
        if spec['type'] == 'numeric':
            for b in spec['bins']:
                pts = -(b['woe'] * beta + alpha / n) * FACTOR
                rows.append({'feature': col, 'bin': b['label'], 'woe': round(b['woe'], 6), 'coef': round(beta, 6), 'points': round(float(pts), 2)})
        else:
            for label, w in spec['map'].items():
                pts = -(w * beta + alpha / n) * FACTOR
                rows.append({'feature': col, 'bin': label, 'woe': round(float(w), 6), 'coef': round(beta, 6), 'points': round(float(pts), 2)})
    return pd.DataFrame(rows)


def calc_psi(expected, actual, bins=10):
    eps = 1e-6
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    try:
        breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
        breakpoints[0] = -np.inf
        breakpoints[-1] = np.inf
        breakpoints = np.unique(breakpoints)
        if len(breakpoints) < 3:
            return 0.0, pd.DataFrame()
    except Exception:
        return 0.0, pd.DataFrame()
    e_counts = np.histogram(expected, bins=breakpoints)[0].astype(float)
    a_counts = np.histogram(actual, bins=breakpoints)[0].astype(float)
    e_pct = np.where(e_counts / e_counts.sum() == 0, eps, e_counts / e_counts.sum())
    a_pct = np.where(a_counts / a_counts.sum() == 0, eps, a_counts / a_counts.sum())
    psi_vals = (a_pct - e_pct) * np.log(a_pct / e_pct)
    detail = pd.DataFrame({'bin_low': breakpoints[:-1], 'bin_high': breakpoints[1:], 'expected_pct': e_pct, 'actual_pct': a_pct, 'psi': psi_vals})
    return float(psi_vals.sum()), detail


def ks_stat(y_true, scores):
    # scores higher = lower risk/good; bad = 1 default
    df = pd.DataFrame({'y': y_true, 'score': scores}).sort_values('score')
    df['bad'] = df['y']
    df['good'] = 1 - df['y']
    df['cum_bad'] = df['bad'].cumsum() / df['bad'].sum()
    df['cum_good'] = df['good'].cumsum() / df['good'].sum()
    return float((df['cum_bad'] - df['cum_good']).abs().max())


def plot_woe(all_bins, top_features):
    for col in top_features[:4]:
        g = all_bins[all_bins['feature'] == col]
        fig, ax1 = plt.subplots(figsize=(7, 3.6))
        ax1.bar(range(len(g)), g['bad_rate'], color='#1f6f78', alpha=0.7)
        ax1.set_ylabel('Bad rate')
        ax1.set_xticks(range(len(g)))
        ax1.set_xticklabels(g['label'], rotation=30, ha='right', fontsize=7)
        ax2 = ax1.twinx()
        ax2.plot(range(len(g)), g['woe'], color='#c2410c', marker='o')
        ax2.set_ylabel('WOE')
        ax1.set_title(f'WOE / bad rate: {col}')
        fig.tight_layout()
        fig.savefig(FIG / f'woe_{col}.png', dpi=150)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA, parse_dates=[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    train = df[df[DATE_COL] < OOT_CUTOFF].copy()
    oot = df[df[DATE_COL] >= OOT_CUTOFF].copy()
    # time-based dev/valid inside train
    split_idx = int(len(train) * 0.8)
    dev = train.iloc[:split_idx].copy()
    valid = train.iloc[split_idx:].copy()

    all_bins, iv, bin_maps = build_binning(dev)
    all_bins.to_csv(OUT / 'woe_bins.csv', index=False)
    iv.to_csv(OUT / 'information_value.csv', index=False)

    X_dev = transform_woe(dev, bin_maps)
    X_valid = transform_woe(valid, bin_maps)
    X_oot = transform_woe(oot, bin_maps)
    y_dev, y_valid, y_oot = dev[TARGET].values, valid[TARGET].values, oot[TARGET].values

    model = LogisticRegression(max_iter=1000, solver='lbfgs', random_state=SEED)
    model.fit(X_dev, y_dev)

    def score_df(X, y, label):
        pd_bad = model.predict_proba(X)[:, 1]
        # credit score: higher = better (lower PD)
        odds_good = (1 - pd_bad) / np.clip(pd_bad, 1e-6, 1 - 1e-6)
        score = OFFSET + FACTOR * np.log(odds_good)
        score = np.clip(score, 300, 850)
        out = pd.DataFrame({'actual': y, 'pd': pd_bad, 'score': score, 'sample': label})
        return out

    dev_s = score_df(X_dev, y_dev, 'development')
    valid_s = score_df(X_valid, y_valid, 'validation')
    oot_s = score_df(X_oot, y_oot, 'out_of_time')
    scored = pd.concat([dev_s, valid_s, oot_s], ignore_index=True)
    scored.to_csv(OUT / 'scored_samples.csv', index=False)

    def metrics(sdf, name):
        y = sdf['actual'].values
        pd_bad = sdf['pd'].values
        score = sdf['score'].values
        return {
            'sample': name,
            'n': int(len(sdf)),
            'default_rate': round(float(y.mean()), 4),
            'auc': round(float(roc_auc_score(y, pd_bad)), 4),
            'gini': round(float(2 * roc_auc_score(y, pd_bad) - 1), 4),
            'ks': round(ks_stat(y, score), 4),
            'avg_score': round(float(score.mean()), 2),
        }

    perf = pd.DataFrame([metrics(dev_s, 'development'), metrics(valid_s, 'validation'), metrics(oot_s, 'out_of_time')])
    perf.to_csv(OUT / 'performance.csv', index=False)

    # cutoff strategy: choose score cutoff on validation maximizing balanced cost (approve good, reject bad)
    # simple: target approval rate / bad-rate tradeoff; show table
    cut_rows = []
    for cutoff in [580, 600, 620, 640, 660, 680]:
        for name, sdf in [('validation', valid_s), ('out_of_time', oot_s)]:
            approve = sdf[sdf['score'] >= cutoff]
            reject = sdf[sdf['score'] < cutoff]
            cut_rows.append({
                'cutoff_score': cutoff,
                'sample': name,
                'approval_rate': round(len(approve) / len(sdf), 4),
                'bad_rate_approved': round(float(approve['actual'].mean()), 4) if len(approve) else None,
                'bad_rate_rejected': round(float(reject['actual'].mean()), 4) if len(reject) else None,
                'n_approved': int(len(approve)),
            })
    cut_df = pd.DataFrame(cut_rows)
    cut_df.to_csv(OUT / 'cutoff_strategy.csv', index=False)

    # recommended cutoff: validation approval bad rate around ~10% or balanced
    # pick cutoff where bad_rate_approved <= 0.12 on validation with highest approval
    val_cuts = cut_df[(cut_df['sample'] == 'validation') & (cut_df['bad_rate_approved'] <= 0.12)]
    rec_cutoff = int(val_cuts.sort_values('approval_rate', ascending=False).iloc[0]['cutoff_score']) if len(val_cuts) else 640

    # scorecard points
    points = score_points(model, bin_maps, list(X_dev.columns))
    points.to_csv(OUT / 'scorecard_points.csv', index=False)

    # PSI: compare OOT vs development on score and key features
    psi_rows = []
    score_psi, score_psi_detail = calc_psi(dev_s['score'].values, oot_s['score'].values, bins=10)
    score_psi_detail.to_csv(OUT / 'psi_score_detail.csv', index=False)
    psi_rows.append({'feature': 'model_score', 'psi': round(score_psi, 4), 'status': 'green' if score_psi < 0.1 else ('amber' if score_psi < 0.25 else 'red')})

    # feature PSI on raw features
    for col in NUM_FEATURES:
        val, _ = calc_psi(dev[col].astype(float).values, oot[col].astype(float).values, bins=10)
        psi_rows.append({'feature': col, 'psi': round(val, 4), 'status': 'green' if val < 0.1 else ('amber' if val < 0.25 else 'red')})
    for col in CAT_FEATURES:
        # categorical PSI
        e = dev[col].astype(str).value_counts(normalize=True)
        a = oot[col].astype(str).value_counts(normalize=True)
        idx = e.index.union(a.index)
        e = e.reindex(idx, fill_value=0.001)
        a = a.reindex(idx, fill_value=0.001)
        val = float(((a - e) * np.log(a / e)).sum())
        psi_rows.append({'feature': col, 'psi': round(val, 4), 'status': 'green' if val < 0.1 else ('amber' if val < 0.25 else 'red')})
    psi_df = pd.DataFrame(psi_rows).sort_values('psi', ascending=False)
    psi_df.to_csv(OUT / 'psi_report.csv', index=False)

    # plots
    # score distribution
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, sdf, color in [('development', dev_s, '#1f6f78'), ('out_of_time', oot_s, '#c2410c')]:
        ax.hist(sdf['score'], bins=30, alpha=0.5, label=name, color=color, density=True)
    ax.axvline(rec_cutoff, color='#7b8794', linestyle='--', linewidth=1.2, label=f'recommended cutoff={rec_cutoff}')
    ax.set_title('Score distribution (higher = lower risk)')
    ax.set_xlabel('Score'); ax.set_ylabel('Density'); ax.legend(frameon=False, fontsize=8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / 'score_distribution.png', dpi=160); plt.close(fig)

    # ROC
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, sdf, color in [('development', dev_s, '#1f6f78'), ('validation', valid_s, '#b7791f'), ('out_of_time', oot_s, '#c2410c')]:
        fpr, tpr, _ = roc_curve(sdf['actual'], sdf['pd'])
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(sdf['actual'], sdf['pd']):.3f})", color=color)
    ax.plot([0,1],[0,1],'k--', linewidth=0.8)
    ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); ax.set_title('ROC curve')
    ax.legend(frameon=False, fontsize=8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / 'roc_curve.png', dpi=160); plt.close(fig)

    # PSI bar
    fig, ax = plt.subplots(figsize=(8, 4.2))
    p = psi_df.sort_values('psi', ascending=True)
    colors = ['#2f855a' if s=='green' else ('#d69e2e' if s=='amber' else '#c53030') for s in p['status']]
    ax.barh(p['feature'], p['psi'], color=colors)
    ax.axvline(0.1, color='#d69e2e', linestyle='--', linewidth=1)
    ax.axvline(0.25, color='#c53030', linestyle='--', linewidth=1)
    ax.set_xlabel('PSI'); ax.set_title('Population Stability Index (OOT vs development)')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / 'psi.png', dpi=160); plt.close(fig)

    # WOE plots for top IV features
    top_iv = iv.head(4)['feature'].tolist()
    plot_woe(all_bins, top_iv)

    summary = {
        'oot_cutoff_date': OOT_CUTOFF,
        'samples': perf.to_dict(orient='records'),
        'recommended_cutoff': rec_cutoff,
        'cutoff_note': 'Selected on validation as highest approval rate with bad_rate_approved <= 12%; confirm with business risk appetite.',
        'top_iv_features': iv.head(8).to_dict(orient='records'),
        'psi': psi_df.to_dict(orient='records'),
        'score_scaling': {'base_score': BASE_SCORE, 'base_odds_good_bad': BASE_ODDS, 'pdo': PDO, 'factor': round(float(FACTOR), 4), 'offset': round(float(OFFSET), 4)},
        'notes': [
            'Synthetic loan data (seed=20261204) for demonstration; not real credit decisions.',
            'WOE bins merged iteratively for monotonicity; IV used for feature screening.',
            'Out-of-time (OOT) validation uses applications from 2025-01-01 onward.',
            'PSI is a monitoring signal; green<0.1, amber 0.1-0.25, red>=0.25 (rule-of-thumb).',
        ]
    }
    (OUT / 'metrics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    lines = [
        '# Credit scorecard summary',
        '',
        f"- Dev/Valid/OOT sizes: {len(dev)}/{len(valid)}/{len(oot)}",
        f"- AUC (dev/valid/oot): {perf.loc[0,'auc']}/{perf.loc[1,'auc']}/{perf.loc[2,'auc']}",
        f"- KS (dev/valid/oot): {perf.loc[0,'ks']}/{perf.loc[1,'ks']}/{perf.loc[2,'ks']}",
        f"- Recommended cutoff: {rec_cutoff} (higher = lower risk)",
        f"- Score PSI (OOT vs dev): {round(score_psi,4)} ({psi_rows[0]})",
        '',
        '## Top IV features',
    ]
    for _, r in iv.head(6).iterrows():
        lines.append(f"- {r['feature']}: IV={r['total_iv']:.4f}")
    (OUT / 'evaluation_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(json.dumps({'dev_auc': perf.loc[0,'auc'], 'valid_auc': perf.loc[1,'auc'], 'oot_auc': perf.loc[2,'auc'], 'rec_cutoff': rec_cutoff, 'score_psi': round(score_psi,4)}, indent=2))
    print(perf.to_string(index=False))


if __name__ == '__main__':
    main()
