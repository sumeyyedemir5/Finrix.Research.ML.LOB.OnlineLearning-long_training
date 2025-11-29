# -*- coding: utf-8 -*-
"""Data and model diagnostics for HALKB dataset.

Produces:
- output/diagnostics_column_stats_HALKB.csv
- output/diagnostics_summary_HALKB.json
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime

from online_traning import load_data, prepare_data, random_chromosome

OUT = 'output'
os.makedirs(OUT, exist_ok=True)


def column_level_checks(X_train, X_val):
    cols = X_train.columns.tolist()
    rows = []
    for c in cols:
        a = X_train[c]
        b = X_val[c] if c in X_val.columns else None
        n_train = len(a)
        n_val = len(b) if b is not None else 0
        inf_train = np.isinf(a).sum() if pd.api.types.is_numeric_dtype(a) else 0
        nan_train = a.isna().sum()
        unique_train = a.nunique(dropna=False)
        pct_constant = 1.0 if unique_train <= 1 else 0.0
        mean_train = a.mean() if pd.api.types.is_numeric_dtype(a) else None
        std_train = a.std() if pd.api.types.is_numeric_dtype(a) else None

        ks_p = None
        if b is not None and pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            try:
                ks_stat, ks_p = stats.ks_2samp(a.fillna(0).astype(float), b.fillna(0).astype(float))
            except Exception:
                ks_p = None

        rows.append({
            'column': c,
            'n_train': int(n_train),
            'n_val': int(n_val),
            'nan_train': int(nan_train),
            'inf_train': int(inf_train),
            'unique_train': int(unique_train),
            'pct_constant_train': float(pct_constant),
            'mean_train': float(mean_train) if mean_train is not None and not np.isnan(mean_train) else None,
            'std_train': float(std_train) if std_train is not None and not np.isnan(std_train) else None,
            'ks_p_train_vs_val': float(ks_p) if ks_p is not None else None
        })

    df = pd.DataFrame(rows)
    return df


def sequence_level_checks(X_seq, y_seq):
    out = {}
    out['n_sequences'] = int(X_seq.shape[0]) if hasattr(X_seq, 'shape') else 0
    out['time_steps'] = int(X_seq.shape[1]) if hasattr(X_seq, 'shape') else 0
    out['n_features'] = int(X_seq.shape[2]) if hasattr(X_seq, 'shape') else 0
    out['nan_in_sequences'] = int(np.isnan(X_seq).sum())
    out['inf_in_sequences'] = int(np.isinf(X_seq).sum())
    out['label_unique_vals'] = np.unique(y_seq).tolist()
    # label balance
    unique, counts = np.unique(y_seq, return_counts=True)
    out['label_counts'] = dict(zip([int(u) for u in unique.tolist()], [int(c) for c in counts.tolist()]))
    return out


def find_latest_model_dir(base='output'):
    dirs = [os.path.join(base, d) for d in os.listdir(base) if d.startswith('model_') and os.path.isdir(os.path.join(base, d))]
    if not dirs:
        return None
    dirs = sorted(dirs, key=lambda p: os.path.getmtime(p), reverse=True)
    return dirs[0]


def summarize_training_history(model_dir):
    if model_dir is None:
        return None
    # Look for training_history CSV
    candidates = [f for f in os.listdir(model_dir) if f.startswith('training_history_') and f.endswith('.csv')]
    if not candidates:
        return None
    path = os.path.join(model_dir, candidates[0])
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    # Find val_loss and loss and auc columns if present
    summary = {}
    for col in ['loss', 'val_loss', 'auc', 'val_auc', 'accuracy', 'val_accuracy']:
        if col in df.columns:
            summary[col + '_start'] = float(df[col].iloc[0])
            summary[col + '_best'] = float(df[col].min()) if 'loss' in col else float(df[col].max())
            summary[col + '_end'] = float(df[col].iloc[-1])
    summary['n_epochs'] = int(df['epoch'].max()) if 'epoch' in df.columns else len(df)
    return summary


def main():
    company = 'HALKB'
    X_test, y_test, X_train, y_train, X_val, y_val, unique_days, g_eta, g_sigma = load_data(company, day='', test=False)

    # Column-level checks on raw frames
    col_df = column_level_checks(X_train, X_val)
    col_csv = os.path.join(OUT, 'diagnostics_column_stats_HALKB.csv')
    col_df.to_csv(col_csv, index=False)

    # Prepare sequences using all features
    selected = list(X_train.columns)
    Xtr_seq, ytr_seq, _ = prepare_data(X_train, y_train, time_steps=random_chromosome['time_steps'], selected_features=selected, scaling=random_chromosome.get('scaling_function'))
    Xv_seq, yv_seq, _ = prepare_data(X_val, y_val, time_steps=random_chromosome['time_steps'], selected_features=selected, scaling=random_chromosome.get('scaling_function'))

    seq_train_summary = sequence_level_checks(Xtr_seq, ytr_seq)
    seq_val_summary = sequence_level_checks(Xv_seq, yv_seq)

    # Label alignment quick check: sample 5 random windows and confirm y matches y_raw at i+time_steps
    alignment_ok = True
    alignment_samples = []
    try:
        # convert y_train raw to array
        y_train_raw = y_train if isinstance(y_train, (list, np.ndarray)) else np.array(y_train).ravel()
        ts = random_chromosome['time_steps']
        for i in [10, 100, 1000, 5000, max(10, min(10000, len(y_train_raw)-ts-1))]:
            lbl_window = ytr_seq[i]
            lbl_raw = y_train_raw[i + ts]
            alignment_samples.append({'index': int(i), 'window_label': int(lbl_window), 'raw_label': int(lbl_raw)})
            if int(lbl_window) != int(lbl_raw):
                alignment_ok = False
    except Exception as e:
        alignment_ok = False

    # Model training history
    latest_model_dir = find_latest_model_dir(OUT)
    training_summary = summarize_training_history(latest_model_dir)

    summary = {
        'company': company,
        'datetime': datetime.utcnow().isoformat(),
        'n_train_rows': int(len(X_train)),
        'n_val_rows': int(len(X_val)),
        'column_stats_csv': col_csv,
        'sequence_train_summary': seq_train_summary,
        'sequence_val_summary': seq_val_summary,
        'alignment_samples': alignment_samples,
        'alignment_ok': alignment_ok,
        'latest_model_dir': latest_model_dir,
        'training_summary': training_summary
    }

    out_json = os.path.join(OUT, 'diagnostics_summary_HALKB.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print('Diagnostics saved:')
    print(' -', col_csv)
    print(' -', out_json)
    print('\nQuick summary:')
    print(' n_train_rows:', summary['n_train_rows'])
    print(' n_val_rows:', summary['n_val_rows'])
    print(' sequence_train_summary:', seq_train_summary)
    print(' sequence_val_summary:', seq_val_summary)
    print(' alignment_ok:', alignment_ok)
    if training_summary:
        print(' training_summary keys:', list(training_summary.keys()))
    else:
        print(' no training history found in latest model dir')


if __name__ == '__main__':
    main()
