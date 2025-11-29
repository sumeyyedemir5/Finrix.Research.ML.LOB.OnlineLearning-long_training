# -*- coding: utf-8 -*-
"""Feature selection analysis using:
1. Per-feature AUC (mean/std/min/max/last aggregations)
2. LightGBM feature importance
3. Correlation analysis
4. Variance threshold

Saves:
- output/feature_selection_HALKB_full.csv (all metrics per feature)
- output/selected_features_new.txt (proposed features)
"""
import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score

from online_traning import load_data, prepare_data, random_chromosome

OUT = 'output'
os.makedirs(OUT, exist_ok=True)

def aggregate_windows(X_seq):
    """Convert sequence windows to tabular by computing aggregations."""
    mean = X_seq.mean(axis=1)
    std = X_seq.std(axis=1)
    mn = X_seq.min(axis=1)
    mx = X_seq.max(axis=1)
    last = X_seq[:, -1, :]
    return np.concatenate([mean, std, mn, mx, last], axis=1)

def compute_feature_stats(X_train, X_val, y_train, y_val, feature_names):
    """Compute various feature selection metrics."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    n_features = len(feature_names)
    stats_dict = {
        'feature': feature_names,
        'mean_train': X_train.mean(axis=0),
        'std_train': X_train.std(axis=0),
        'nunique_train': [len(np.unique(X_train[:, i])) for i in range(n_features)],
        'nan_train': np.isnan(X_train).sum(axis=0),
        'inf_train': np.isinf(X_train).sum(axis=0),
    }
    
    # Variance after scaling
    var_thresh = VarianceThreshold()
    var_thresh.fit(X_train_scaled)
    stats_dict['variance_scaled'] = var_thresh.variances_
    
    # Per-feature AUC (if binary target)
    if len(np.unique(y_train)) == 2:
        train_aucs = []
        val_aucs = []
        for i in range(n_features):
            try:
                train_auc = roc_auc_score(y_train, X_train_scaled[:, i])
                val_auc = roc_auc_score(y_val, X_val_scaled[:, i])
            except:
                train_auc = 0.5
                val_auc = 0.5
            train_aucs.append(train_auc)
            val_aucs.append(val_auc)
        stats_dict['train_auc'] = train_aucs
        stats_dict['val_auc'] = val_aucs
    
    # Convert to DataFrame
    df = pd.DataFrame(stats_dict)
    return df

def train_lightgbm_get_importance(X_train, X_val, y_train, y_val, feature_names):
    """Train LightGBM and get feature importance."""
    # Replace inf with large values
    X_train = np.nan_to_num(X_train, nan=0, posinf=1e10, neginf=-1e10)
    X_val = np.nan_to_num(X_val, nan=0, posinf=1e10, neginf=-1e10)
    
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'seed': 42,
        'early_stopping_rounds': 20  # Moved to params
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[val_data],
        verbose_eval=False
    )
    
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance('gain')
    })
    return importance

def select_features(stats_df, importance_df, min_val_auc=0.52, min_importance_pct=1):
    """Select features based on multiple criteria."""
    # Merge stats with importance
    df = stats_df.merge(importance_df, on='feature', how='left')
    
    # Normalize importance to percentage
    df['importance_pct'] = 100 * df['importance'] / df['importance'].sum()
    
    # Filter features
    selected = df[
        (df['val_auc'] >= min_val_auc) &  # Minimum validation AUC
        (df['importance_pct'] >= min_importance_pct) &  # Min importance %
        (df['variance_scaled'] > 0.01) &  # Some variance after scaling
        (df['nan_train'] == 0) &  # No NaN
        (df['inf_train'] == 0)  # No Inf
    ]['feature'].tolist()
    
    return selected, df

def main():
    # Load data
    X_test, y_test, X_train, y_train, X_val, y_val, unique_days, g_eta, g_sigma = load_data('HALKB', day='', test=False)
    
    # Get all available features
    features = list(X_train.columns)
    print(f"Total features available: {len(features)}")
    
    # Prepare sequences with all features
    X_train_seq, y_train_seq, _ = prepare_data(
        X_train, y_train,
        time_steps=random_chromosome['time_steps'],
        selected_features=features,
        scaling=random_chromosome.get('scaling_function')
    )
    X_val_seq, y_val_seq, _ = prepare_data(
        X_val, y_val,
        time_steps=random_chromosome['time_steps'],
        selected_features=features,
        scaling=random_chromosome.get('scaling_function')
    )
    
    # Aggregate to tabular
    X_train_tab = aggregate_windows(X_train_seq)
    X_val_tab = aggregate_windows(X_val_seq)
    
    # Generate feature names with aggregation suffixes
    agg_names = []
    for f in features:
        agg_names.extend([
            f'{f}_mean', f'{f}_std', f'{f}_min',
            f'{f}_max', f'{f}_last'
        ])
    
    print(f"Computing feature stats ({X_train_tab.shape[1]} columns)...")
    stats_df = compute_feature_stats(
        X_train_tab, X_val_tab,
        y_train_seq, y_val_seq,
        agg_names
    )
    
    print("Training LightGBM for importance...")
    importance_df = train_lightgbm_get_importance(
        X_train_tab, X_val_tab,
        y_train_seq, y_val_seq,
        agg_names
    )
    
    # Select features with different thresholds
    selected_baseline, full_stats = select_features(
        stats_df, importance_df,
        min_val_auc=0.52, min_importance_pct=1
    )
    
    # Save full stats
    stats_file = os.path.join(OUT, 'feature_selection_HALKB_full.csv')
    full_stats.to_csv(stats_file, index=False)
    
    # Save selected features (base names without aggregation suffix)
    selected_base = list(set('_'.join(f.split('_')[:-1]) for f in selected_baseline))
    selected_file = os.path.join(OUT, 'selected_features_new.txt')
    with open(selected_file, 'w') as f:
        for feat in sorted(selected_base):
            f.write(feat + '\n')
    
    print(f"\nResults saved:")
    print(f"- Full feature stats: {stats_file}")
    print(f"- Selected features: {selected_file}")
    print(f"\nSelected {len(selected_base)} base features")
    print("Top 10 by importance %:")
    top_10 = full_stats.nlargest(10, 'importance_pct')
    for _, row in top_10.iterrows():
        print(f"{row['feature']}: {row['importance_pct']:.1f}% (val_auc={row['val_auc']:.3f})")

if __name__ == '__main__':
    main()