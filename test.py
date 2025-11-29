# Python

import pytest
import pandas as pd
import numpy as np
import os
import types
from unittest import mock
import online_traning

def test_make_numeric_columns_basic():
    df = pd.DataFrame({
        'day_trade': ['Monday', 'Tuesday'],
        'SV_Volatility_Regime_StochasticVolatility': ['Low', 'High'],
        'RSI_Category_RSI': ['Neutral', 'Overbought'],
        'Volume_Decrease_NVI': [True, False],
        'Side': ['S', 'B'],
        'Timestamp_trade': ['2024-01-01', '2024-01-02']
    })
    result = online_traning.make_numeric_columns(df.copy())
    assert result['day_trade'].iloc[0] == 1
    assert result['SV_Volatility_Regime_StochasticVolatility'].iloc[1] == 1
    assert result['RSI_Category_RSI'].iloc[1] == 1
    assert result['Volume_Decrease_NVI'].iloc[0] == 1
    assert result['Side'].iloc[1] == 1
    assert pd.api.types.is_integer_dtype(result['Timestamp_trade'])

def test_get_params_creates_and_reads(tmp_path):
    df = pd.DataFrame({'a': [1,2,3], 'b': [4,5,6]})
    params_path = tmp_path / "params.csv"
    g_eta, g_sigma = online_traning.get_params(str(params_path), df)
    assert 'a' in g_eta and 'b' in g_eta
    assert 'a' in g_sigma and 'b' in g_sigma
    # Should read from file now
    g_eta2, g_sigma2 = online_traning.get_params(str(params_path), df)
    assert g_eta == g_eta2 and g_sigma == g_sigma2

def test_prepare_data_shapes():
    X = pd.DataFrame({'f1': np.arange(10), 'f2': np.arange(10,20)})
    y = pd.Series(np.arange(10))
    Xs, ys, features = online_traning.prepare_data(X, y, time_steps=3, selected_features=['f1','f2'])
    assert Xs.shape[0] == ys.shape[0]
    assert Xs.shape[1] == 3
    assert Xs.shape[2] == 2
    assert features == ['f1','f2']

def test_create_model_output():
    X = np.random.rand(10, 3, 2).astype(np.float32)
    y = np.random.rand(10, 1).astype(np.float32)
    model, chromosome, model_dir, model_id = online_traning.create_model(online_traning.random_chromosome, X, y)
    assert hasattr(model, 'fit')
    assert os.path.exists(model_dir)
    assert isinstance(model_id, str)

def test_find_and_filter_features(monkeypatch):
    # Mock pandas and os
    monkeypatch.setattr(os.path, "exists", lambda x: True)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: pd.DataFrame({'A':[1,2],'B':[3,4]}))
    companies = ['C1', 'C2']
    input_folder = '.'
    features = online_traning.find_and_filter_features(companies, input_folder, selected_features=['A','B'])
    assert set(features).issubset({'A','B'})

def test_metrics_callback_basic(tmp_path):
    cb = online_traning.MetricsCallback(company_name='TestCo', model_dir=str(tmp_path), chromosome=online_traning.random_chromosome)
    cb.on_epoch_begin(0)
    cb.on_epoch_end(0, logs={'accuracy':0.5, 'val_loss':0.4})
    df = cb.get_logs_df()
    assert 'accuracy' in df.columns
    cb.on_train_end()
    assert os.path.exists(os.path.join(str(tmp_path), 'chromosome_params.json'))

def test_train_and_save_model(monkeypatch):
    # Mock load_data and prepare_data to return small arrays
    monkeypatch.setattr(online_traning, "load_data", lambda *a, **k: (
        pd.DataFrame({'f1':[1,2,3,4],'f2':[2,3,4,5]}), 
        np.array([0,1,0,1]), 
        pd.DataFrame({'f1':[1,2,3],'f2':[2,3,4]}), 
        np.array([0,1,0]), 
        pd.DataFrame({'f1':[1,2],'f2':[2,3]}), 
        np.array([0,1]), 
        [], {}, {}
    ))
    monkeypatch.setattr(online_traning, "prepare_data", lambda X, y, **k: (np.random.rand(2,2,2), np.array([0,1]), ['f1','f2']))
    monkeypatch.setattr(online_traning, "create_model", lambda *a, **k: (mock.Mock(fit=lambda *a, **k: mock.Mock(), compile=lambda *a, **k: None), online_traning.random_chromosome, ".", "mid"))
    out = online_traning.train_and_save_model(company_name='TestCo', order=1)
    assert isinstance(out, tuple)
    assert len(out) == 3

def test_long_transfer_learning(monkeypatch):
    monkeypatch.setattr(online_traning, "find_and_filter_features", lambda *a, **k: ['f1','f2'])
    monkeypatch.setattr(online_traning, "train_and_save_model", lambda *a, **k: ("model.h5", ".", ['f1','f2']))
    monkeypatch.setattr(online_traning, "load_data", lambda *a, **k: (
        pd.DataFrame({'f1':[1,2,3,4],'f2':[2,3,4,5]}), 
        np.array([0,1,0,1]), 
        pd.DataFrame({'f1':[1,2,3],'f2':[2,3,4]}), 
        np.array([0,1,0]), 
        pd.DataFrame({'f1':[1,2],'f2':[2,3]}), 
        np.array([0,1]), 
        [], {}, {}
    ))
    monkeypatch.setattr(online_traning, "prepare_data", lambda X, y, **k: (np.random.rand(2,2,2), np.array([0,1]), ['f1','f2']))
    monkeypatch.setattr(online_traning, "create_model", lambda *a, **k: (mock.Mock(fit=lambda *a, **k: mock.Mock(), compile=lambda *a, **k: None, get_weights=lambda: [np.array([1])], set_weights=lambda w: None), online_traning.random_chromosome, ".", "mid"))
    monkeypatch.setattr(online_traning, "tf", mock.Mock())
    online_traning.random_chromosome['order'] = 0
    online_traning.random_chromosome['days'] = ['20240101']
    online_traning.companies = ['AKBNK']
    result = online_traning.long_transfer_learning()
    assert isinstance(result, str)