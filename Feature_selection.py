# -*- coding: utf-8 -*-
"""
LightGBM ile her şirket için ayrı ayrı özellik önemi hesaplar ve
toplam öneme göre en iyi 100 temel özelliği seçer.
Büyük veri setlerinde bellek hatasını önler.
"""
import os
import re
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# --- Sabit Tanımlar ve Yollar ---
OUT_DIR = 'output'
INPUT_FOLDER = 'Merged/all_days'
os.makedirs(OUT_DIR, exist_ok=True)

def make_numeric_columns(df):
    """Tüm sütunları zorla float32'ye çevirir."""
    if df is None:
        return None
    
    for column in df.columns:
        if column.startswith('Timestamp') or column.startswith('Time'):
            # Zaman damgalarını int64'e çevir
            df[column] = pd.to_datetime(df[column], errors='coerce').astype('int64', errors='ignore')
    
    # Tüm sütunları kayan noktalı sayıya çevir (Hata mesajındaki object tipini engeller)
    df = df.apply(pd.to_numeric, errors='coerce')
    # Final olarak float32'ye zorla
    df = df.astype(np.float32, errors='ignore') 
    return df

def aggregate_windows(X_seq):
    """Zaman penceresi dizilerini istatistiklerle tablosal forma dönüştürür."""
    mean = X_seq.mean(axis=1)
    std = X_seq.std(axis=1)
    mn = X_seq.min(axis=1)
    mx = X_seq.max(axis=1)
    last = X_seq[:, -1, :]
    return np.concatenate([mean, std, mn, mx, last], axis=1)


def create_sequences(X, y, time_steps=10):
    """
    Zaman serisi verisini LSTM/GRU gibi modeller için uygun hale getirir.
    Girdi verisini (X, y) alarak belirli zaman adımlarına (time_steps) göre
    diziler oluşturur.

    Parametreler:
        X (array-like): Özellik (feature) verileri
        y (array-like): Hedef (target) verileri
        time_steps (int): Kaç adımlık geçmiş verinin kullanılacağı

    Dönüş:
        Xs (ndarray): (num_samples, time_steps, num_features) şeklinde girdi dizisi
        ys (ndarray): (num_samples,) şeklinde hedef dizisi
    """

    # X ve y'yi float32 tipine dönüştür
    X = np.array(X, dtype=np.float32)

    # y'nin boyutunu kontrol et — DataFrame ise ravel() ile tek boyutlu hale getir
    if hasattr(y, "values"):
        y_flat = y.values.ravel().astype(np.float32)
        if not np.all(np.isfinite(y_flat)):
            print("UYARI: Y hedef verisinde INF/NAN değerleri tespit edildi. Temizleniyor.")
            # INF veya NaN olan satırları bul
            finite_indices = np.isfinite(y_flat)
            y_flat = y_flat[finite_indices]
            
            # X dizisini de aynı indislerle kırpmak gerekir, ancak bu,
            # create_sequences'ın dışındaki X ve Y dizilerinin senkronizasyonunu bozar.
            # Bu nedenle, düşürme işlemini sadece load_and_preprocess_all_data'da yapmak en güvenlisidir.
            
            # Yalnızca bu uyarıyı verip devam ediyoruz, asıl temizlik yükleme fonksiyonunda yapılmalıdır.
            # Devam edebilmek için INF/NaN'ı 0 ile değiştirelim (Eğitim Etiketi için riskli ama zorunlu)
            y_flat = np.nan_to_num(y_flat, nan=0.0, posinf=0.0, neginf=0.0) 
        Xs, ys = [], []
    else:
        y_flat = np.array(y, dtype=np.float32).ravel()

    Xs, ys = [], []

    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y_flat[i + time_steps])

    return np.array(Xs), np.array(ys)




def train_lightgbm_get_importance(X_train, X_val, y_train, y_val, feature_names, company):
    """LightGBM eğitir ve özellik önemini 'gain' bazında döndürür."""
    print(f"-> LightGBM eğitimi başlıyor ({company})...")
    
    # NaN ve Inf değerlerini temizle (Önceki adımlardan gelmesine rağmen koruma amaçlı)
    X_train = np.nan_to_num(X_train, nan=0, posinf=1e10, neginf=-1e10)
    X_val = np.nan_to_num(X_val, nan=0, posinf=1e10, neginf=-1e10)
    
    # Sadece tek bir sınıfa sahip olma ihtimaline karşı kontrol
    if len(np.unique(y_train)) < 2:
        print(f"UYARI: {company} eğitim verisinde tek sınıf var. Önemsiz skorlar döndürülüyor.")
        return pd.DataFrame({'feature': feature_names, 'importance': 1e-8}) # Önemsiz skor ver
    
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    params = {
        'objective': 'binary', 'metric': 'auc', 'verbosity': -1,
        'boosting_type': 'gbdt', 'seed': 42, 'early_stopping_rounds': 15, # Daha hızlı durma
        'learning_rate': 0.05, 'num_leaves': 31,
    }
    
    try:
        model = lgb.train(params, train_data, num_boost_round=500, valid_sets=[val_data], verbose_eval=False)
        importance = pd.DataFrame({'feature': feature_names, 'importance': model.feature_importance('gain')})
        val_auc_score = roc_auc_score(y_val, model.predict(X_val))
        print(f"-> LightGBM Validation AUC ({company}): {val_auc_score:.4f}")
        return importance
    except Exception as e:
        print(f"HATA: LightGBM eğitimi {company} için başarısız oldu ({e}). Önemsiz skorlar döndürülüyor.")
        return pd.DataFrame({'feature': feature_names, 'importance': 1e-8})

def select_top_features(global_importance_df, top_n_base=100):
    """Tüm şirketlerden toplanan öneme göre en iyi N temel özelliği seçer."""
    
    # 1. Temel özellik adını ve önemini topla
    # 'base_feature' sütunu zaten 'main_feature_selection' içinde eklenmiş olmalı (base_feature = feature_names)
    
    # 2. Toplam öneme göre sırala ve en iyi N'yi seç
    base_importance = global_importance_df.groupby('base_feature')['total_importance'].sum().reset_index()
    base_importance = base_importance.rename(columns={'total_importance': 'total_base_importance_sum'})
    
    # Ortalama önem yüzdesini de ekleyebiliriz (toplam şirket sayısına bölerek)
    num_companies = global_importance_df['company'].nunique()
    base_importance['avg_base_importance_pct'] = 100 * base_importance['total_base_importance_sum'] / (base_importance['total_base_importance_sum'].sum())
    
    top_n_base_features = base_importance.nlargest(top_n_base, 'avg_base_importance_pct')
    selected_base_features = top_n_base_features['base_feature'].tolist()
    
    return selected_base_features, base_importance


def main_feature_selection():
    # 1. Şirket Listesini Dinamik Olarak Belirle
    discovered_companies = []
    for file in os.listdir(INPUT_FOLDER):
        m = re.match(r'X_(?P<company>[A-Za-z0-9_-]+)\.csv$', file)
        if m:
            discovered_companies.append(m.group('company'))
            
    companies = sorted(list(set(discovered_companies)))
    if not companies:
        print("Hata: Merged/all_days klasöründe X_COMPANY.csv dosyası bulunamadı.")
        return

    print(f"Toplam {len(companies)} şirket için özellik önemi hesaplanıyor: {companies}")
    
    # Hedef ve Ayarlar
    TIME_STEPS = 10 
    TOP_N = 100
    y_columns_to_drop = ['Timestamp_trade', 'Price_trade', 'Volume_trade', 'delay']
    global_importance_results = []
    
    # Tüm şirketlerde ORTAK olan sütunları bul (Bu adım zaten bellek dostudur)
    common_columns = None
    for company in companies:
        x_file = os.path.join(INPUT_FOLDER, f'X_{company}.csv')
        if not os.path.exists(x_file): continue
        df_cols = pd.read_csv(x_file, nrows=0).columns.tolist()
        if common_columns is None:
            common_columns = set(df_cols)
        else:
            common_columns = common_columns.intersection(set(df_cols))
            
    all_base_features = sorted(list(common_columns))
    print(f"✅ 19 şirketin tamamında ORTAK olan {len(all_base_features)} özellik bulundu.")
    
    # Adım 1 & 2: Her şirket için ayrı ayrı yükle, işleme al ve skorla
    for company in companies:
        print("\n" + "-"*40)
        print(f"Şirket: {company} verisi yükleniyor...")
        
        x_file = os.path.join(INPUT_FOLDER, f'X_{company}.csv')
        y_file = os.path.join(INPUT_FOLDER, f'Y_{company}.csv')
        
        if not os.path.exists(x_file) or not os.path.exists(y_file): continue

        try:
            # Bellek dostu yükleme
            X_data = pd.read_csv(x_file, usecols=all_base_features).replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
            Y_data = pd.read_csv(y_file)
            
            X_data = make_numeric_columns(X_data)
            Y_data = make_numeric_columns(Y_data)

            Y_target = Y_data.drop(columns=[col for col in y_columns_to_drop if col in Y_data.columns], errors='ignore')

        except Exception as e:
            print(f"HATA: {company} verisi yüklenemedi/temizlenemedi: {e}")
            continue
        
        # Sıralı veriye çevir ve tablosal hale getir (Bellekte tutulan tek X_seq bu)
        X_seq, Y_target_flat = create_sequences(X_data, Y_target, time_steps=TIME_STEPS)
        
        if X_seq.shape[0] < 100:
            print(f"UYARI: {company} için yeterli örnek yok ({X_seq.shape[0]}). Atlanıyor.")
            del X_seq, Y_target_flat
            continue
            
        X_tab = aggregate_windows(X_seq)
        
        # Eğitim ve Doğrulama Setlerine Ayır
        X_train_tab, X_val_tab, y_train, y_val = train_test_split(
            X_tab, Y_target_flat, test_size=0.2, random_state=42, 
            stratify=Y_target_flat if len(np.unique(Y_target_flat)) > 1 else None # Tek sınıf varsa stratify kullanma
        )

        # LightGBM ile Önemi Hesapla
        agg_suffixes = ['_mean', '_std', '_min', '_max', '_last']
        agg_feature_names = [f'{base}{suffix}' for base in all_base_features for suffix in agg_suffixes]
        
        importance_df = train_lightgbm_get_importance(
            X_train_tab, X_val_tab, y_train, y_val, agg_feature_names, company
        )
        
        # Temel özellik adını ekle (Bu aşamada agg feature'ların adını alıyoruz)
        importance_df['base_feature'] = ['_'.join(f.split('_')[:-1]) for f in importance_df['feature']]
        importance_df['company'] = company
        
        # Toplam önem yüzdesini hesapla
        total_sum = importance_df['importance'].sum()
        importance_df['total_importance'] = importance_df['importance'] / total_sum if total_sum > 0 else 0
        
        global_importance_results.append(importance_df)
        
        # Belleği hemen boşalt
        del X_data, Y_data, Y_target, X_seq, Y_target_flat, X_tab, X_train_tab, X_val_tab
    
    if not global_importance_results:
        print("Hata: Hiçbir şirket için geçerli önem skoru toplanamadı.")
        return

    # Adım 3 & 4: Global Önemi Birleştir ve Seçim Yap
    global_importance_df = pd.concat(global_importance_results, ignore_index=True)
    
    # Seçim yaparken sadece temel özellikler ve toplam önemleri kullanılır
    selected_base_features, final_base_importance_df = select_top_features(
        global_importance_df, top_n_base=TOP_N
    )

    # Sonuçları Kaydetme
    selection_file = os.path.join(OUT_DIR, 'selected_top_100_features_global.txt')
    base_importance_file = os.path.join(OUT_DIR, 'base_feature_importance_global.csv')
    
    with open(selection_file, 'w') as f:
        for feat in selected_base_features:
            f.write(feat + '\n')
            
    final_base_importance_df.sort_values(by='avg_base_importance_pct', ascending=False).to_csv(base_importance_file, index=False)
    
    print("\n" + "="*50)
    print(f"✅ Özellik Seçimi Tamamlandı.")
    print(f"Seçilen Temel Özellik Sayısı: {len(selected_base_features)} / {TOP_N}")
    print(f"Ortalama En Önemli 10 Özellik:")
    for _, row in final_base_importance_df.head(10).iterrows():
         print(f"-> {row['base_feature']}: {row['avg_base_importance_pct']:.2f}%")
    print(f"Seçilen özellikler şuraya kaydedildi: {selection_file}")
    print("="*50)

if __name__ == '__main__':
    # Dikkat: Bu kodun çalışması için make_numeric_columns, aggregate_windows
    # ve create_sequences fonksiyonlarının tanımlı olması gerekir.
    # Bu örneği mevcut dosyanıza eklediğinizden emin olun.
    main_feature_selection()