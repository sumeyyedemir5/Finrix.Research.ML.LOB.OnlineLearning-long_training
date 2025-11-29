from online_traning import load_data, make_numeric_columns, prepare_data, random_chromosome
import numpy as np

# 1) Veriyi yükle
X_test, y_test, X_train, y_train, X_val, y_val, unique_days, g_eta, g_sigma = load_data('AKBNK', day='', test=True)
# new.py içinde, mevcut X_train yüklendikten sonra:
sel = random_chromosome['selected_features']
X_df = make_numeric_columns(X_train.copy())
X_use = X_df[[c for c in sel if c in X_df.columns]].copy()

# 1) Tamamı 0 olan ve sıfır varyanslı kolonları at
zero_cols = [c for c in X_use.columns if (X_use[c].fillna(0)==0).all()]
var0_cols = list(X_use.var(numeric_only=True)[lambda s: s.fillna(0)==0].index)
drop_cols = set(zero_cols) | set(var0_cols)

clean_features = [c for c in sel if c in X_use.columns and c not in drop_cols]
print('Kullanılacak özellik sayısı:', len(clean_features))

# (İsteğe bağlı) kaydet
with open('selected_features_clean.txt', 'w') as f:
    f.write('\n'.join(clean_features))