import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import os

X_y_data_folder = 'GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/online_training/X_y_data/bank_stocks_20240102'
def encoding(df):
    # Label encoding for categorical columns with ordinal values	
    if df is None:
        return None

    mappings = {
        'SV_Volatility_Regime_StochasticVolatility': {'Low': -1, 'Medium': 0, 'High': 1},
        'RSI_Category_RSI': {'Oversold':-1, 'Neutral': 0, 'Overbought': 1},
        'Volume_Decrease_NVI': {False: -1, True: 1},
        'Side': {'S': 0, 'B': 1}
    }

    for column in df.select_dtypes(include=['object']).columns:
        if column in mappings:
            df[column] = df[column].map(mappings[column])
        elif column.startswith('Side'):
            df[column] = df[column].map(mappings['Side'])
        elif column.startswith('Timestamp') or column.startswith('Time'):
            # Keep timestamps in their original format as strings
            print(df[column].dtype)
    if 'Volume_Decrease_NVI' in df.columns:
        df['Volume_Decrease_NVI'] = df['Volume_Decrease_NVI'].map({False: -1, True: 1})

        # Applying One-Hot Encoding
    if 'day_time.csv' in df.columns:
        one_hot_encoded = pd.get_dummies(df['day_time.csv'], prefix='day')

        # Concatenating the one-hot encoded columns back to the original DataFrame
        df = pd.concat([df, one_hot_encoded], axis=1)
        df.drop('day_time.csv', axis=1, inplace=True)  # Drop the original non-numeric column
        # Displaying the result
    return df

def output_extracter_save(company, target_columns=['Side_trade', 'Timestamp_trade', 'Price_trade', 'Volume_trade', 'delay', 'ID_trade']
                          , output_dir=X_y_data_folder):
    ''' 
    takes merged_df and handles inf values then split them into 
    X(independent variables) and y(target variables)
    '''      
    merged_path = os.path.join(X_y_data_folder, f'merged_{company}.csv')
    merged_df = pd.read_csv(merged_path)
    if merged_df.isnull().any().any():
        print(f"merged_df still contains NaN values after cleaning.")
    merged_df['Timestamp_trade'] = pd.to_datetime(merged_df['Timestamp_trade'])
    merged_df = merged_df.sort_values(by='Timestamp_trade')  
    merged_df['Timestamp_trade'] = pd.to_datetime(merged_df['Timestamp_trade'])
    # Create a new column 'delay' which is the difference between consecutive rows in Timestamp_trade
    merged_df['delay'] = merged_df['Timestamp_trade'].diff().dt.total_seconds()
    merged_df['delay'][0] = 0
    # Select target columns and shift them down by one row
    nan_columns = merged_df.columns[merged_df.isnull().any()]
    if not nan_columns.empty:
        print(f"merged_df still contains NaN values after cleaning in columns: {nan_columns.tolist()}.")
    y = merged_df[target_columns].shift(-1)
    # We will use timestamp_trade for indexing later
    target_columns.remove('ID_trade')
    X = merged_df.drop(columns=target_columns)
    target_columns.append('ID_trade')
    # Remove the last row of X and y to align them after shifting
    X = X[:-1]
    y = y[:-1]
    if X.isnull().any().any():
        print(f"X still contains NaN values after cleaning.")
    if y.isnull().any().any():
        print(f"y still contains NaN values after cleaning.")
    # Save the feature and target DataFrames to CSV files
    X = encoding(X)
    y = encoding(y)
    # Split the data into train, validation, and test sets
    print(f"Total data size: {len(X)}")
    train_size = int(len(X) * 0.7)  # 70% for training
    print(f"Train size: {train_size}")
    val_size = int(len(X) * 0.15)    # 15% for validation
    print(f"Validation size: {val_size}")
    test_size = len(X) - train_size - val_size  # Remaining 15% for testing
    print(f"Test size: {test_size}")

    X_train, X_val, X_test = X[:train_size], X[train_size:train_size + val_size], X[train_size + val_size:]
    y_train, y_val, y_test = y[:train_size], y[train_size:train_size + val_size], y[train_size + val_size:]
    print(f"X_train size: {len(X_train)}")
    print(f"X_val size: {len(X_val)}")
    print(f"X_test size: {len(X_test)}")
    print(f"y_train size: {len(y_train)}")
    print(f"y_val size: {len(y_val)}")
    print(f"y_test size: {len(y_test)}")
    print(f"Total: {len(X_train) + len(X_val) + len(X_test)}")
    # Save the datasets to the output folder
    X_train.to_csv(os.path.join(X_y_data_folder, f'X_train_{company}.csv'), index=False)
    X_val.to_csv(os.path.join(X_y_data_folder, f'X_val_{company}.csv'), index=False)
    X_test.to_csv(os.path.join(X_y_data_folder, f'X_test_{company}.csv'), index=False)
    y_train.to_csv(os.path.join(X_y_data_folder, f'y_train_{company}.csv'), index=False)
    y_val.to_csv(os.path.join(X_y_data_folder, f'y_val_{company}.csv'), index=False)
    y_test.to_csv(os.path.join(X_y_data_folder, f'y_test_{company}.csv'), index=False)

companies = ['AKBNK',  'YKBNK']
for company in companies:
    output_extracter_save(company)