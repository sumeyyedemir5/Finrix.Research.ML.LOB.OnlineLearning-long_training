import pandas as pd
import numpy as np
import os
from pathlib import Path
import re

# Define your data directory and structure (adjust these to match your setup)
data_dir = "X_y_data"
main_dir = '/Users/jeanvaljean/Desktop/Proje_Finrix/Processed_data'
company1 = 'AKBNK'
company2 = 'YKBNK'
company3 = 'ISCTR'
company4 = 'GARAN'
companies = [company1, company2, company3, company4]
selected_features_path = os.path.join(main_dir,'selected_features.txt')
selected_features_path = '/Users/jeanvaljean/Desktop/Proje_Finrix/GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/selected_features.txt'
with open(selected_features_path, 'r') as f:
        selected_features = f.readlines()
selected_features = [feature.strip() for feature in selected_features]

# Scan through files to extract unique dtime values 
days = []
for root, dirs, files in os.walk(data_dir):
    for file in files:
        # Check if file matches the pattern {yyyyddmm}_X_train_{company}.csv or similar
        #If you change the name of the files, you need to change the regex
        match = re.search(r'(\d{8})_X_train_(?:\w+).csv', file)
        if match:
            dtime = match.group(1)
            if dtime not in days:
                days.append(dtime)
days = sorted(days)

splits = ["train", "val", "test"]
def make_numeric_columns(df):
    if df is None:
        return None

    mappings = {
        'day_trade': {'Monday': 1, 'Tuesday': 2, 'Wednesday': 3,
                    'Thursday': 4, 'Friday': 5, 'Saturday': 6, 'Sunday': 7},
        'SV_Volatility_Regime_StochasticVolatility': {'Low': -1, 'Medium': 0, 'High': 1},
        'RSI_Category_RSI': {'Neutral': 0, 'Overbought': 1, 'Oversold': -1},
        'Volume_Decrease_NVI': {False: 0, True: 1},
        'Side': {'S': 0, 'B': 1}
    }

    for column in df.columns:        
        if column in mappings:
            df[column] = df[column].map(mappings[column])
        elif column.startswith('Side'):
            df[column] = df[column].map(mappings['Side'])
        elif column.startswith('Timestamp') or column.startswith('Time'):
            df[column] = pd.to_datetime(df[column], errors='coerce').astype('int64', errors='ignore')
    
    df = df.apply(pd.to_numeric, errors='coerce')
    return df

# Function to load and combine all data
def load_all_data():
    all_data = []
    

    for day in days:
        for split in splits:
            for company in companies:
            
                # Adjust file path format to match your data organization
                file_path = Path(data_dir) / f"{day}_X_{split}_{company}.csv"
                
                try:
                    # Load the file
                    df = pd.read_csv(file_path)        
                    # Create a file-specific copy of selected features
                    available_features = []
                    missing_columns = []
                    for feature in selected_features:
                        if feature in df.columns:
                            available_features.append(feature)
                        else:
                            missing_columns.append(feature)
                    
                    if missing_columns:
                        print(f"Warning: Missing features in {file_path}: {missing_columns}")
                    
                    # Use only available features for this file
                    df = df[available_features]
                    
                    #check column matching one more time
                    if list(df.columns) != available_features:
                        df = df[available_features]
                        df.to_csv(file_path, index=False)                    
                    all_data.append(df)
                except FileNotFoundError:
                    print(f"Warning: Could not find file {file_path}")
    
    # Combine all dataframes
    combined_data = pd.concat(all_data, ignore_index=True)
    combined_data = make_numeric_columns(combined_data)
    return combined_data

# Load all data
combined_df = load_all_data()

# Calculate statistics for each column
stats = {}
for column in combined_df.columns:
    # Skip metadata columns added by the function
    if column in ['company', 'day', 'split']:
        continue
        
    median = combined_df[column].median()
    std_dev = combined_df[column].std()
    epsilon = 1e-10
    if std_dev < epsilon:
        std_dev = epsilon
    
    stats[column] = {
        'median': median,
        'standard_deviation': std_dev
    }

# Display the results
for column, values in stats.items():
    print(f"{column}:")
    print(f"  Median: {values['median']}")
    print(f"  Standard Deviation: {values['standard_deviation']}")
    print()

# Optionally save the results to a file
results_df = pd.DataFrame({
    'column': list(stats.keys()),
    'median': [stats[col]['median'] for col in stats.keys()],
    'standard_deviation': [stats[col]['standard_deviation'] for col in stats.keys()]
})
results_df.fillna({'standard_deviation':0.5, 'median':1e-10}, inplace=True)

results_df.to_csv(os.path.join(main_dir,'column_statistics.csv'), index=False)
