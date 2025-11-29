import pandas as pd
import os
directory = 'GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/online_training/X_y_data/bank_stocks_20240102'
selected_features_path = 'GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/online_training/selected_features.txt'
with open(selected_features_path, 'r') as f:
    selected_features = f.readlines()
selected_features = [feature.strip() for feature in selected_features]
def check_nan_values(X):
    """
    Take a dataframe to check for NaN values
    If there are columns with more than 90% NaN values, drop the column
    fill nan values with forward fill, use backwardfill for first row
    Then check for nan values again, 
    
    """
    # Scale the data
    for column in X.columns:
        if column.startswith('Timestamp') or column.startswith('Time'):
            X[column] = pd.to_datetime(X[column], errors='coerce').astype('int64', errors='ignore')
    
    # Check for NaN values before forward filling
    nan_columns = X.columns[X.isna().any()]
    if len(nan_columns) > 0:
        print(f"Columns with NaN values before forward fill: {nan_columns}")
        print("\nNaN percentages in each column:")
        
        # List to store columns to drop
        columns_to_drop = []
        
        for col in nan_columns:
            nan_percentage = (X[col].isna().sum() / len(X)) * 100
            print(f"{col}: {nan_percentage:.2f}% NaN values")
            
            # If more than 90% are NaN, mark for removal
            if nan_percentage > 90:
                columns_to_drop.append(col)
                print(f"⚠️ Column '{col}' will be removed due to high NaN percentage (>90%)")
        
        # Drop columns with high NaN percentage
        if columns_to_drop:
            X = X.drop(columns=columns_to_drop)
            print(f"\nRemoved {len(columns_to_drop)} columns with >90% NaN values")
        
        # Perform forward filling on remaining columns
        X = X.ffill()
        print("\nNaN check after filling:")
        total_nans = X.isna().sum().sum()
        total_cells = X.size
        if total_nans > 0:
            print(f"Total NaN values: {total_nans} ({(total_nans/total_cells)*100:.2f}% of all cells)")
        X = X.bfill()
        total_nans = X.isna().sum().sum()
        total_cells = X.size
        if total_nans > 0:
            print(f"Total NaN values: {total_nans} ({(total_nans/total_cells)*100:.2f}% of all cells)")
    return X

def check_missing_columns(company, data, selected_features):
    """
    Compare columns between dataset and selected features, identify missing columns.
    
    Args:
        data: pandas DataFrame containing the company data
        selected_features: list of feature names that are selected
        
    Returns:
        dict: Dictionary containing missing columns (columns in data but not in selected_features)
    """
    # Get all columns from the data
    data_columns = set(data.columns)
    
    # Convert selected_features to set for comparison
    selected_features_set = set(selected_features)
    
    # Find columns that exist in data but not in selected features
    missing_columns = []
    for feature in selected_features_set:
        if feature not in data_columns:
            print(f"Column {feature} not found in data")
            missing_columns.append(feature)
    
    # Create dictionary with missing columns
    missing_columns_dict = {
        'company': list(missing_columns)
    }
    
    return missing_columns_dict

def main():
    # Try to load existing missing columns dictionary from CSV if it exists
    try:
        existing_df = pd.read_csv('missing_columns.csv')
        missing_columns_dict = existing_df.to_dict()
    except FileNotFoundError:
        missing_columns_dict = {}
    
    # Load your actual data
    base_dir = 'online_training/X_y_data/bank_stocks_20240102'
    companies = ['AKBNK', 'YKBNK', 'GARAN', "TSKB", 'VAKBN']
    for company in companies:
        data = pd.read_csv(os.path.join(base_dir, f'X_train_{company}.csv'))
        data = check_nan_values(data)
        missing_columns = check_missing_columns(company, data, selected_features)
        missing_columns_dict[company] = missing_columns
    
    print(missing_columns_dict)
    # save the missing columns to a csv file
    missing_columns_df = pd.DataFrame(missing_columns_dict)
    missing_columns_df.to_csv(os.path.join(directory, 'missing_columns.csv'), index=False)
    
if __name__ == "__main__":
    main()
