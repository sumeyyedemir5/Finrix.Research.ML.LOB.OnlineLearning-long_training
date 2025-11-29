"""
KULLANIM ÖNCESİ DİKKAT EDİLMESİ GEREKENLER:

1. Dizin Yapısı ve Dosya Formatı:
   - Ana veri dizini: `data_dir` değişkeninde belirtilmiştir (örn: `/media/furkan/01DBDF0E448AE0D0/Data/finrix_data`).
   - Her gün için bir klasör olmalı (örn: `20240102`, `20240103` gibi).
   - Her gün klasörü altında bir `ProcessedData` klasörü bulunmalı.
   - `ProcessedData` klasörü altında aşağıdaki alt klasörler ve dosya isimleri olmalı:
     * `4_DailySymbolTradesCSVs/{COMPANY}_Trades.csv`
     * `6-OHLCV/{COMPANY}*_OHLCV.csv` (örn: `AKBNK-72636_OHLCV.csv`)
     * `7-OHLCT/{COMPANY}*_OHLCT.csv`
     * Özellik dosyaları: Belirtilen feature dizinlerinde `{COMPANY}_*` ile başlayan csv dosyaları (örn: `10-ArimaModelFeatures/AKBNK_Arima_Feature.csv`)

2. Çalışma Akışı:
   - Her şirket ve her gün için ilgili dosyalar okunur, zaman filtreleri ve forward fill uygulanır.
   - Tüm feature dosyaları ana veriyle birleştirilir.
   - NaN temizliği ve saat filtreleri uygulanır (10:00-18:00 arası).
   - Sonuçlar, şirket ve gün bazında `Merged/{tarih}/` klasörüne kaydedilir.
   - Sonrasında Tüm günler birleştirilerek, `Merged/all_days/` klasörüne X_company.csv ve Y_company.csv olarak kaydedilir.
   - Burada X dosyası, bağımsız değişkenleri (feature'lar), Y dosyası ise hedef değişkenleri (target_columns: Side_trade, Timestamp_trade, Price_trade, Volume_trade, delay, ID_trade) içerir.
"""
import os
import pandas as pd
from tqdm import tqdm
import glob
import logging
from datetime import timedelta
import numpy as np
import re
import threading

# Loglama konfigürasyonu
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
data_dir = "/media/furkan/01DBDF0E448AE0D0/Data/finrix_data"
#output dir is the directory that contains all the output files
output_dir= "Merged"

trades_dir = '4_DailySymbolTradesCSVs'
ohlcv_dir = '6-OHLCV'
ohlct_dir = '7-OHLCT'
#Target columns for the output files
target = ['Side_trade', 'Timestamp_trade', 'Price_trade', 'Volume_trade', 'delay', 'ID_trade']
os.makedirs(output_dir, exist_ok=True)
# Feature dizinleri
feature_dirs = [
    '10-ArimaModelFeatures', '11-KalmanFilterFeatures', '12-FourierTransformFeatures',
    '13-WaveletAnalysisFeatures', '14-LstmNetworksFeatures', '20-GarchModelFeatures',
    '21-EwmaFeatures', '22-RealizedVolatilityFeatures', '23-HlcVolatilityEstimatorFeatures',
    '24-StochasticVolatilityFeatures', '30-EmaFeatures', '31-BollingerBandsFeatures',
    '32-RsiFeatures', '33-MacdFeatures', '34-FibonacciRetracementFeatures',
    '40-VwapFeatures', '41-MfiFeatures', '42-ChaikinMoneyFlowFeatures',
    '43-ObvFeatures', '44-NviFeatures'
]
dates = []
# Getting the dates from the data directory
for date in os.listdir(data_dir):
    if os.path.isdir(os.path.join(data_dir, date)):
        dates.append(date)
dates = sorted(dates)

# Iterate over each company name in the folder
companies = []
for file_name in glob.glob(os.path.join(data_dir, date, trades_dir, "*.csv")):
    # Extract the name after the directory and before the first '-'
    comp_name = file_name.split(os.path.join(data_dir, trades_dir, ''))[-1].split('-')[0]
    companies.append(comp_name)
companies = sorted(companies)
#find file function
def find_file(base_path, sub_dir, pattern):
    search_path = os.path.join(base_path, sub_dir, pattern)
    files = glob.glob(search_path)
    return files[0] if files else None

#find feature file function 
def find_feature_file(base_path, company, feature_dir):
    pattern = f"{base_path}/{feature_dir}/{company}*"
    files = glob.glob(pattern)
    return files[0] if files else None

def intraday_trade_count(dir, output_dir, time_intervals = [1, 5, 15, 30, 60]):
    '''
    This function calculate the distribition of the order per various time intervals.
    '''
    logging.basicConfig(filename='process_log.log', level=logging.INFO, format='%(asctime)s - %(message)s')
    data =os.path.join(dir, trades_dir)
    csv_files = [os.path.join(dir, trades_dir, f) for f in os.listdir(data) if f.endswith('.csv')]
    all_data = []
    for file in tqdm(csv_files, desc="Reading CSV files"):
        try:
            df = pd.read_csv(file)
            all_data.append(df)
        except Exception as e:
            logging.error(f"Error reading {file}: {e}")
            continue
    if not all_data:
        raise ValueError("No valid CSV files found in the directory!")

    data = pd.concat(all_data, ignore_index=True)

    data['Timestamp'] = pd.to_datetime(data['Timestamp'], errors='coerce')
    data = data[(data['Timestamp'].dt.time >= pd.to_datetime('10:00').time()) & 
                (data['Timestamp'].dt.time <= pd.to_datetime('18:00').time())]
    if data.empty:
        raise ValueError("No data available in the specified time range!")
    grouped_data_dict = {}
    for interval in time_intervals:
        try:
            data[f'Timestamp_{interval}min'] = data['Timestamp'].dt.floor(f'{interval}min')
            
            grouped_data = data.groupby(f'Timestamp_{interval}min').size().reset_index(name='count')
            
            # Check if grouped_data is empty
            if grouped_data.empty:
                logging.warning(f"No data for interval {interval} minutes.")
                continue

            # Calculate total count
            total_count = data.shape[0]
            
            # Convert counts to percentages
            grouped_data[f'perc_{interval}min'] = (grouped_data['count'] / total_count) * 100
            grouped_data = grouped_data.drop(columns=['count'])

            # Convert time to minutes since midnight
            grouped_data['minutes'] = grouped_data[f'Timestamp_{interval}min'].dt.hour * 60 + grouped_data[f'Timestamp_{interval}min'].dt.minute
            grouped_data_dict[interval] = grouped_data

            # Statistical calculations
            mean_count = grouped_data[f'perc_{interval}min'].mean()
            median_count = grouped_data[f'perc_{interval}min'].median()
            percentile_95 = np.percentile(grouped_data[f'perc_{interval}min'], 95)
            max_count = grouped_data[f'perc_{interval}min'].max()
            min_count = grouped_data[f'perc_{interval}min'].min()
                
            grouped_csv_path = os.path.join(output_dir, f'GroupedData_{interval}min.csv')
            grouped_data.to_csv(grouped_csv_path, index=False)

        except Exception as e:
            logging.error(f"Error processing interval {interval} minutes: {e}")

def add_percentage(trades_df, intervals=[1, 5, 15, 30, 60], group_output_dir="20240102/Feature_Selection/grouped_data"):
    """
    Adds percentage information to the trades DataFrame from grouped data CSV files.

    Parameters:
    - trades_df (DataFrame): The trades DataFrame to be updated.
    - intervals (list): List of intervals in minutes for which percentage data is added.
    - group_output_dir (str): Directory where grouped data CSV files are located.

    Returns:
    - DataFrame: The updated trades DataFrame with percentage information.
    """
    for interval in intervals:
        grouped_csv_path = os.path.join(output_dir_date, f'GroupedData_{interval}min.csv')
        grouped_df = pd.read_csv(grouped_csv_path)

        # Remove 'minutes' column
        grouped_df = grouped_df.drop(columns=['minutes'])

        # Align timestamps to the nearest interval
        rounded_timestamp_trade = trades_df['Timestamp_trade'].dt.floor(f'{interval}min')

        # Ensure 'Timestamp' column in grouped data is in datetime format
        time_column = f'Timestamp_{interval}min'
        grouped_df[time_column] = pd.to_datetime(grouped_df[time_column])

        # Merge percentage data into trades DataFrame
        trades_df = pd.merge(
            trades_df, grouped_df,
            left_on=rounded_timestamp_trade,
            right_on=time_column,
            how='left'
        )

        # Drop the redundant time column after merging
        trades_df = trades_df.drop(columns=[time_column])

    return trades_df

def create_time_data(trades_df, company):
    trades_df['Timestamp'] = pd.to_datetime(trades_df['Timestamp'])

    trades_df['hour'] = trades_df['Timestamp'].dt.hour
    trades_df['day'] = trades_df['Timestamp'].dt.day_name()  # Get the day name (e.g., Monday)
    trades_df['month'] = trades_df['Timestamp'].dt.month
    trades_df['week'] = trades_df['Timestamp'].dt.isocalendar().week  # Get the ISO week number



#Finding all realted files for a company
def process_company(company, base_path, output_path):
    logging.info(f"Şirket işleniyor: {company}")
    
    trades_file = find_file(base_path, trades_dir, f'{company}*_Trades.csv')
    ohlcv_file = find_file(base_path, ohlcv_dir, f'{company}*_OHLCV.csv')
    ohlct_file = find_file(base_path, ohlct_dir, f'{company}*_OHLCT.csv')
    
    if not all([trades_file, ohlcv_file, ohlct_file]):
        logging.warning(f"{company} için eksik ana dosyalar")
        return None

    # Ana verileri oku
    trades_df = pd.read_csv(trades_file)
    #add tme features for trades
    trades_df['Timestamp'] = pd.to_datetime(trades_df['Timestamp'])
    trades_df['hour'] = trades_df['Timestamp'].dt.hour
    trades_df['day'] = trades_df['Timestamp'].dt.day_name()  # Get the day name (e.g., Monday)
    trades_df['month'] = trades_df['Timestamp'].dt.month
    trades_df['week'] = trades_df['Timestamp'].dt.isocalendar().week  # Get the ISO week number

    ohlcv_df = pd.read_csv(ohlcv_file)
    #os.remove(ohlcv_file)
    ohlct_df = pd.read_csv(ohlct_file)
    #os.remove(ohlct_file)
    create_time_data(trades_df, company)
    #handling with null values in OHLCV data
    columns_to_propagate = ['Open', 'High', 'Low', 'Close']
    for col in columns_to_propagate:
        ohlcv_df[col] = ohlcv_df[col].ffill().where(ohlcv_df['Volume'] == 0, ohlcv_df[col])
    # Add suffixes to columns
    ohlcv_df.columns = [f"{col}_ohlcv" for col in ohlcv_df.columns] 
    trades_df.columns = [f"{col}_trade" for col in trades_df.columns] 
    ohlct_df.columns = [f"{col}_ohlct" for col in ohlct_df.columns] 

    # Fixing the timestamp type
    trades_df['Timestamp_trade'] = pd.to_datetime(trades_df['Timestamp_trade'])
    ohlcv_df['Timestamp_ohlcv'] = pd.to_datetime(ohlcv_df['Timestamp_ohlcv'])
    ohlct_df['Time_ohlct'] = pd.to_datetime(ohlct_df['Time_ohlct'])

    # Feature dosyalarını bul
    feature_files = []
    for feature_dir in feature_dirs:
        feature_file = find_feature_file(base_path, company, feature_dir)
        if feature_file:
            feature_files.append((feature_dir, feature_file))
        else:
            logging.warning(f"{feature_dir} feature dosyası bulunamadı: {company}")
    
    
    logging.info(f"{company} için tüm dosyalar bulundu")
    return trades_df, ohlcv_df, ohlct_df, feature_files


# Merging logic for ohlcv and trades 
def merge_ohlcv_trades(ohlcv_df, trades_df):
    """
    Merge OHLCV data with trades based on time ranges.
    Much faster than nested loops using vectorized operations.
    """

    trades_sorted = trades_df.sort_values('Timestamp_trade')
    ohlcv_sorted = ohlcv_df.sort_values('Timestamp_ohlcv')
    
    # Find which OHLCV period each trade belongs to
    merged_df = pd.merge_asof(
        trades_sorted,
        ohlcv_sorted,
        left_on='Timestamp_trade',
        right_on='Timestamp_ohlcv',
        direction='backward',
        allow_exact_matches=False
    )

    
    return merged_df
def merge_ohlct(merged_df, ohlct_df):
    """
    Merge OHLCT data with merged_df using the closest prior timestamp.
    Much faster than row-by-row iteration.
    """
    # Ensure both dataframes are sorted by their timestamp columns
    merged_df_sorted = merged_df.sort_values('Timestamp_trade')
    ohlct_df_sorted = ohlct_df.sort_values('Time_ohlct')
    
    # Use merge_asof for backward search (closest prior timestamp)
    final_merged_df = pd.merge_asof(
        merged_df_sorted, 
        ohlct_df_sorted,
        left_on='Timestamp_trade', 
        right_on='Time_ohlct',
        direction='backward',
        allow_exact_matches=False
    )
    return final_merged_df

   
def merge_feature_files(final_merged_df, feature_files):
    # Merging logic for feature files
    files_to_remove = []
    for feature_dir, feature_file in feature_files:
        try:
            feature_df = pd.read_csv(feature_file)
            
            file_name = feature_file.split('/')[-1] 
            feature_type = file_name.split('_')[1]
            feature_name = file_name.split('_')[2]  # Assuming the third part is the feature name
            
            # Detecting the type of feature file and setting the corresponding ID column
            feature_id_column = 'ID_'+feature_name
            if feature_type == 'Trades':
              id_column = f'ID_trade'
            else:
                id_column = f'ID_{feature_type.lower()}'

            # Rename columns in feature_df to avoid conflicts
            feature_df.columns = [f"{col}_{feature_name}" for col in feature_df.columns]

            # Merge feature data with final merged data based on the appropriate ID column
            final_merged = pd.merge(final_merged_df, feature_df,  left_on=id_column, right_on=feature_id_column)  # Use the correct ID column from feature_df
            files_to_remove.append(feature_file)
            final_merged_df = final_merged
            del final_merged, feature_df
        except Exception as e:
            logging.error(f"Error merging feature files: {e}")
            continue
    #Handling with duplicate columns
    transposed_df = final_merged_df.T
    # Remove duplicate columns based on their content
    df_unique = transposed_df.drop_duplicates(keep='first').T
    # Optional: To save the updated DataFrame back to the original variable
    final_merged = df_unique
    """for file in files_to_remove:
        if os.path.exists(file):
            os.remove(file)"""
    return final_merged
def remove_nan(data, save = False, company = None):
    # Sort the DataFrame by 'timestamp_trade'
    data['Timestamp_trade'] = pd.to_datetime(data['Timestamp_trade'], errors='coerce')
    # Prepare data_info with consistent lengths
    empty_columns = [col for col in data.columns if data[col].isna().any()]  # Check if any values are NaN
    num_of_nan = [data[col].isna().sum() for col in data.columns]
    percentage_of_nan = [(data[col].isna().sum() / len(data) * 100) for col in data.columns]
    print("Before time filter:", data.shape)
    # Take only trades between 10:00 and 18:00
    data = data[(data['Timestamp_trade'].dt.time >= pd.to_datetime('10:00').time()) & 
                (data['Timestamp_trade'].dt.time <= pd.to_datetime('18:00').time())]
    #Fill na wth ffill
    print("After time filter:", data.shape)
    data = data.ffill()
    print("After ffill:", data.shape)
    #If there s na at the start of data, drop the row
    #data = data.dropna(axis=0, how='any')
    print("After dropna:", data.shape)
    threshold = 50
    for col in data.columns:
        if data[col].isna().sum() / len(data) * 100 > threshold:
            data = data.drop(columns=[col])



    # Prepare data_info with consistent lengths
    empty_columns = [col for col in data.columns if data[col].isna().any()]  # Check if any values are NaN
    num_of_nan = [data[col].isna().sum() for col in data.columns]
    percentage_of_nan = [(data[col].isna().sum() / len(data) * 100) for col in data.columns]

    if percentage_of_nan:
        logging.warning(f"Percentage of NaN: {percentage_of_nan}")

    return data
def output_extracter_save(merged_df, company, target_columns, output_dir):
    ''' 
    takes merged_df and handles inf values then split them into 
    X(independent variables) and y(target variables)
    '''      
    if merged_df.isnull().any().any():
        logging.warning(f"merged_df still contains NaN values after cleaning.")
    
    merged_df['Timestamp_trade'] = pd.to_datetime(merged_df['Timestamp_trade'])
    merged_df = merged_df.sort_values(by='Timestamp_trade')  

    # Create a new column 'delay' which is the difference between consecutive rows in Timestamp_trade
    merged_df['delay'] = merged_df['Timestamp_trade'].diff().dt.total_seconds()
    # Select target columns and shift them down by one row
    if merged_df.isnull().any().any():
        logging.warning(f"merged_df still contains NaN values after cleaning.")
    y = merged_df[target_columns].shift(-1)
    if 'ID_trade' in target_columns:
        target_columns.remove('ID_trade')
    # We will use timestamp_trade for indexing later

    X = merged_df.drop(columns=target_columns)

    # Remove the last row of X and y to align them after shifting
    X = X[:-1]
    y = y[:-1]
    
    if X.isnull().any().any():
        logging.warning(f"X still contains NaN values after cleaning.")
    if y.isnull().any().any():
        logging.warning(f"y still contains NaN values after cleaning.")
    
    # Save the feature and target DataFrames to CSV files
    X.to_csv(os.path.join(output_dir, f"X_{company}.csv"), index=False)
    y.to_csv(os.path.join(output_dir, f"Y_{company}.csv"), index=False)

def merge_days(data_dir,output_dir):
    output_dir = os.path.join(output_dir, "all_days")
    os.makedirs(output_dir, exist_ok=True)
    for company in companies:
        all_data = []
        try:
            for date in dates:
                try:
                    data_dir_date = os.path.join(data_dir, date)
                    df = pd.read_csv(os.path.join(data_dir_date, f"{company}_merged.csv"))
                    all_data.append(df)
                except:
                    print(f"{company} has no file for {date} ")
                    continue

                
            all_data = pd.concat(all_data, ignore_index=True)
            output_extracter_save(all_data, company, target_columns=target, output_dir=output_dir)
            logging.info(f"{company} için veriler başarıyla işlendi")
        except Exception as e:
            logging.error(f"{company} işlenirken hata oluştu: {str(e)}")
            continue


if __name__ == "__main__":
    for date in dates:
        data_dir_date = os.path.join(data_dir, date, 'ProcessedData')
        output_dir_date = os.path.join(output_dir, date)
        os.makedirs(output_dir_date, exist_ok=True)
        intraday_trade_count(data_dir_date, output_dir_date)
        for company in companies:
            result = process_company(company, data_dir_date, output_dir_date)
            if result is not None:
                trades_df, ohlcv_df, ohlct_df, feature_files = result
                trades_df = add_percentage(trades_df)
                merged_df = merge_ohlcv_trades(ohlcv_df, trades_df)
                merged_df = merge_ohlct(merged_df, ohlct_df)
                final_merged_df = merge_feature_files(merged_df, feature_files)
                final_merged_df = remove_nan(final_merged_df, company = company)
                target_columns = target.copy()
                if len(dates) == 1:
                    output_extracter_save(final_merged_df, company, target_columns=target_columns)
                    del final_merged_df, trades_df
                else:
                    final_merged_df.to_csv(os.path.join(output_dir_date, f"{company}_merged.csv"), index=False)
                    del final_merged_df, trades_df
    if len(dates) > 1:
        merge_days(output_dir,output_dir)


            
