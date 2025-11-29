import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input, Bidirectional, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam, RMSprop, SGD, Adadelta, Nadam
from tensorflow.keras.metrics import Precision, Recall, AUC
import numpy as np
import matplotlib.pyplot as plt
import os
import psutil
import time
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, precision_recall_curve, auc, 
    matthews_corrcoef, balanced_accuracy_score, log_loss, brier_score_loss, f1_score
)
from sklearn.utils.class_weight import compute_class_weight
import random
import json
import re
from datetime import datetime, timezone
from sklearn.preprocessing import RobustScaler
#paths = 
selected_features_path = 'selected_features_clean_backup.txt'
params_path = os.path.join('output', 'column_statistics.csv')
output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)
input_folder = 'Merged/all_days/Hizmet'
# Specific company folder for training (set to None to use all_days)
# Set to None by default so all CSVs under `input_folder` are discovered and used.
specific_company_folder = None  

tf.config.run_functions_eagerly(False)


def focal_loss(gamma=3.0, alpha=0.45):
    """Module-level focal loss factory.

    Returns a loss function named 'focal_loss_fixed' so it can be passed to
    Keras `custom_objects` when loading a saved model.
    """
    def focal_loss_fixed(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        # Binary crossentropy per sample
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        # p_t is model probability of the true class
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_factor = y_true * alpha + (1 - y_true) * (1 - alpha)
        modulating_factor = tf.pow((1.0 - p_t), gamma)
        return tf.reduce_mean(alpha_factor * modulating_factor * bce)
    # set a stable name so Keras can find it when loading from file
    focal_loss_fixed.__name__ = 'focal_loss_fixed'
    return focal_loss_fixed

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


def get_params(params_path, df):
    if os.path.exists(params_path):
        params = pd.read_csv(params_path).set_index('column')
        g_eta = params['median'].to_dict()
        g_sigma = params['standard_deviation'].to_dict()
    else:
        stats = {}
        print(f"There are no pre-calculated parameters.")
        for column in df.columns:
            median = df[column].median()
            std_dev = df[column].std()
            epsilon = 1e-10
            if std_dev < epsilon:
                std_dev = epsilon
            stats[column] = {
                'median': median,
                'standard_deviation': std_dev
            }
        # Save the results to a file once after computing all columns
        results_df = pd.DataFrame({
            'column': list(stats.keys()),
            'median': [stats[col]['median'] for col in stats.keys()],
            'standard_deviation': [stats[col]['standard_deviation'] for col in stats.keys()]
        })
        results_df.fillna({'standard_deviation': 0.5, 'median': 1e-10}, inplace=True)
        results_df.to_csv(params_path, index=False)
        g_eta = results_df.set_index('column')['median'].to_dict()
        g_sigma = results_df.set_index('column')['standard_deviation'].to_dict()
    return g_eta, g_sigma


# Discover companies dynamically by scanning CSV filenames in the input folder.
# This will find files like "X_AKBNK.csv", "20240101_X_AKBNK.csv", etc.
discovered_companies = set()
for root, dirs, files in os.walk(input_folder):
    for file in files:
        # Match patterns like X_COMPANY.csv or {date}_X_COMPANY.csv
        m = re.match(r'^(?:\d{8}_)?X_(?P<company>[A-Za-z0-9_-]+)\.csv$', file)
        if m:
            discovered_companies.add(m.group('company'))

companies = sorted(discovered_companies)

# If a specific company folder (or ticker) is provided, filter to it; otherwise use all discovered companies
if specific_company_folder:
    companies = [c for c in companies if c == specific_company_folder]
    if not companies:
        print(f"Warning: specific_company_folder='{specific_company_folder}' set but no matching CSVs were found under '{input_folder}'")
    else:
        print(f"Training only on {specific_company_folder} data from files under {input_folder}")
else:
    print(f"Discovered {len(companies)} companies under '{input_folder}': {companies}")

#parameters
random_chromosome = {    
    'model_id': f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    'gru_units': [64, 32],  # Increased model capacity
    'optimizer': 'adam',  # Switch to adam which is more stable
    'learning_rate': 0.0005,  # Reduced learning rate for stability
    'batch_size': 512,
    'num_gru_layers': 2,
    'time_steps': 30,
    'scaling_function': 'updated_sigmoid',
    'order': 0,
    'patience': 20,  # Increased patience for longer training
    'number_of_epochs': 40,
    'test_on_testdata': True,
    'days': [""],
    'selected_features': []
}

with open(selected_features_path, 'r') as f:
    selected_features = f.readlines()

selected_features = [feature.strip() for feature in selected_features]

# Try to load missing columns info if available; otherwise skip filtering
matching_columns = None
_missing_candidates = [
    '/home/furkan/Desktop/new_folder/Finrix.Research.ML.LOB.OnlineLearning/X_y_data/bank_stocks_20240102/missing_columns.csv',
    os.path.join('X_y_data', 'bank_stocks_20240102', 'missing_columns.csv'),
    os.path.join(output_dir, 'missing_columns.csv')
]
for _p in _missing_candidates:
    if os.path.exists(_p):
        try:
            matching_columns = pd.read_csv(_p)
            break
        except Exception:
            matching_columns = None
            continue

# Create a set to collect all missing columns if data is present
all_missing_columns = set()

if matching_columns is not None:
    # Safely process each company
    for i in companies:
        try:
            if i in matching_columns.columns:
                # If the company exists as a column, evaluate its missing columns
                company_missing = eval(matching_columns[i][0])
                all_missing_columns.update(company_missing)
            else:
                print(f"Warning: No missing columns data for {i}, skipping...")
        except Exception as e:
            print(f"Error processing missing columns for {i}: {e}")

    # Filter out all identified missing columns
    selected_features = [feature for feature in selected_features if feature not in all_missing_columns]
else:
    print("missing_columns.csv not found. Skipping feature filtering by missing columns.")
random_chromosome["selected_features"] = selected_features
# Scan through files to extract unique dtime values 
for root, dirs, files in os.walk(input_folder):

    for file in files:
        # Check if file matches the pattern {yyyyddmm}_X_train_{company}.csv or similar
        #If you change the name of the files, you need to change the regex
        match = re.search(r'(\d{8})_X_train_(?:\w+).csv', file)
        if match:
            dtime = match.group(1)
            if dtime not in random_chromosome['days']:
                random_chromosome['days'].append(dtime)
random_chromosome['days'] = sorted(random_chromosome['days'])

#GPU installation check
try:
    import GPUtil  
    HAS_GPUTIL = True
except ImportError:
    print("GPUtil not installed. Install with 'pip install gputil' for better GPU monitoring")
    HAS_GPUTIL = False
# Check if GPU is available and print device information
print("Checking GPU availability:")
gpus = tf.config.list_physical_devices('GPU')
print(f"Available GPUs: {gpus}")

if gpus:
    try:
        # Prevent TensorFlow from allocating all GPU memory at once
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
            
        x = tf.random.normal([10000, 10000])
        y = tf.random.normal([10000, 10000])
        with tf.device('/GPU:0'):
            a = x*y
        del x, y, a

    except RuntimeError as e:
        print(f"GPU setup error: {e}")

# Verify that TensorFlow operations are actually running on GPU
def verify_gpu_usage():
    # Create a simple test tensor and perform operations
    print("\nVerifying GPU usage with a simple operation...")
    with tf.device('/GPU:0'):
        a = tf.random.normal([1000, 1000])
        b = tf.random.normal([1000, 1000])
        start_time = time.time()
        c = tf.matmul(a, b)
        # Force execution
        result = c.numpy()
        end_time = time.time()
    
    print(f"Matrix multiplication took {end_time - start_time:.4f} seconds")
    print(f"Tensor device: {c.device}")
    return 'gpu' in c.device.lower() or 'metal' in c.device.lower()

is_using_gpu = verify_gpu_usage()
if is_using_gpu:
    print("✅ TensorFlow is successfully using the GPU")
else:
    print("❌ TensorFlow is NOT using the GPU. Check configuration.")


def load_data(company, day = '', test= False):
    chunk_size = 10000  # Adjust based on your available memory
    
    # Determine the correct folder path
    # If a specific_company_folder is set and exists as a subfolder under input_folder,
    # prefer loading files from that subfolder (e.g. Merged/all_days/HALKB/X_HALKB.csv)
    specific_folder_path = os.path.join(input_folder, specific_company_folder) if specific_company_folder else None
    if specific_company_folder and os.path.exists(specific_folder_path):
        folder_path = specific_folder_path
        # For specific company folder, use direct file names without day prefix
        x_file = os.path.join(folder_path, f'X_{company}.csv')
        y_file = os.path.join(folder_path, f'Y_{company}.csv')
    else:
        # Use original logic for all_days folder
        folder_path = input_folder
        if day != '':
            day = day + '_'
        x_file = os.path.join(folder_path, f'{day}X_{company}.csv')
        y_file = os.path.join(folder_path, f'{day}Y_{company}.csv')
    
    # Load training data in chunks
    X_chunks = []
    y_chunks = []
    for chunk in pd.read_csv(x_file, chunksize=chunk_size):
        X_chunks.append(chunk)
    for chunk in pd.read_csv(y_file, chunksize=chunk_size):
        y_chunks.append(chunk)
    X = pd.concat(X_chunks)
    X = make_numeric_columns(X)
    X.columns = X.columns.str.replace('time.csv', 'trade')
    y = pd.concat(y_chunks)
        # Drop unnecessary columns
    columns_to_drop = ['Timestamp_trade', 'ID_trade', 'delay', 'Price_trade', 'Volume_trade']
    columns_to_drop = [col for col in columns_to_drop if col in y.columns]
    
    # Clean up memory by dropping columns and converting to numpy arrays

    y = y.drop(columns=columns_to_drop)
    X = X.drop(columns=columns_to_drop,errors="ignore")
    y = make_numeric_columns(y)
    g_eta, g_sigma = get_params(params_path, X)
    data_length = len(X)
    train_length = int(data_length * 0.7)
    val_length = int(data_length * 0.15)
    test_length = int(data_length * 0.15)
    X_train = X.iloc[:train_length]
    y_train = y.iloc[:train_length]
    X_val = X.iloc[train_length:train_length+val_length]
    y_val = y.iloc[train_length:train_length+val_length]
    X_test = X.iloc[train_length+val_length:train_length+val_length+test_length]
    y_test = y.iloc[train_length+val_length:train_length+val_length+test_length]

    # Process dates if needed
    if 'Timestamp_trade' in y.columns:
        y['Timestamp_trade'] = pd.to_datetime(y['Timestamp_trade'])
        dates = y['Timestamp_trade'].dt.date
        unique_days = sorted(dates.unique())
    else:
        unique_days = []


    y_train = y_train.values
    y_val = y_val.values
    y_test = y_test.values
    return X_test, y_test, X_train, y_train, X_val, y_val, unique_days, g_eta, g_sigma



def prepare_data(X, y, time_steps=10, selected_features=[], scaling = 'updated_sigmoid', company = 'default'):
    """
    Prepare sequential data for time series forecasting with GRU/RNN models.
    
    This function:
    1. Scales numerical features using sigmoid function (0-1 range)
    2. Handles datetime features by converting to numerical timestamps
    3. Performs forward and backward filling of missing values
    4. Creates sliding window sequences of specified length (time_steps)
    5. Aligns features (X), targets (y), timestamps (t), and IDs for model training
    
    Parameters:
    -----------
    X : Feature DataFrame
    y : Target variable DataFrame
    t : Timestamp array for each data point
    ID : ID array for each data point
    time_steps : Number of historical time steps to include in each sample (window size)
    
    Returns:
    --------
    Tuple of numpy arrays (X_seq, y_seq, timestamps_seq, IDs_seq) with sequential data
    """
    # Identify columns that contain infinite values and the percentage of such values
    # Convert all numeric columns to float32
    selected_features = selected_features.copy() if selected_features is not None else []
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].astype(np.float32)
    inf_report = {}
    for column in X.columns:
        if pd.api.types.is_numeric_dtype(X[column]):
            inf_count = np.isinf(X[column]).sum()
            if inf_count > 0:
                inf_report[column] = {
                    'inf_count': inf_count,
                    'percentage_inf': (inf_count / X.shape[0]) * 100
                }
    # Display the report
    print("Infinity Values Analysis:")

    for col, info in inf_report.items():
        if info['percentage_inf'] > 0:
            print(f"{col}: {info['inf_count']} infinities, {info['percentage_inf']:.2f}% of the column")
        # For just now, Replace infinite values with median
        # Replace infinities with NaN
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
    # Scale the data
    for column in X.columns:
        if column.startswith('Timestamp') or column.startswith('Time'):
            X[column] = pd.to_datetime(X[column], errors='coerce').astype('int64', errors='ignore')
    
 # Check if all selected features exist in the dataframe
    # NOTE: This is now just a safety check, as features should already be filtered
    missing_features = [feature for feature in selected_features if feature not in X.columns]
    if missing_features:
        print(f"Warning: {len(missing_features)} selected features not in {company}'s dataframe.")
        # Add zeros for missing features instead of dropping them
        for feature in missing_features:
            X[feature] = 0
    
    # Select only the requested features (in the same order for all companies)
    X = X[selected_features]
    
    # Handle remaining NaN values with forward/backward fill
    X = X.ffill().bfill().fillna(0)  # Fill any remaining NaNs with 0
    
    # Apply scaling

    if scaling == 'reboust':
        # Initialize the RobustScaler
        scaler = RobustScaler()
        scaler.fit(X)
        X_scaled = scaler.transform(X)
        del scaler
    elif scaling == 'updated_sigmoid':
        # Scale data with updated sigmoid function 
        def sigmoid_standardization_global(data, k=10, alpha=1.5):
            # Create a list to store standardized columns
            standardized_columns = {}
            g_eta, g_sigma = get_params(params_path,data)
            # Process each column individually
            for column in data.columns:
                if column in g_eta and column in g_sigma:
                    # Get parameters from global dictionaries
                    eta = g_eta[column]
                    sigma = g_sigma[column]
                    
                    # Apply sigmoid to this specific column
                    standardized_columns[column] = 1 / (1 + np.exp(-1 * (data[column] - eta) / (sigma * k)))            
            
            # Create the final DataFrame all at once
            standardized_data = pd.DataFrame(standardized_columns, index=data.index)

                    
            # Return the standardized data
            return standardized_data
                    # Applying the sigmoid standardization
        # Applying the sigmoid standardization
        X_scaled = sigmoid_standardization_global(X)
        
    elif scaling == 'sigmoid':
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))
        X_scaled = sigmoid(X)
    # Convert all inputs to float32

    if not isinstance(X, np.ndarray):
        X = np.array(X_scaled, dtype=np.float32)
    if not isinstance(y, np.ndarray):
        y = np.array(y, dtype=np.float32)


    # Create sequences
    y = y.astype(np.float32)
    Xs, ys, = [], [],
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys), selected_features


def create_model(chromosome = random_chromosome, X_train_seq = None, y_train_seq = None):
    #random model architecture
    model_id = chromosome["model_id"]
    gru_units = chromosome["gru_units"]
    optimizer = chromosome["optimizer"]
    learning_rate = chromosome["learning_rate"]

    model_dir = os.path.join(output_dir, model_id)
    os.makedirs(model_dir, exist_ok=True)
    # Configure the optimizer based on chromosome specification with gradient clipping
    if optimizer == 'adamw':
        optimizer_to_use = tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-5, clipnorm=1.0)
    elif optimizer == 'adam':
        optimizer_to_use = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
    elif optimizer == 'rmsprop':
        optimizer_to_use = RMSprop(learning_rate=learning_rate)
    elif optimizer == 'sgd':
        optimizer_to_use = SGD(learning_rate=learning_rate)
    elif optimizer == 'nadam':
        optimizer_to_use = Nadam(learning_rate=learning_rate)
    elif optimizer == 'adadelta':
        optimizer_to_use = Adadelta(learning_rate=1.0)

    # Create a Sequential model with advanced architecture
    model = tf.keras.Sequential()
    # Dynamic input shape based on actual data
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    print(f"Model input shape: {input_shape}")
    model.add(Input(shape=input_shape))

    # Two-layer Bidirectional GRU per user request.
    # Use gru_sizes from chromosome (e.g. [128, 64]).
    # Minimize L2 regularization (use 1e-6) and rely on BatchNormalization + Dropout.
    l2_reg = 5e-6
    dropout_rate = 0.35 if chromosome.get('regularization', 'light') == 'light' else 0.5

    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    # First bidirectional GRU layer (returns sequences for stacking)
    first_units = gru_units[0] if isinstance(gru_units, (list, tuple)) and len(gru_units) > 0 else 128
    model.add(Bidirectional(GRU(
        units=first_units,
        return_sequences=True,
        recurrent_initializer='glorot_uniform',
        activation='tanh',
        recurrent_activation='sigmoid',
        reset_after=True,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        recurrent_regularizer=tf.keras.regularizers.l2(l2_reg)
    )))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))

    # Second bidirectional GRU layer (no sequences)
    second_units = gru_units[1] if isinstance(gru_units, (list, tuple)) and len(gru_units) > 1 else (gru_units[0] if isinstance(gru_units, (list, tuple)) else 64)
    model.add(Bidirectional(GRU(
        units=second_units,
        return_sequences=False,
        recurrent_initializer='glorot_uniform',
        activation='tanh',
        recurrent_activation='sigmoid',
        reset_after=True,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        recurrent_regularizer=tf.keras.regularizers.l2(l2_reg)
    )))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))

    # Final output
    model.add(Dense(1, activation='sigmoid'))

    # Use binary crossentropy with a small label smoothing for stability
    loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False, label_smoothing=0.01)

    # Compile the model with options to avoid the graph optimization error
    model.compile(
        optimizer=optimizer_to_use,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name='accuracy'),
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.BinaryAccuracy(name='balanced_accuracy', threshold=0.5)
        ]
    )
    return model, chromosome, model_dir, model_id


# Custom callback to track detailed metrics during training
class MetricsCallback(tf.keras.callbacks.Callback):
    """
    Custom callback to maintain in-memory logs of training metrics and track best model performance.
    
    This class:
    1. Stores metrics from each epoch in memory
    2. Tracks the best model performance based on validation loss
    3. Provides methods to access all logs or only the best epoch metrics
    """
    def __init__(self, company_name=None, unique_days=None, model_dir=None, chromosome=None, 
                 selected_features=None, order=1, scaling=None, test_on_testdata = False, test_data=None, validation_data=None,
                 val_X_array=None, val_y_array=None, test_X_array=None, test_y_array=None):
        super().__init__()
        self.logs = []
        self.order = order
        self.chromosome = chromosome
        self.model_dir = model_dir
        self.best_epoch_metrics = None
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.best_val_accuracy = 0
        self.epoch_start_time = None
        self.total_training_time = 0
        self.company_name = company_name
        self.test_dataset = test_data
        self.validation_data = validation_data
        self.test_on_testdata = test_on_testdata
        self.metrics_file = os.path.join(model_dir, f'metrics_{self.chromosome["model_id"]}.json')
        self.epoch_metrics_file = os.path.join(model_dir, f'epoch_metrics_{self.chromosome["model_id"]}.csv')
        self.epoch_metrics_df = pd.DataFrame()
        self.unique_days = unique_days
        self.selected_features = selected_features
        
        # Store raw arrays for threshold optimization (avoids dataset iteration issues)
        self.val_X_array = val_X_array
        self.val_y_array = val_y_array
        self.test_X_array = test_X_array
        self.test_y_array = test_y_array
    def save_metrics(self, epoch, logs):
        """Save metrics synchronously after each epoch"""
        try:
            # Ensure all values are numeric or None
            safe_logs = {}
            for key, value in logs.items():
                if isinstance(value, (int, float, np.number)):
                    safe_logs[key] = float(value)
                elif isinstance(value, str):
                    safe_logs[key] = value
                elif value is None:
                    safe_logs[key] = 0.0
                else:
                    try:
                        safe_logs[key] = float(value)
                    except (ValueError, TypeError, AttributeError):
                        safe_logs[key] = str(value)

            # Save epoch metrics to CSV
            epoch_data = {'epoch': epoch, 'company': self.company_name, **safe_logs}
            # Also save to a combined metrics file
            combined_metrics_file = os.path.join(self.model_dir, f'training_history_{self.chromosome["model_id"]}.csv')
            if os.path.exists(combined_metrics_file):
                combined_df = pd.read_csv(combined_metrics_file)
                combined_df = pd.concat([combined_df, pd.DataFrame([epoch_data])], ignore_index=True)
            else:
                combined_df = pd.DataFrame([epoch_data])
            combined_df.to_csv(combined_metrics_file, index=False)
            
        except Exception as e:
            print(f"Error saving metrics: {e}")

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()

    def on_epoch_end(self, epoch, logs={}):
        # Calculate epoch duration
        epoch_duration = time.time() - self.epoch_start_time
        self.total_training_time += epoch_duration
        
        val_loss = logs.get('val_loss', float('inf'))
        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss

            self.best_epoch_metrics = {**logs, 'epoch': epoch, 'company': self.company_name}
            self.best_epoch = epoch
            self.best_val_accuracy = logs.get('val_accuracy', 0)

        # Calculate optimized accuracy for validation data
        # CRITICAL FIX: Use raw arrays instead of dataset to avoid iteration issues
        if self.val_X_array is not None and self.val_y_array is not None:
            # Use stored arrays directly - no dataset iteration needed!
            val_predictions = self.model.predict(self.val_X_array, verbose=0)
            val_y_true = self.val_y_array
        else:
            # Fallback: use dataset (less reliable)
            val_predictions = self.model.predict(self.validation_data, verbose=0)
            val_y_true = logs.get('val_accuracy', 0.5)  # Can't compute threshold optimization
        
        # Find optimal threshold for validation data
        best_val_threshold = 0.5
        best_val_accuracy = 0.0
        for thr in np.linspace(0.01, 0.99, 50):
            val_y_pred = (val_predictions >= thr).astype(int)
            if len(np.unique(val_y_pred)) >= 2:
                val_acc = np.mean(val_y_pred.ravel() == val_y_true.ravel())
                if val_acc > best_val_accuracy:
                    best_val_accuracy = val_acc
                    best_val_threshold = thr

        metrics_update_data = {
            'accuracy': float(logs.get('accuracy', 0.0)),
            'auc': float(logs.get('auc', 0.0)),
            'loss': float(logs.get('loss', 0.0)),

            'val_accuracy': float(logs.get('val_accuracy', 0.0)),
            'val_auc': float(logs.get('val_auc', 0.0)),
            'val_loss': float(logs.get('val_loss', 0.0)),
            'val_accuracy_optimized': float(best_val_accuracy),
            'val_optimal_threshold': float(best_val_threshold),

            'learning_rate': self.chromosome["learning_rate"],
            'batch_size': self.chromosome["batch_size"],
            'epoch_duration(seconds)': epoch_duration,
        }
        
        del val_predictions, val_y_true
        
        if self.test_on_testdata:

            test_metrics = self.model.evaluate(self.test_dataset, verbose=0) 
            
            # Calculate optimized accuracy for test data
            # CRITICAL FIX: Use raw arrays instead of dataset to avoid iteration issues
            if self.test_X_array is not None and self.test_y_array is not None:
                # Use stored arrays directly - no dataset iteration needed!
                test_predictions = self.model.predict(self.test_X_array, verbose=0)
                test_y_true = self.test_y_array
            else:
                # Fallback: use dataset (less reliable)
                test_predictions = self.model.predict(self.test_dataset, verbose=0)
                test_y_true = None  # Can't compute threshold optimization
            
            # Find optimal threshold for test data
            best_test_threshold = 0.5
            best_test_accuracy = 0.0
            if test_y_true is not None:
                for thr in np.linspace(0.01, 0.99, 50):
                    test_y_pred = (test_predictions >= thr).astype(int)
                    if len(np.unique(test_y_pred)) >= 2:
                        test_acc = np.mean(test_y_pred.ravel() == test_y_true.ravel())
                        if test_acc > best_test_accuracy:
                            best_test_accuracy = test_acc
                            best_test_threshold = thr
            
            metrics_update_data.update({
                'test_loss': float(test_metrics[0]) if len(test_metrics) > 0 else 0.0,
                'test_accuracy': float(test_metrics[1]) if len(test_metrics) > 1 else 0.0,
                'test_auc': float(test_metrics[2]) if len(test_metrics) > 2 else 0.0,
                'test_accuracy_optimized': float(best_test_accuracy),
                'test_optimal_threshold': float(best_test_threshold),
            })
            del test_metrics, test_predictions, test_y_true

        logs.update(metrics_update_data)
        
        final_log_entry = {
            **logs, 
            'gru_units': str(self.chromosome["gru_units"]), 
            'epoch': epoch,
            'company': self.company_name,
        }

        # Store all metrics for this epoch
        self.logs.append(final_log_entry)
        
        # Save metrics after each epoch. final_log_entry'yi kullanıyoruz.
        self.save_metrics(epoch, final_log_entry)
    def on_train_end(self, logs=None):
        # Save chromosome parameters at the end of training
        params_path = os.path.join(
            self.model_dir,
            'chromosome_params.json'
        )
        
        # Convert date objects to strings for JSON serialization
        if self.unique_days:
            serializable_dates = [date.isoformat() for date in self.unique_days]
        else:
            serializable_dates = []

        # Load existing params if they exist
        existing_params = {}
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                existing_params = json.load(f)
        
        # Create new chromosome info
        chromosome_info = {
            'chromosome_id': self.chromosome["model_id"],
            'optimizer': self.chromosome["optimizer"],
            'batch_size': self.chromosome["batch_size"],
            'learning_rate': self.chromosome["learning_rate"],
            'num_gru_layers': self.chromosome["num_gru_layers"],
            'gru_units': str(self.chromosome["gru_units"]),
            f'best_epoch{self.order}': self.best_epoch,
            f'best_val_accuracy{self.order}': float(self.best_val_accuracy),
            f'company{self.order}': self.company_name,
            f'company{self.order}_date': serializable_dates,  # Use the serializable dates list
            f'total_training_time{self.order}': self.total_training_time,
            'selected_features': self.selected_features
        }
        
        # Merge with existing params, preserving previous company information
        chromosome_info.update(existing_params)
        
        
        with open(params_path, 'w') as f:
            json.dump(chromosome_info, f, indent=4)
        del chromosome_info
    def get_logs_df(self):
        return pd.DataFrame(self.logs)
    
    def get_best_epoch_metrics(self):
        return self.best_epoch_metrics


def train_and_save_model(model= None, company_name = None, model_id = None, date= '', epochs=random_chromosome['number_of_epochs'], patience=random_chromosome['patience'], selected_features = random_chromosome['selected_features'], 
                         scaling_function = random_chromosome['scaling_function'], unique_days = None, order = 1, test = random_chromosome['test_on_testdata']):
    chromosome = random_chromosome
    i = order
    if model_id is None:
        model_id = chromosome['model_id']
    #loading the data
    X_test, y_test, X_train, y_train, X_val, y_val, current_unique_days, g_eta, g_sigma = load_data(company_name,day = date, test = test )
    X_train_seq, y_train_seq,  selected_features    = prepare_data(X_train, y_train,  time_steps=chromosome["time_steps"], selected_features= selected_features, 
                                                                                                  scaling= scaling_function)
    X_val_seq, y_val_seq, selected_features = prepare_data(X_val, y_val, time_steps=chromosome["time_steps"], selected_features= selected_features,
                                                                                        scaling= scaling_function)
    if test:
        X_test_seq, y_test_seq, selected_features = prepare_data(X_test, y_test, time_steps=chromosome["time_steps"], selected_features=selected_features, scaling=scaling_function)
        test_dataset = tf.data.Dataset.from_tensor_slices((X_test_seq, y_test_seq))
        # Cache test dataset to avoid iteration issues
        test_dataset = test_dataset.cache()\
                                   .batch(chromosome["batch_size"])\
                                   .prefetch(tf.data.experimental.AUTOTUNE)
        # DON'T delete X_test_seq, y_test_seq yet - we need them for callback!
    else:
        test_dataset = None
        X_test_seq = None
        y_test_seq = None
    del X_test, y_test, X_val, y_val,  X_train, y_train

    # Create datasets for company
    # Diagnostic: print class balance to help detect severe imbalance
    try:
        unique, counts = np.unique(y_train_seq, return_counts=True)
        class_dist = dict(zip(unique.tolist(), counts.tolist()))
        print(f"Class distribution (train): {class_dist}")
    except Exception:
        print("Could not compute class distribution")

    # CRITICAL FIX: Add shuffle, cache, and proper batching to avoid data iteration issues
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train_seq, y_train_seq))
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val_seq, y_val_seq))
    
    # Shuffle and cache training data, but DON'T shuffle validation
    train_dataset = train_dataset.shuffle(buffer_size=min(10000, len(X_train_seq)), reshuffle_each_iteration=True)\
                                 .batch(chromosome["batch_size"])\
                                 .prefetch(tf.data.experimental.AUTOTUNE)
    
    # Cache validation dataset to avoid iteration issues
    val_dataset = val_dataset.cache()\
                            .batch(chromosome["batch_size"])\
                            .prefetch(tf.data.experimental.AUTOTUNE)
    company_name = date + '_' + company_name
    if model is None:
        model, chromosome, current_model_dir, model_id = create_model(random_chromosome, X_train_seq, y_train_seq)
        metrics_callback = MetricsCallback(
            company_name, unique_days=current_unique_days, model_dir=current_model_dir, chromosome=chromosome,
            selected_features=selected_features, order=i, scaling=scaling_function, 
            test_on_testdata=test, test_data=test_dataset, validation_data=val_dataset,
            val_X_array=X_val_seq, val_y_array=y_val_seq,
            test_X_array=X_test_seq if test else None, test_y_array=y_test_seq if test else None
        )
    else:
        current_model_dir = os.path.join(output_dir, model_id)
        os.makedirs(current_model_dir, exist_ok=True)

        metrics_callback = MetricsCallback(
            company_name, unique_days=current_unique_days, model_dir=current_model_dir, chromosome=chromosome, 
            selected_features=selected_features, order=i, 
            test_on_testdata=test, test_data=test_dataset, validation_data=val_dataset,
            val_X_array=X_val_seq, val_y_array=y_val_seq,
            test_X_array=X_test_seq if test else None, test_y_array=y_test_seq if test else None
        )
    # Keep sequences for class weight computation; delete later after fit
    checkpoint_path = os.path.join(current_model_dir, f'{datetime.now().strftime("%Y%m%d%H%M")}_model_{company_name}_{model_id}.h5')
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor='val_auc',       # 'val_loss' -> 'val_auc'
        save_best_only=True,
        save_weights_only=False,
        mode='max',              # min -> max
        verbose=1
    )

    
    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_auc',       # 'val_loss' -> 'val_auc'
        patience=20,
        restore_best_weights=True,
        mode='max',
        verbose=1
    )
    
    # Learning rate reduction callback
    reduce_lr = ReduceLROnPlateau(
        monitor='val_auc',       # 'val_loss' -> 'val_auc'
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        mode='max',
        verbose=1
    )
    
    # Compute class weights for imbalanced data
    from sklearn.utils.class_weight import compute_class_weight
    y_train_classes = np.unique(y_train_seq)
    class_weights = compute_class_weight('balanced', classes=y_train_classes, y=y_train_seq.ravel())
    class_weight_dict = {i: class_weights[i] for i in range(len(class_weights))}
    
    # Train the model
    # If focal loss is requested, compile the model with focal loss
    if chromosome.get('loss', 'binary_crossentropy') == 'focal':
        def focal_loss(gamma=3., alpha=.25):
            def focal_loss_fixed(y_true, y_pred):
                y_true = tf.cast(y_true, tf.float32)
                bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
                p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
                alpha_factor = y_true * alpha + (1 - y_true) * (1 - alpha)
                modulating_factor = tf.pow((1.0 - p_t), gamma)
                return tf.reduce_mean(alpha_factor * modulating_factor * bce)
            return focal_loss_fixed

        model.compile(optimizer=model.optimizer, loss=focal_loss(), metrics=[tf.keras.metrics.BinaryAccuracy(name='accuracy'), tf.keras.metrics.AUC(name='auc')])

    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=val_dataset,
        class_weight=class_weight_dict,
        callbacks=[
            metrics_callback,
            checkpoint_callback,
            early_stopping,
            reduce_lr,
        ],
        verbose=2
    )
    print("\n--- Eşik Optimizasyonu ve Sonuç Analizi ---")
    
    # 1. Sınıf Dağılımını Kontrol Et
    # y_train_seq tek boyutlu hale getirilmeli
    y_train_flat = y_train_seq.ravel() 
    unique, counts = np.unique(y_train_flat, return_counts=True)
    total_samples = len(y_train_flat)
    class_dist = {f"Class {int(u)}": f"{c} ({c/total_samples:.2%})" for u, c in zip(unique, counts)}
    print(f"Eğitim Verisi Sınıf Dağılımı: {class_dist}")

    # 2. Tahminleri Al
    # X_val_seq ve y_val_seq zaten numpy dizileridir
    preds = model.predict(X_val_seq).ravel() 
    print(f"Doğrulama ROC AUC: {roc_auc_score(y_val_seq.ravel(), preds):.4f}")

    # 3. Optimum Eşik Arama (F1 Skoru için)
    best = {'thr': 0.5, 'f1': 0.0, 'balanced_acc': 0.0}
    
    # Sınıf dengesizliği varsa 0.01'den 0.99'a 99 adım yeterli olmayabilir. 
    # Daha fazla adım (örneğin 200) kullanın veya prc_threshold'u deneyin.
    for thr in np.linspace(0.01, 0.99, 200): 
        yhat = (preds >= thr).astype(int)
        
        # Sadece 2 sınıf olduğundan emin ol (f1_score'un hatasız çalışması için)
        if len(np.unique(yhat)) < 2:
             continue 

        # zero_division=0 ile uyarıları engelle
        f1 = f1_score(y_val_seq.ravel(), yhat, zero_division=0) 
        bal_acc = balanced_accuracy_score(y_val_seq.ravel(), yhat)
        
        if f1 > best['f1']:
            best = {'thr': thr, 'f1': f1, 'balanced_acc': bal_acc}

    # En iyi eşikle metrikleri tekrar hesapla
    yhat_best = (preds >= best['thr']).astype(int)
    cm = confusion_matrix(y_val_seq.ravel(), yhat_best)

    print(f"\nOptimum Eşik Değeri (F1'e göre): {best['thr']:.4f}")
    print(f"Bu Eşik ile F1 Skoru: {best['f1']:.4f}")
    print(f"Bu Eşik ile Dengeli Doğruluk (Balanced Accuracy): {best['balanced_acc']:.4f}")
    print(f"Karmaşıklık Matrisi (Confusion Matrix): \n{cm}")
    
    # Belleği Temizle
    del  X_train_seq, y_train_seq, train_dataset, val_dataset, X_val_seq, y_val_seq
    if test:
        del X_test_seq, y_test_seq
    return  checkpoint_path,  current_model_dir, selected_features


def run_lightgbm_baseline(company, time_steps=None, selected_features=None, scaling_function=None, use_lightgbm=True):
    """Run a quick LightGBM (or LogisticRegression fallback) baseline over aggregated window features.

    Aggregation: mean, std, min, max, last value per feature over the time window.
    Returns a dict with train/val AUC and the trained model object.
    """
    # Lazy imports so file-level import list is unchanged if user doesn't call this
    try:
        if use_lightgbm:
            import lightgbm as lgb
            have_lgb = True
        else:
            have_lgb = False
    except Exception:
        have_lgb = False

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    # Use chromosome defaults when None
    if time_steps is None:
        time_steps = random_chromosome.get('time_steps', 30)
    if selected_features is None:
        selected_features = random_chromosome.get('selected_features', [])
    if scaling_function is None:
        scaling_function = random_chromosome.get('scaling_function', 'updated_sigmoid')

    # Load dataset using existing helper
    X_test, y_test, X_train, y_train, X_val, y_val, _, _, _ = load_data(company, day='', test=False)

    # Prepare sequences
    X_train_seq, y_train_seq, _ = prepare_data(X_train, y_train, time_steps=time_steps, selected_features=selected_features, scaling=scaling_function)
    X_val_seq, y_val_seq, _ = prepare_data(X_val, y_val, time_steps=time_steps, selected_features=selected_features, scaling=scaling_function)

    # Guard
    if X_train_seq.size == 0 or X_val_seq.size == 0:
        print("Baseline: empty train/val sequences — aborting baseline.")
        return {'train_auc': None, 'val_auc': None, 'model': None}

    # Aggregation helper
    def _aggregate(seqs):
        # seqs: (N, T, F)
        mean = seqs.mean(axis=1)
        std = seqs.std(axis=1)
        mn = seqs.min(axis=1)
        mx = seqs.max(axis=1)
        last = seqs[:, -1, :]
        return np.concatenate([mean, std, mn, mx, last], axis=1)

    Xtr = _aggregate(X_train_seq)
    Xv = _aggregate(X_val_seq)

    print(f"Baseline aggregation shapes: train {Xtr.shape}, val {Xv.shape}")

    # Flatten labels
    ytr = y_train_seq.ravel()
    yv = y_val_seq.ravel()

    model = None
    if have_lgb:
        dtrain = lgb.Dataset(Xtr, label=ytr)
        dval = lgb.Dataset(Xv, label=yv, reference=dtrain)
        params = {'objective':'binary', 'metric':'auc', 'verbosity':-1, 'boosting_type':'gbdt', 'seed':42}
        try:
            model = lgb.train(params, dtrain, num_boost_round=200, valid_sets=[dval], early_stopping_rounds=20, verbose_eval=False)
            train_probs = model.predict(Xtr)
            val_probs = model.predict(Xv)
        except Exception as e:
            print(f"LightGBM training failed: {e}. Falling back to LogisticRegression.")
            have_lgb = False

    if not have_lgb:
        clf = LogisticRegression(max_iter=500, class_weight='balanced', solver='lbfgs')
        clf.fit(Xtr, ytr)
        model = clf
        train_probs = clf.predict_proba(Xtr)[:, 1]
        val_probs = clf.predict_proba(Xv)[:, 1]

    # Compute AUCs
    try:
        train_auc = roc_auc_score(ytr, train_probs)
    except Exception:
        train_auc = None
    try:
        val_auc = roc_auc_score(yv, val_probs)
    except Exception:
        val_auc = None

    print(f"Baseline results — Train AUC: {train_auc}, Val AUC: {val_auc}")
    return {'train_auc': train_auc, 'val_auc': val_auc, 'model': model}



def find_and_filter_features(companies, input_folder, selected_features=None, chunk_size=50000):
    """
    Find common features across all companies and filter out problematic ones
    by analyzing the ENTIRE dataset, not just a sample.
    """
    print("Finding and filtering features across all companies...")
    common_features = None
    problematic_features = set()
    nan_threshold = 0.1  # 10% of values are NaN
    inf_threshold = 0.02  # 2% of values are inf
    high_nan_threshold = 0.9  # 90% threshold for removal (matching prepare_data logic)
    
    # Determine the correct folder path for feature finding
    if specific_company_folder and os.path.exists(os.path.join(input_folder, specific_company_folder)):
        feature_folder = os.path.join(input_folder, specific_company_folder)
    else:
        feature_folder = input_folder
    
    # First pass: Find common features across all companies
    for company in companies:
        print(f"Finding features for {company}...")
        try:
            # Determine the correct file path
            if specific_company_folder and os.path.exists(os.path.join(input_folder, specific_company_folder)):
                x_file_path = os.path.join(feature_folder, f'X_{company}.csv')
            else:
                x_file_path = os.path.join(feature_folder, f'X_{company}.csv')
            
            # Just check the header to get column names
            first_chunk = next(pd.read_csv(x_file_path, nrows=1, chunksize=1))
            company_features = set(first_chunk.columns)
            
            # Update the common features set
            if common_features is None:
                common_features = company_features
            else:
                common_features = common_features.intersection(company_features)
                
        except Exception as e:
            print(f"Warning: Could not read columns for {company}: {e}")
    
    if common_features is None:
        print("❌ ERROR: Could not find any common features!")
        return []
    
    # Convert to list for consistent ordering
    common_features_list = list(common_features)
    print(f"Found {len(common_features_list)} common features across all companies")
    
    # Second pass: Process FULL datasets to check for NaN and infinity values
    for company in companies:
        print(f"Analyzing FULL dataset for {company}...")
        
        # Initialize counters for each column
        nan_counts = {col: 0 for col in common_features_list}
        inf_counts = {col: 0 for col in common_features_list}
        total_rows = 0
        
        # Process the entire file in chunks
        try:
            # Determine the correct file path for chunk processing
            if specific_company_folder and os.path.exists(os.path.join(input_folder, specific_company_folder)):
                x_file_path = os.path.join(feature_folder, f'X_{company}.csv')
            else:
                x_file_path = os.path.join(feature_folder, f'X_{company}.csv')
                
            chunk_reader = pd.read_csv(
                x_file_path,
                usecols=common_features_list,  # Only load common features
                chunksize=chunk_size
            )
            
            for i, chunk in enumerate(chunk_reader):
                # Convert to numeric types
                chunk = make_numeric_columns(chunk)
                chunk_size = len(chunk)
                total_rows += chunk_size
                
                # Count NaN values for each column
                for col in common_features_list:
                    nan_counts[col] += chunk[col].isna().sum()
                    
                    # Count infinity values for numeric columns
                    if pd.api.types.is_numeric_dtype(chunk[col]):
                        inf_counts[col] += np.isinf(chunk[col]).sum()
                
                # Print progress indicator for large files
                if (i+1) % 10 == 0:
                    print(f"  Processed {total_rows} rows so far...")
            
            # Calculate percentages based on total rows
            print(f"  Finished processing {total_rows} rows for {company}")
            
            # Mark problematic features based on full dataset analysis
            for col in common_features_list:
                nan_pct = nan_counts[col] / total_rows if total_rows > 0 else 0
                inf_pct = inf_counts[col] / total_rows if total_rows > 0 else 0
                
                # Features with >90% NaNs should be removed entirely
                if nan_pct > high_nan_threshold:
                    problematic_features.add(col)
                    print(f"  🛑 Feature '{col}' will be removed: {nan_pct:.2%} NaN values")
                
                # Features with moderate NaN or infinity values are flagged
                elif nan_pct > nan_threshold or inf_pct > inf_threshold:
                    problematic_features.add(col)
                    print(f"  ⚠️ Feature '{col}' marked as problematic: NaN={nan_pct:.2%}, Inf={inf_pct:.2%}")
                
        except Exception as e:
            print(f"Warning: Error processing {company}: {e}")
    
    # Remove problematic features from common features
    clean_features = [f for f in common_features_list if f not in problematic_features]
    print(f"Identified {len(problematic_features)} problematic features")
    print(f"Remaining {len(clean_features)} clean common features")
    
    # Filter by selected features if provided
    if selected_features and len(selected_features) > 0:
        final_features = [f for f in selected_features if f in clean_features]
        # If nothing remains after filtering, or too few features survive, fall back
        if not final_features:
            print("⚠️ WARNING: No selected features remain after filtering!")
            print("Using top 100 clean features instead")
            final_features = clean_features[:100]  # Use first 100 clean features as fallback
        elif len(final_features) < 10:
            # If a very small number of selected features remain, it's usually too few for models.
            print(f"⚠️ WARNING: Only {len(final_features)} selected features remain after filtering. Falling back to top 100 clean features.")
            final_features = clean_features[:100]
        print(f"Selected {len(final_features)} features that match user preferences")
    else:
        final_features = clean_features
        print("No specific features requested, using all clean common features")
    
    return final_features


def long_transfer_learning():
    filtered_features = find_and_filter_features(
        companies=companies,
        input_folder=input_folder,
        selected_features=random_chromosome['selected_features']
    )
    
    # Update the chromosome with these filtered features
    random_chromosome['selected_features'] = filtered_features
    print(f"Using {len(filtered_features)} features for training")

    # Ensure variables are defined even if training doesn't create a model
    best_model_path = None
    final_model_path = None
    
    # Set number of transfer learning rounds to 4
    num_rounds = 4
    print(f"\n🚀 Starting {num_rounds}-round transfer learning with {len(companies)} banks")
    print(f"📊 Training parameters: {random_chromosome['number_of_epochs']} epochs, patience={random_chromosome['patience']}")
    
    for round_num in range(num_rounds):
        print(f"\n🔄 === ROUND {round_num + 1}/{num_rounds} ===")
        
        for day in random_chromosome['days']:   
            for company_idx, company in enumerate(companies):
                print(f"\n🏦 Training Round {round_num + 1}, Bank {company_idx + 1}/{len(companies)}: {company}")
                
                if best_model_path is None:
                    # First training - create new model
                    print(f"🆕 Creating new model for {company}")
                    best_model_path, model_dir, selected_features = train_and_save_model(
                        company_name=company, 
                        order=round_num, 
                        date=day, 
                        selected_features=filtered_features
                    )
                else:
                    # Transfer learning - load previous model and continue training
                    print(f"🔄 Transfer learning: Loading model from {best_model_path}")
                    base_model = tf.keras.models.load_model(best_model_path)
                    weights = base_model.get_weights()
                    
                    # Create new model with same architecture but fresh optimizer
                    X_test, y_test, X_train, y_train, X_val, y_val, _, _, _ = load_data(
                        company, day=day, test=random_chromosome['test_on_testdata']
                    )
                    X_train_seq, _, _ = prepare_data(
                        X_train, y_train, selected_features=filtered_features
                    )
                    
                    # Create fresh model with same architecture
                    new_model, _, _, _ = create_model(
                        random_chromosome, 
                        X_train_seq=X_train_seq, 
                        y_train_seq=None
                    )
                    
                    # Transfer weights
                    new_model.set_weights(weights)
                    del base_model, weights
                    
                    # Continue training with the new model
                    best_model_path, model_dir, selected_features = train_and_save_model(
                        model=new_model,
                        company_name=company,
                        model_id=random_chromosome["model_id"],
                        selected_features=filtered_features,
                        order=round_num, 
                        date=day
                    )
                    del new_model

    # At the end of all training, save the final model with a standard name
    print(f"\n💾 Saving final model after {num_rounds} rounds of transfer learning...")
    final_model = tf.keras.models.load_model(
        best_model_path,
        custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)} 
    )
    final_model_path = os.path.join(model_dir, f"final_model_{random_chromosome['model_id']}.h5")
    final_model.save(final_model_path)
    print(f"✅ Final model saved to: {final_model_path}")
    
    # Optionally, delete intermediate models to save space
    if os.path.exists(final_model_path):
        print("🧹 Cleaning up intermediate model files...")
        # Find all .h5 files in the model directory except the final one
        for file in os.listdir(model_dir):
            if file.endswith('.h5') and file != f"final_model_{random_chromosome['model_id']}.h5":
                try:
                    os.remove(os.path.join(model_dir, file))
                    print(f"🗑️ Removed intermediate model: {file}")
                except Exception as e:
                    print(f"⚠️ Could not remove {file}: {e}")
    
    print(f"\n🎉 Transfer learning completed successfully!")
    print(f"📈 Total rounds: {num_rounds}")
    print(f"🏦 Banks trained: {len(companies)}")
    print(f"📊 Features used: {len(filtered_features)}")
    
    return final_model_path    
def transfer_learning():
    i = 0
    num_companies = len(companies)
    num_of_returns = 3 
    n = num_of_returns*num_companies
    for i in range(0,num_of_returns):

        if i == 0:
            company = companies[0]
            print(f"\nStarting training with {company} data...")
            best_model_path, model_dir, selected_features = train_and_save_model( company_name = company, order = i+1)
        elif i < 12 :
            k = (i) % num_companies
            company = companies[k]
            print(f"\nStarting training with {company} data...")
            model = tf.keras.models.load_model(best_model_path)
            chromosome = random_chromosome
            best_model_path,model_dir, selected_features  = train_and_save_model(
                                                            model=model,
                                                            company_name=company,
                                                            model_id=chromosome["model_id"],
                                                            selected_features=selected_features,
                                                            order = i+1)
            del model      
def transfer_from_banking_to_industrial(pretrained_model_path, num_rounds=4):
    """
    Bankacılık verileri ile eğitilmiş model ağırlıklarını kullanarak 
    Sanayi verileri üzerinde eğitime devam eder.
    
    Parameters:
    -----------
    pretrained_model_path : str
        Bankacılık verileri ile eğitilmiş model dosyasının yolu
        Örnek: 'output/model_20251029_172521/final_model_model_20251029_172521.h5'
    num_rounds : int
        Transfer learning için kaç round eğitim yapılacağı (default: 4)
    """
    # Sanayi verilerine geçiş yap
    global input_folder, companies
    original_input_folder = input_folder
    input_folder = 'Merged/all_days/Sanayi'
    
    # Sanayi şirketlerini keşfet
    discovered_companies = set()
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            m = re.match(r'^(?:\d{8}_)?X_(?P<company>[A-Za-z0-9_-]+)\.csv$', file)
            if m:
                discovered_companies.add(m.group('company'))
    
    companies = sorted(discovered_companies)
    print(f"📊 Sanayi şirketleri keşfedildi: {companies}")
    
    # Önceden eğitilmiş modeli yükle
    if not os.path.exists(pretrained_model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {pretrained_model_path}")
    
    print(f"\n🔄 Bankacılık modeli yükleniyor: {pretrained_model_path}")
    try:
        base_model = tf.keras.models.load_model(
            pretrained_model_path,
            custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)}
        )
        print("✅ Model başarıyla yüklendi")
    except Exception as e:
        # Eğer custom_objects olmadan yüklenemezse, tekrar dene
        try:
            base_model = tf.keras.models.load_model(pretrained_model_path)
            print("✅ Model başarıyla yüklendi (custom_objects olmadan)")
        except Exception as e2:
            raise Exception(f"Model yüklenemedi: {e2}")
    
    # Model ağırlıklarını al
    pretrained_weights = base_model.get_weights()
    print(f"📦 Model ağırlıkları alındı: {len(pretrained_weights)} katman")
    
    # Model yapılandırmasını al (eğer chromosome_params.json varsa)
    model_dir_name = os.path.basename(os.path.dirname(pretrained_model_path))
    params_file = os.path.join(output_dir, model_dir_name, 'chromosome_params.json')
    
    if os.path.exists(params_file):
        with open(params_file, 'r') as f:
            pretrained_params = json.load(f)
        # Önceden eğitilmiş modelin özelliklerini kullan
        if 'selected_features' in pretrained_params:
            random_chromosome['selected_features'] = pretrained_params['selected_features']
            print(f"📋 Önceden eğitilmiş modelden {len(pretrained_params['selected_features'])} özellik alındı")
    
    # Özellikleri filtrele
    filtered_features = find_and_filter_features(
        companies=companies,
        input_folder=input_folder,
        selected_features=random_chromosome['selected_features']
    )
    
    # Update the chromosome with these filtered features
    random_chromosome['selected_features'] = filtered_features
    print(f"✅ {len(filtered_features)} özellik ile eğitime başlanıyor")
    
    # Yeni model ID oluştur
    random_chromosome['model_id'] = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"🆕 Yeni model ID: {random_chromosome['model_id']}")
    
    best_model_path = None
    final_model_path = None
    
    print(f"\n🚀 {num_rounds} round transfer learning başlatılıyor")
    print(f"📊 Eğitim parametreleri: {random_chromosome['number_of_epochs']} epoch, patience={random_chromosome['patience']}")
    
    for round_num in range(num_rounds):
        print(f"\n🔄 === ROUND {round_num + 1}/{num_rounds} ===")
        
        for day in random_chromosome['days']:
            for company_idx, company in enumerate(companies):
                print(f"\n🏭 Eğitim Round {round_num + 1}, Sanayi Şirketi {company_idx + 1}/{len(companies)}: {company}")
                
                # Veriyi yükle
                X_test, y_test, X_train, y_train, X_val, y_val, _, _, _ = load_data(
                    company, day=day, test=random_chromosome['test_on_testdata']
                )
                
                # Veriyi hazırla
                X_train_seq, y_train_seq, _ = prepare_data(
                    X_train, y_train, 
                    time_steps=random_chromosome["time_steps"], 
                    selected_features=filtered_features,
                    scaling=random_chromosome['scaling_function']
                )
                
                # Validation ve test verilerini de hazırla
                X_val_seq, y_val_seq, _ = prepare_data(
                    X_val, y_val,
                    time_steps=random_chromosome["time_steps"],
                    selected_features=filtered_features,
                    scaling=random_chromosome['scaling_function']
                )
                
                if best_model_path is None:
                    # İlk eğitim - önceden eğitilmiş ağırlıkları kullan
                    print(f"🔄 Transfer learning: Önceden eğitilmiş ağırlıklar kullanılıyor")
                    
                    # Yeni model oluştur (aynı mimari)
                    new_model, _, _, _ = create_model(
                        random_chromosome,
                        X_train_seq=X_train_seq,
                        y_train_seq=y_train_seq
                    )
                    
                    # Ağırlıkları transfer et
                    try:
                        new_model.set_weights(pretrained_weights)
                        print("✅ Ağırlıklar başarıyla transfer edildi")
                    except Exception as e:
                        print(f"⚠️ Uyarı: Ağırlık transferi sırasında hata: {e}")
                        print("⚠️ Model sıfırdan başlatılıyor...")
                        # Ağırlık uyumsuzluğu varsa, modeli sıfırdan başlat
                    
                    # Eğitime devam et
                    best_model_path, model_dir, selected_features = train_and_save_model(
                        model=new_model,
                        company_name=company,
                        model_id=random_chromosome["model_id"],
                        selected_features=filtered_features,
                        order=round_num,
                        date=day
                    )
                    del new_model
                else:
                    # Sonraki eğitimler - önceki modelden devam et
                    print(f"🔄 Transfer learning: Önceki modelden yükleniyor: {best_model_path}")
                    base_model = tf.keras.models.load_model(
                        best_model_path,
                        custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)}
                    )
                    weights = base_model.get_weights()
                    
                    # Yeni model oluştur (aynı mimari)
                    new_model, _, _, _ = create_model(
                        random_chromosome,
                        X_train_seq=X_train_seq,
                        y_train_seq=y_train_seq
                    )
                    
                    # Ağırlıkları transfer et
                    try:
                        new_model.set_weights(weights)
                        print("✅ Ağırlıklar başarıyla transfer edildi")
                    except Exception as e:
                        print(f"⚠️ Uyarı: Ağırlık transferi sırasında hata: {e}")
                        print("⚠️ Önceki model ağırlıkları kullanılamadı, model sıfırdan başlatılıyor...")
                    
                    del base_model, weights
                    
                    # Eğitime devam et
                    best_model_path, model_dir, selected_features = train_and_save_model(
                        model=new_model,
                        company_name=company,
                        model_id=random_chromosome["model_id"],
                        selected_features=filtered_features,
                        order=round_num,
                        date=day
                    )
                    del new_model
                
                # Belleği temizle
                del X_test, y_test, X_train, y_train, X_val, y_val, X_train_seq, y_train_seq, X_val_seq, y_val_seq
    
    # Final modeli kaydet
    print(f"\n💾 Transfer learning tamamlandı, final model kaydediliyor...")
    final_model = tf.keras.models.load_model(
        best_model_path,
        custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)}
    )
    final_model_path = os.path.join(model_dir, f"final_model_{random_chromosome['model_id']}.h5")
    final_model.save(final_model_path)
    print(f"✅ Final model kaydedildi: {final_model_path}")
    
    print(f"\n🎉 Transfer learning başarıyla tamamlandı!")
    print(f"📈 Toplam round: {num_rounds}")
    print(f"🏭 Sanayi şirketleri: {len(companies)}")
    print(f"📊 Kullanılan özellikler: {len(filtered_features)}")
    print(f"💾 Final model: {final_model_path}")
    
    # input_folder'ı geri yükle
    input_folder = original_input_folder
    
    return final_model_path


def transfer_learning_to_sector(pretrained_model_path, target_sector='Hizmet', num_rounds=4):
    """
    Önceden eğitilmiş model ağırlıklarını kullanarak belirtilen sektör verileri 
    üzerinde eğitime devam eder.
    
    Parameters:
    -----------
    pretrained_model_path : str
        Önceden eğitilmiş model dosyasının yolu
        Örnek: 'output/model_20251104_121610/final_model_model_20251104_121610.h5'
    target_sector : str
        Hedef sektör: 'Bankacılık', 'Sanayi', veya 'Hizmet' (default: 'Hizmet')
    num_rounds : int
        Transfer learning için kaç round eğitim yapılacağı (default: 4)
    """
    # Sektör klasör eşleştirmesi
    sector_folders = {
        'Bankacılık': 'Merged/all_days/Bankacılık',
        'Sanayi': 'Merged/all_days/Sanayi',
        'Hizmet': 'Merged/all_days/Hizmet'
    }
    
    if target_sector not in sector_folders:
        raise ValueError(f"Geçersiz sektör: {target_sector}. Geçerli sektörler: {list(sector_folders.keys())}")
    
    target_folder = sector_folders[target_sector]
    
    # Hedef sektör verilerine geçiş yap
    global input_folder, companies
    original_input_folder = input_folder
    input_folder = target_folder
    
    # Hedef sektör şirketlerini keşfet
    discovered_companies = set()
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            m = re.match(r'^(?:\d{8}_)?X_(?P<company>[A-Za-z0-9_-]+)\.csv$', file)
            if m:
                discovered_companies.add(m.group('company'))
    
    companies = sorted(discovered_companies)
    print(f"📊 {target_sector} şirketleri keşfedildi: {companies}")
    
    # Önceden eğitilmiş modeli yükle
    if not os.path.exists(pretrained_model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {pretrained_model_path}")
    
    print(f"\n🔄 Önceden eğitilmiş model yükleniyor: {pretrained_model_path}")
    try:
        base_model = tf.keras.models.load_model(
            pretrained_model_path,
            custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)}
        )
        print("✅ Model başarıyla yüklendi")
    except Exception as e:
        # Eğer custom_objects olmadan yüklenemezse, tekrar dene
        try:
            base_model = tf.keras.models.load_model(pretrained_model_path)
            print("✅ Model başarıyla yüklendi (custom_objects olmadan)")
        except Exception as e2:
            raise Exception(f"Model yüklenemedi: {e2}")
    
    # Model ağırlıklarını al
    pretrained_weights = base_model.get_weights()
    print(f"📦 Model ağırlıkları alındı: {len(pretrained_weights)} katman")
    
    # Model yapılandırmasını al (eğer chromosome_params.json varsa)
    model_dir_name = os.path.basename(os.path.dirname(pretrained_model_path))
    params_file = os.path.join(output_dir, model_dir_name, 'chromosome_params.json')
    
    pretrained_features = None
    if os.path.exists(params_file):
        with open(params_file, 'r') as f:
            pretrained_params = json.load(f)
        # Önceden eğitilmiş modelin özelliklerini kullan
        if 'selected_features' in pretrained_params:
            pretrained_features = pretrained_params['selected_features']
            print(f"📋 Önceden eğitilmiş modelden {len(pretrained_features)} özellik alındı")
    
    # Özellikleri filtrele - ancak önceden eğitilmiş modelin özelliklerini koru
    if pretrained_features:
        # Önceden eğitilmiş modelin özelliklerini kullan, sadece mevcut olmayanları filtrele
        filtered_features = find_and_filter_features(
            companies=companies,
            input_folder=input_folder,
            selected_features=pretrained_features
        )
        
        # Eğer özellik sayısı farklıysa, önceden eğitilmiş modelin özelliklerini öncelikle kullan
        if len(filtered_features) != len(pretrained_features):
            print(f"⚠️ Uyarı: Özellik sayısı uyumsuz! Önceden eğitilmiş: {len(pretrained_features)}, Filtrelenmiş: {len(filtered_features)}")
            print(f"📌 Önceden eğitilmiş modelin özellik listesi kullanılacak (eksik özellikler sıfırlarla doldurulacak)")
            # Önceden eğitilmiş modelin özellik listesini kullan
            # prepare_data fonksiyonu eksik özellikleri zaten sıfırlarla dolduracak
            filtered_features = pretrained_features
    else:
        # Önceden eğitilmiş model özellikleri yoksa, normal filtreleme yap
        filtered_features = find_and_filter_features(
            companies=companies,
            input_folder=input_folder,
            selected_features=random_chromosome['selected_features']
        )
    
    del base_model  # Belleği temizle
    
    # Update the chromosome with these filtered features
    random_chromosome['selected_features'] = filtered_features
    print(f"✅ {len(filtered_features)} özellik ile eğitime başlanıyor")
    
    # Yeni model ID oluştur
    random_chromosome['model_id'] = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"🆕 Yeni model ID: {random_chromosome['model_id']}")
    
    best_model_path = None
    final_model_path = None
    
    print(f"\n🚀 {num_rounds} round transfer learning başlatılıyor")
    print(f"📊 Eğitim parametreleri: {random_chromosome['number_of_epochs']} epoch, patience={random_chromosome['patience']}")
    
    for round_num in range(num_rounds):
        print(f"\n🔄 === ROUND {round_num + 1}/{num_rounds} ===")
        
        for day in random_chromosome['days']:
            for company_idx, company in enumerate(companies):
                sector_emoji = '🏦' if target_sector == 'Bankacılık' else '🏭' if target_sector == 'Sanayi' else '🛒'
                print(f"\n{sector_emoji} Eğitim Round {round_num + 1}, {target_sector} Şirketi {company_idx + 1}/{len(companies)}: {company}")
                
                # Veriyi yükle
                X_test, y_test, X_train, y_train, X_val, y_val, _, _, _ = load_data(
                    company, day=day, test=random_chromosome['test_on_testdata']
                )
                
                # Veriyi hazırla
                X_train_seq, y_train_seq, _ = prepare_data(
                    X_train, y_train, 
                    time_steps=random_chromosome["time_steps"], 
                    selected_features=filtered_features,
                    scaling=random_chromosome['scaling_function']
                )
                
                # Validation ve test verilerini de hazırla
                X_val_seq, y_val_seq, _ = prepare_data(
                    X_val, y_val,
                    time_steps=random_chromosome["time_steps"],
                    selected_features=filtered_features,
                    scaling=random_chromosome['scaling_function']
                )
                
                if best_model_path is None:
                    # İlk eğitim - önceden eğitilmiş ağırlıkları kullan
                    print(f"🔄 Transfer learning: Önceden eğitilmiş ağırlıklar kullanılıyor")
                    
                    # Yeni model oluştur (aynı mimari)
                    new_model, _, _, _ = create_model(
                        random_chromosome,
                        X_train_seq=X_train_seq,
                        y_train_seq=y_train_seq
                    )
                    
                    # Ağırlıkları transfer et
                    try:
                        new_model.set_weights(pretrained_weights)
                        print("✅ Ağırlıklar başarıyla transfer edildi")
                    except Exception as e:
                        print(f"⚠️ Uyarı: Ağırlık transferi sırasında hata: {e}")
                        print("⚠️ Model sıfırdan başlatılıyor...")
                        # Ağırlık uyumsuzluğu varsa, modeli sıfırdan başlat
                    
                    # Eğitime devam et
                    best_model_path, model_dir, selected_features = train_and_save_model(
                        model=new_model,
                        company_name=company,
                        model_id=random_chromosome["model_id"],
                        selected_features=filtered_features,
                        order=round_num,
                        date=day
                    )
                    del new_model
                else:
                    # Sonraki eğitimler - önceki modelden devam et
                    print(f"🔄 Transfer learning: Önceki modelden yükleniyor: {best_model_path}")
                    base_model = tf.keras.models.load_model(
                        best_model_path,
                        custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)}
                    )
                    weights = base_model.get_weights()
                    
                    # Yeni model oluştur (aynı mimari)
                    new_model, _, _, _ = create_model(
                        random_chromosome,
                        X_train_seq=X_train_seq,
                        y_train_seq=y_train_seq
                    )
                    
                    # Ağırlıkları transfer et
                    try:
                        new_model.set_weights(weights)
                        print("✅ Ağırlıklar başarıyla transfer edildi")
                    except Exception as e:
                        print(f"⚠️ Uyarı: Ağırlık transferi sırasında hata: {e}")
                        print("⚠️ Önceki model ağırlıkları kullanılamadı, model sıfırdan başlatılıyor...")
                    
                    del base_model, weights
                    
                    # Eğitime devam et
                    best_model_path, model_dir, selected_features = train_and_save_model(
                        model=new_model,
                        company_name=company,
                        model_id=random_chromosome["model_id"],
                        selected_features=filtered_features,
                        order=round_num,
                        date=day
                    )
                    del new_model
                
                # Belleği temizle
                del X_test, y_test, X_train, y_train, X_val, y_val, X_train_seq, y_train_seq, X_val_seq, y_val_seq
    
    # Final modeli kaydet
    print(f"\n💾 Transfer learning tamamlandı, final model kaydediliyor...")
    final_model = tf.keras.models.load_model(
        best_model_path,
        custom_objects={'focal_loss_fixed': focal_loss(gamma=3., alpha=.25)}
    )
    final_model_path = os.path.join(model_dir, f"final_model_{random_chromosome['model_id']}.h5")
    final_model.save(final_model_path)
    print(f"✅ Final model kaydedildi: {final_model_path}")
    
    print(f"\n🎉 Transfer learning başarıyla tamamlandı!")
    print(f"📈 Toplam round: {num_rounds}")
    print(f"{'🏦' if target_sector == 'Bankacılık' else '🏭' if target_sector == 'Sanayi' else '🛒'} {target_sector} şirketleri: {len(companies)}")
    print(f"📊 Kullanılan özellikler: {len(filtered_features)}")
    print(f"💾 Final model: {final_model_path}")
    
    # input_folder'ı geri yükle
    input_folder = original_input_folder
    
    return final_model_path


if __name__ == "__main__":
    # model_20251104_121610 ağırlıklarını kullanarak Hizmet (perakendecilik) verileri ile eğitime devam et
    pretrained_model = 'output/model_20251105_222443/final_model_model_20251105_222443.h5'
    transfer_learning_to_sector(pretrained_model, target_sector='Bankacılık', num_rounds=4)
    
    # Diğer örnekler:
    # Bankacılık modelinden Sanayi'ye transfer learning:
    # transfer_learning_to_sector('output/model_20251029_172521/final_model_model_20251029_172521.h5', target_sector='Sanayi', num_rounds=4)
    
    # Veya normal transfer learning (sıfırdan başlamak için):
    # long_transfer_learning()
