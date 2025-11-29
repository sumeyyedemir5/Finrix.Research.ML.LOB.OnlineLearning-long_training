import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Input, Bidirectional, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, Callback, ReduceLROnPlateau
from tensorflow.keras.optimizers.legacy import Adam, RMSprop, SGD, Adadelta, Nadam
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
    matthews_corrcoef, balanced_accuracy_score, log_loss, brier_score_loss
)
from sklearn.utils.class_weight import compute_class_weight
import random
import json
import re
from datetime import datetime, timezone
from sklearn.preprocessing import RobustScaler
#paths = 
selected_features_path = '/Users/jeanvaljean/Desktop/Proje_Finrix/GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/selected_features.txt'
params_path = '/Users/jeanvaljean/Desktop/Proje_Finrix/GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/X_y_data/bank_stocks_20240102/column_statistics.csv'

# Load scaling parameters
params = pd.read_csv(params_path).set_index('column')

g_eta = params['median'].to_dict()
g_sigma = params['standard_deviation'].to_dict()
company1 = 'AKBNK'
company2 = 'GARAN'
company3 = 'ISCTR'
company4 = 'YKBNK'
companies = [company1, company2, company3, company4]
output_dir = '/Users/jeanvaljean/Desktop/Proje_Finrix/GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/output'
os.makedirs(output_dir, exist_ok=True)
input_folder = '/Users/jeanvaljean/Desktop/Proje_Finrix/GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/X_y_data/bank_stocks_20240102'

#parameters
random_chromosome = {    
    'model_id': f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    'gru_units': [64, 32, 32],
    'optimizer': 'sgd',  # Switch to adam which is more stable
    'learning_rate': 0.001,  # Reduced from 0.0027
    'batch_size': 128,
    'num_gru_layers': 3
}
scaling_funct = 'updated_sigmoid'
test_on_testdata = True #if true, at every epoch, prediction is made on test data and included in the metrics
number_of_epochs = 2000
patience_level = 50
num_of_returns = 3 #number of returns to first data
days = []

# Scan through files to extract unique dtime values 
for root, dirs, files in os.walk(input_folder):
    for file in files:
        # Check if file matches the pattern {yyyyddmm}_X_train_{company}.csv or similar
        #If you change the name of the files, you need to change the regex
        match = re.search(r'(\d{8})_X_train_(?:\w+).csv', file)
        if match:
            dtime = match.group(1)
            if dtime not in days:
                days.append(dtime)
days = sorted(days)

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
    
    # Load training data in chunks
    if day != '':
        day = day + '_'
    X_train_chunks = []
    y_train_chunks = []
    for chunk in pd.read_csv(os.path.join(input_folder, f'{day}X_train_{company}.csv'), chunksize=chunk_size):
        X_train_chunks.append(chunk)
    for chunk in pd.read_csv(os.path.join(input_folder, f'{day}y_train_{company}.csv'), chunksize=chunk_size):
        y_train_chunks.append(chunk)
    X_train = pd.concat(X_train_chunks)
    X_train.columns = X_train.columns.str.replace('time.csv', 'trade')
    y_train = pd.concat(y_train_chunks)
    y_train_ID = y_train['ID_trade'].values
    #y_train_ID = None
    
    y_train_timestamps = y_train['Timestamp_trade'].values
    #ACTUNG delete replace 
    # Load validation and test data (smaller datasets)
    X_val = pd.read_csv(os.path.join(input_folder, f'{day}X_val_{company}.csv'))
    y_val = pd.read_csv(os.path.join(input_folder, f'{day}y_val_{company}.csv'))
    y_val_ID = y_val['ID_trade'].values
    y_val_timestamps = y_val['Timestamp_trade'].values
    X_val.columns = X_val.columns.str.replace('time.csv', 'trade')

    # Process dates if needed
    if 'Timestamp_trade' in y_train.columns:
        y_train['Timestamp_trade'] = pd.to_datetime(y_train['Timestamp_trade'])
        dates = y_train['Timestamp_trade'].dt.date
        unique_days = sorted(dates.unique())
    else:
        unique_days = []

    # Drop unnecessary columns
    columns_to_drop = ['Timestamp_trade', 'ID_trade', 'delay', 'Price_trade', 'Volume_trade']
    columns_to_drop = [col for col in columns_to_drop if col in y_train.columns]
    
    # Clean up memory by dropping columns and converting to numpy arrays

    y_train = y_train.drop(columns=columns_to_drop).values
    y_val = y_val.drop(columns=columns_to_drop).values
    
    X_train = X_train.drop(columns=['ID_trade'])
    X_val = X_val.drop(columns=['ID_trade'])

    if test:
        X_test = pd.read_csv(os.path.join(input_folder, f'{day}X_test_{company}.csv'))
        y_test = pd.read_csv(os.path.join(input_folder, f'{day}y_test_{company}.csv'))
        y_test_timestamps = y_test['Timestamp_trade'].values
        y_test_ID = y_test['ID_trade'].values
        X_test.columns = X_test.columns.str.replace('time.csv', 'trade')
        X_test = X_test.drop(columns=['ID_trade'])
        y_test = y_test.drop(columns=columns_to_drop).values
    else:
        X_test, y_test, y_test_timestamps, y_test_ID = None, None, None, None
    return X_test, y_test, y_test_timestamps, y_test_ID, X_train, y_train, y_train_timestamps, y_train_ID, X_val, y_val, y_val_timestamps, y_val_ID, unique_days


with open(selected_features_path, 'r') as f:
    selected_features = f.readlines()
selected_features = [feature.strip() for feature in selected_features]
matching_columns = pd.read_csv('/Users/jeanvaljean/Desktop/Proje_Finrix/GPU_models/GitHub/Finrix.Research.ML.LOB.OnlineLearning/X_y_data/bank_stocks_20240102/missing_columns.csv')
for i in companies:
    missing_columns = eval(matching_columns[i][0])
    selected_features = [feature for feature in selected_features if feature not in missing_columns]


def prepare_data(X, y, t, ID, time_steps=10, selected_features=[], scaling = 'updated_sigmoid', company = 'default'):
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
    
    # Check for NaN values before forward filling
    nan_columns = X.columns[X.isna().any()]
    if len(nan_columns) > 0:
        print(f"Columns with NaN values before forward fill: {nan_columns}")
        # List to store columns to drop
        columns_to_drop = []        
        for col in nan_columns:
            nan_percentage = (X[col].isna().sum() / len(X)) * 100
            
            # If more than 90% are NaN, mark for removal
            if nan_percentage > 90:
                columns_to_drop.append(col)
                print(f"⚠️ Column '{col}' will be removed due to high NaN percentage (>90%)")
                if col in selected_features:
                    selected_features.remove(col)
        
        # Drop columns with high NaN percentage
        if columns_to_drop:
            X = X.drop(columns=columns_to_drop)
        
        # Perform forward filling on remaining columns
        X = X.ffill()
    nan_columns = X.columns[X.isna().any()]
    if len(nan_columns) > 0:
        print(f"Columns with NaN values after forward fill: {nan_columns}")
    for col in nan_columns:
        nan_percentage = X[col].isna().sum() 
        print(f"{col}: {nan_percentage:.2f} NaN values")
    # Check if all selected features exist in the dataframe
    if all(feature in X.columns for feature in selected_features):
        X = X[selected_features]
    else:
        # Find which features are missing
        missing_features = [feature for feature in selected_features if feature not in X.columns]
        print(f"Warning: selected features are not in the dataframe. Dropping the missing features.")
        selected_features = [feature for feature in selected_features if feature not in missing_features]
        X = X[selected_features]
    
    # Check if any NaN values remain after forward fill
    remaining_nans = X.columns[X.isna().any()]
    if len(remaining_nans) > 0:
        print("\nColumns with remaining NaN values after forward fill:")
        for col in remaining_nans:
            nan_percentage = (X[col].isna().sum() / len(X)) * 100
            print(f"{col}: {nan_percentage:.2f}% NaN values")
        
        # If any NaN values remain at the beginning of the dataset, backward fill them
        X = X.bfill()
    else:
        print("No columns with NaN values found.")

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
    if not isinstance(t, np.ndarray):
        t = np.array(t, dtype=np.float32)
    if not isinstance(ID, np.ndarray):
        ID = np.array(ID, dtype=np.float32)

    # Create sequences
    y = y.astype(np.float32)
    Xs, ys, timestamps, IDs = [], [], [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
        timestamps.append(t[i + time_steps])  
        IDs.append(ID[i + time_steps])
    return np.array(Xs), np.array(ys), np.array(timestamps), np.array(IDs), selected_features


def create_model(chromosome = random_chromosome, X_train_seq = None, y_train_seq = None):
    #random model architecture
    model_id = chromosome["model_id"]
    gru_units = chromosome["gru_units"]
    optimizer = chromosome["optimizer"]
    learning_rate = chromosome["learning_rate"]

    model_dir = os.path.join(output_dir, model_id)
    os.makedirs(model_dir, exist_ok=True)
    # Configure the optimizer based on chromosome specification with gradient clipping
    if optimizer == 'adam':
        optimizer_to_use = Adam(learning_rate=learning_rate)  # Added gradient clipping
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
    model.add(Input(shape=(X_train_seq.shape[1], X_train_seq.shape[2])))
    for k, units in enumerate(gru_units):
        return_sequences = k < len(gru_units) - 1
        # Bidirectional GRU processes sequences in both directions, capturing additional temporal patterns
        model.add(Bidirectional(GRU(
            units=units, 
            return_sequences=return_sequences,
            recurrent_initializer='glorot_uniform',  # Use Xavier initialization for stability
            activation='tanh',  # Explicitly set activation
            recurrent_activation='sigmoid'  # Explicitly set recurrent activation
        )))
            # Add BatchNormalization after each GRU layer
        model.add(BatchNormalization())
    # Add a Dense output layer with sigmoid activation for binary classification
    model.add(Dense(1, activation='sigmoid'))

    # Use binary crossentropy with label smoothing for more stability
    loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)

    # Compile the model with options to avoid the graph optimization error
    model.compile(
        optimizer=optimizer_to_use,
        loss=loss_fn,
        metrics=[tf.keras.metrics.BinaryAccuracy(name='accuracy'),
                 tf.keras.metrics.TruePositives(name='true_positives'),
                 tf.keras.metrics.FalsePositives(name='false_positives'),
                 tf.keras.metrics.TrueNegatives(name='true_negatives'),
                 tf.keras.metrics.FalseNegatives(name='false_negatives'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.F1Score(name='f1_score')
            ],
        # Don't set run_eagerly since we're disabling eager execution globally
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
                 selected_features=None, order=1, scaling=None, test_on_testdata = False, test_data=None):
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
        self.test_on_testdata = test_on_testdata
        self.metrics_file = os.path.join(model_dir, f'metrics_{self.chromosome["model_id"]}.json')
        self.epoch_metrics_file = os.path.join(model_dir, f'epoch_metrics_{self.chromosome["model_id"]}.csv')
        self.epoch_metrics_df = pd.DataFrame()
        self.unique_days = unique_days
        self.selected_features = selected_features
    def save_metrics(self, epoch, logs):
        """Save metrics synchronously after each epoch"""
        try:
            # Ensure all values are numeric or None
            safe_logs = {}
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    safe_logs[key] = value
                elif value is None:
                    safe_logs[key] = 0.0  # Replace None with 0.0
                else:
                    try:
                        safe_logs[key] = float(value)
                    except (ValueError, TypeError):
                        safe_logs[key] = 0.0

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
        # Update best epoch metrics if we have a new best validation loss
        val_loss = logs.get('val_loss', float('inf'))
        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch_metrics = {**logs, 'epoch': epoch, 'company': self.company_name}
            self.best_epoch = epoch
            self.best_val_accuracy = logs.get('val_accuracy', 0)

        # The model is accessible through self.model in Keras callbacks
        if self.test_on_testdata:
            test_metrics = self.model.evaluate(self.test_dataset, verbose=2)
                    # Update logs with all metrics
            logs.update({
                # Training metrics
                'accuracy': logs['accuracy'],
                'accuracy_score': (logs['true_positives'] + logs['true_negatives'] )/ (logs['true_positives'] + logs['false_positives'] + logs['true_negatives'] + logs['false_negatives']),
                'precision': logs['precision'],
                'recall': logs['recall'],
                'f1_score': logs['f1_score'],
                'auc': logs['auc'],

                # Validation metrics
                'val_accuracy': logs['val_accuracy'],
                'val_accuracy_score': (logs['val_true_positives'] + logs['val_true_negatives'] )/ (logs['val_true_positives'] + logs['val_false_positives'] + logs['val_true_negatives'] + logs['val_false_negatives']),
                'val_precision': logs['val_precision'],
                'val_recall': logs['val_recall'],
                'val_f1_score': logs['val_f1_score'],
                'val_auc': logs['val_auc'],
                #test metrics
                'test_loss': test_metrics[0],
                'test_accuracy': test_metrics[1],
                'test_true_positives': test_metrics[2],
                'test_false_positives': test_metrics[3],
                'test_true_negatives': test_metrics[4],
                'test_false_negatives': test_metrics[5],
                'test_precision': test_metrics[6],
                'test_recall': test_metrics[7],
                'test_auc': test_metrics[8],
                'test_f1_score': test_metrics[9],
                #model arcitechture 
                'learning_rate': self.chromosome["learning_rate"],
                'batch_size': self.chromosome["batch_size"],
                # Timing metrics
                'epoch_duration(seconds)': epoch_duration,

                })
            del test_metrics
        else:
            # Update logs with all metrics
            logs.update({
                # Training metrics
                'accuracy': logs['accuracy'],
                'accuracy_score': (logs['true_positives'] + logs['true_negatives'] )/ (logs['true_positives'] + logs['false_positives'] + logs['true_negatives'] + logs['false_negatives']),
                'precision': logs['precision'],
                'recall': logs['recall'],
                'f1_score': logs['f1_score'],
                'auc': logs['auc'],

                # Validation metrics
                'val_accuracy': logs['val_accuracy'],
                'val_accuracy_score': (logs['val_true_positives'] + logs['val_true_negatives'] )/ (logs['val_true_positives'] + logs['val_false_positives'] + logs['val_true_negatives'] + logs['val_false_negatives']),
                'val_precision': logs['val_precision'],
                'val_recall': logs['val_recall'],
                'val_f1_score': logs['val_f1_score'],
                'val_auc': logs['val_auc'],
                #model arcitechture 
                'learning_rate': self.chromosome["learning_rate"],
                'batch_size': self.chromosome["batch_size"],
                # Timing metrics
                'epoch_duration(seconds)': epoch_duration,
                })
                
        # Store all metrics for this epoch
        self.logs.append({'epoch': epoch, 'company': self.company_name, **logs})
        # Save metrics after each epoch
        self.save_metrics(epoch, logs)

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


def train_and_save_model(model= None, company_name = None, model_id = None, date= '', epochs=number_of_epochs, patience=patience_level, selected_features = selected_features, 
                         scaling_function = scaling_funct, unique_days = None, order = 1, test = test_on_testdata):
    chromosome = random_chromosome
    i = order
    #loading the data
    X_test, y_test, y_test_timestamps, y_test_ID, X_train, y_train, y_train_timestamps, y_train_ID, X_val, y_val, y_val_timestamps, y_val_ID, current_unique_days = load_data(company_name,day = date, test = test )
    X_train_seq, y_train_seq, y_train_timestamps, y_train_ID, selected_features    = prepare_data(X_train, y_train, y_train_timestamps, y_train_ID, time_steps=10, selected_features= selected_features, 
                                                                                                  scaling= scaling_function)
    X_val_seq, y_val_seq, y_val_timestamps, y_val_ID, selected_features = prepare_data(X_val, y_val, y_val_timestamps, y_val_ID, time_steps=10, selected_features= selected_features,
                                                                                        scaling= scaling_function)
    if test:
        X_test_seq, y_test_seq, y_test_timestamps, y_test_ID, selected_features = prepare_data(X_test, y_test, y_test_timestamps, y_test_ID, time_steps=10, selected_features=selected_features)
        test_dataset = tf.data.Dataset.from_tensor_slices((X_test_seq, y_test_seq))   
        test_dataset = test_dataset.batch(chromosome["batch_size"]).prefetch(tf.data.experimental.AUTOTUNE)
        del X_test_seq, y_test_seq
    else:
        test_dataset = None
    del X_test, y_test, y_test_timestamps, y_test_ID, X_val, y_val, y_val_timestamps, y_val_ID, X_train, y_train, y_train_timestamps, y_train_ID

    # Create datasets for company
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train_seq, y_train_seq))
    val_dataset = tf.data.Dataset.from_tensor_slices((X_val_seq, y_val_seq))
    train_dataset = train_dataset.batch(chromosome["batch_size"]).prefetch(tf.data.experimental.AUTOTUNE)
    val_dataset = val_dataset.batch(chromosome["batch_size"]).prefetch(tf.data.experimental.AUTOTUNE)
    del  X_val_seq, y_val_seq
    company_name = date + '_' + company_name
    if i == 1:
        model, chromosome, current_model_dir, model_id = create_model(random_chromosome, X_train_seq, y_train_seq)
        metrics_callback = MetricsCallback(company_name, unique_days=current_unique_days, model_dir=current_model_dir, chromosome=chromosome,
                                            selected_features=selected_features, order=i, scaling= scaling_function, test_on_testdata= test, test_data= test_dataset)
    else:
        current_model_dir = os.path.join(output_dir, model_id)
        os.makedirs(current_model_dir, exist_ok=True)

        metrics_callback = MetricsCallback(company_name,  unique_days=current_unique_days, model_dir=current_model_dir, chromosome=chromosome, 
                                           selected_features=selected_features, order=i, test_on_testdata = test, test_data = test_dataset)
    del X_train_seq, y_train_seq
    checkpoint_path = os.path.join(current_model_dir, f'{datetime.now().strftime("%Y%m%d%H%M")}_model_{company_name}_{model_id}.h5')
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=False,
        mode='min',
        verbose=1
    )

    
    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        mode='min',
        verbose=1
    )
    
    # Train the model
    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=val_dataset,
        callbacks=[
            metrics_callback,
            checkpoint_callback,
            early_stopping,
        ],
        verbose=2
    )
    
    # Clear memory
    del train_dataset, val_dataset, model, 
    return  checkpoint_path,  current_model_dir, selected_features
def long_transfer_learning():
    i = 0
    for i in range(0,num_of_returns):
        for day in days:   
            for company in companies:
                if i == 0:
                    i += 1
                    print(f"\nStarting training with {company} data from {day}...")
                    best_model_path, model_dir, selected_features = train_and_save_model( company_name = company, order = i, date = day)

                else:
                    i += 1
                    print(f"\nStarting training with {company} data from {day}...")
                    model = tf.keras.models.load_model(best_model_path)
                    chromosome = random_chromosome
                    best_model_path,model_dir, selected_features  = train_and_save_model(
                                                                    model=model,
                                                                    company_name=company,
                                                                    model_id=chromosome["model_id"],
                                                                    selected_features=selected_features,
                                                                    order = i, date=day)
                    del model      
def transfer_learning():
    i = 0
    num_companies = len(companies)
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
if __name__ == "__main__":
    long_transfer_learning()
