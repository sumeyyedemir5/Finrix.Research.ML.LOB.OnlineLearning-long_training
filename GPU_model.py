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
from datetime import datetime, timezone

# Add timestamp to output folder to avoid overwriting
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_folder = f'GPU_models/output_{timestamp}'
os.makedirs(output_folder, exist_ok=True)

#Next step installs GPUtil library and checks available GPU's with config.list_physical_devices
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


# Verify that TensorFlow operations are actually running on GPU
def verify_gpu_usage():
    '''
    If we have any gpus, set memory growth 'TRUE' for optimal memory usage
    Create a simple test tensor and perform operations
    '''
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                a = tf.random.normal([1000, 1000])
                b = tf.random.normal([1000, 1000])
                with tf.device('/GPU:0'):
            
                    start_time = time.time()
                    c = tf.matmul(a, b)
                    # Force execution
                    result = c.numpy()
                    end_time = time.time()
                
                print(f"Matrix multiplication took {end_time - start_time:.4f} seconds")
                print(f"Tensor device: {c.device}")
        except RuntimeError as e:
            print(f"GPU setup error: {e}")

    return 'gpu' in c.device.lower() or 'metal' in c.device.lower()

is_using_gpu = verify_gpu_usage()
if is_using_gpu:
    print("✅ TensorFlow is successfully using the GPU")
else:
    print("❌ TensorFlow is NOT using the GPU. Check configuration.")

# Create a callback to monitor GPU usage during training
class GPUMonitorCallback(Callback):
    '''
    - `logging_freq`: Controls how often GPU metrics are logged (default: every 50 epochs)
    - Maintains lists to track GPU usage, memory consumption, and timestamps
    - `gpu_confirmed`: Flag to ensure GPU status is only reported once
    '''
    def __init__(self, logging_freq=50):  # Reduced frequency to only log every 5 epochs
        super(GPUMonitorCallback, self).__init__()
        self.logging_freq = logging_freq
        self.gpu_usage = []
        self.gpu_memory = []
        self.memory_usage = []
        self.timestamps = []
        # Add a flag to only show initial GPU confirmation
        self.gpu_confirmed = False
    
    def on_train_begin(self, logs=None):
        print("\n✓ GPU monitoring enabled - will log minimal usage data")
    
    def on_epoch_begin(self, epoch, logs=None):
        # Only log on first epoch and then periodically based on logging_freq
        if epoch == 0 or (epoch % self.logging_freq == 0 and epoch > 0):
            # Check GPU usage
            if HAS_GPUTIL:
                try:
                    gpus = GPUtil.getGPUs()
                    if gpus and not self.gpu_confirmed:
                        gpu = gpus[0]  # Get first GPU
                        self.gpu_usage.append(gpu.load * 100)  # GPU utilization %
                        self.gpu_memory.append(gpu.memoryUsed)  # GPU memory used in MB
                        print(f"\n✓ Model is running on GPU: {gpu.name}, Memory: {gpu.memoryUsed:.0f}MB")
                        self.gpu_confirmed = True
                    elif epoch % self.logging_freq == 0 and epoch > 0:
                        # Minimal periodic update
                        print(".", end="")  # Just print a dot to show activity
                except Exception:
                    if not self.gpu_confirmed:
                        print("\n⚠️ Could not detect GPU usage details, but training continues")
                        self.gpu_confirmed = True
            elif not self.gpu_confirmed:
                # Simple message if GPUtil not available
                print("\n✓ Training on GPU (GPUtil not installed for detailed monitoring)")
                self.gpu_confirmed = True
            
            self.timestamps.append(time.time())

# Create GPU monitor callback with less frequent logging
gpu_monitor = GPUMonitorCallback(logging_freq=10)  # Log only every 5 epochs

# Add the missing MetricsCallback class
class MetricsCallback(tf.keras.callbacks.Callback):
    def __init__(self):
        super(MetricsCallback, self).__init__()
        self.logs = []
        self.best_epoch = 0
        self.best_val_loss = float('inf')
        self.best_metrics = {}
        
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        
        # Store all logs
        epoch_logs = logs.copy()
        epoch_logs['epoch'] = epoch
        self.logs.append(epoch_logs)
        
        # Track best epoch based on validation loss
        if 'val_loss' in logs and logs['val_loss'] < self.best_val_loss:
            self.best_val_loss = logs['val_loss']
            self.best_epoch = epoch
            self.best_metrics = logs.copy()
            self.best_metrics['epoch'] = epoch
    
    def get_logs_df(self):
        return pd.DataFrame(self.logs)
    
    def get_best_epoch_metrics(self):
        return self.best_metrics

original_models= '/Users/jeanvaljean/Desktop/Proje_Finrix/GA_optimization/20250311/Creating_Gru_models_updated/GA_optimization_outputs'
selected_features_path = 'GPU_models/selected_features.txt'
#loading data
company2 = 'AKBNK'
company1 = 'AEFES'
model_history_path = "GPU_models/all_models.csv"
model_history_val = pd.read_csv(model_history_path)

input_folder = 'GPU_models/X_y_data'

def load_data(company):
    # Load data with optimized data types
    dtype_dict = {
        'float32': ['Price_trade', 'Volume_trade', 'delay'],
        'int32': ['ID_trade', 'Side_trade'],
        'str': ['Timestamp_trade']
    }
    
    # Load only necessary columns initially
    X_train = pd.read_csv(os.path.join(input_folder, f'X_train_{company}.csv'), dtype=dtype_dict)
    X_val = pd.read_csv(os.path.join(input_folder, f'X_val_{company}.csv'), dtype=dtype_dict)
    X_test = pd.read_csv(os.path.join(input_folder, f'X_test_{company}.csv'), dtype=dtype_dict)
    y_train = pd.read_csv(os.path.join(input_folder, f'y_train_{company}.csv'), dtype=dtype_dict)
    y_val = pd.read_csv(os.path.join(input_folder, f'y_val_{company}.csv'), dtype=dtype_dict)
    y_test = pd.read_csv(os.path.join(input_folder, f'y_test_{company}.csv'), dtype=dtype_dict)

    # Extract timestamps and IDs
    y_test_timestamps = y_test['Timestamp_trade'].values
    y_train_timestamps = y_train['Timestamp_trade'].values
    y_val_timestamps = y_val['Timestamp_trade'].values
    y_train_ID = y_train['ID_trade'].values
    y_test_ID = y_test['ID_trade'].values
    y_val_ID = y_val['ID_trade'].values

    # Process dates if needed
    if 'Timestamp_trade' in y_train.columns:
        y_train['Timestamp_trade'] = pd.to_datetime(y_train['Timestamp_trade'])
        dates = y_train['Timestamp_trade'].dt.date
        unique_days = sorted(dates.unique())
    else:
        unique_days = []

    # Filter to only is_anomaly columns (binary classification)
    is_anomaly_cols = [col for col in y_train.columns if col.startswith('is_anomaly')]
    if is_anomaly_cols:
        print(f"Training on {len(is_anomaly_cols)} binary anomaly columns: {is_anomaly_cols}")
        y_train = y_train[is_anomaly_cols]
        y_val = y_val[is_anomaly_cols]
        y_test = y_test[is_anomaly_cols]
    else:
        print("No is_anomaly columns found, using all columns")
        # Drop unnecessary columns
        columns_to_drop = ['Timestamp_trade', 'ID_trade', 'delay', 'Price_trade', 'Volume_trade']
        columns_to_drop = [col for col in columns_to_drop if col in y_train.columns]
        
        # Drop columns and convert to float32 for better memory efficiency
        for df in [y_test, y_train, y_val]:
            df.drop(columns=columns_to_drop, inplace=True)
            for col in df.columns:
                if df[col].dtype == 'float64':
                    df[col] = df[col].astype('float32')
    
    for df in [X_test, X_train, X_val]:
        df.drop(columns=['ID_trade'], inplace=True)
        for col in df.columns:
            if df[col].dtype == 'float64':
                df[col] = df[col].astype('float32')

    return X_train, X_val, X_test, y_train, y_val, y_test, y_train_timestamps, y_test_timestamps, y_val_timestamps, y_train_ID, y_test_ID, y_val_ID, unique_days

X_train1, X_val1, X_test1, y_train1, y_val1, y_test1, y_train_timestamps1, y_test_timestamps1, y_val_timestamps1, y_train_ID1, y_test_ID1, y_val_ID1, unique_days1 = load_data(company1)
X_train2, X_val2, X_test2, y_train2, y_val2, y_test2, y_train_timestamps2, y_test_timestamps2, y_val_timestamps2, y_train_ID2, y_test_ID2, y_val_ID2, unique_days2 = load_data(company2) 

with open(selected_features_path, 'r') as f:
    selected_features = f.readlines()
selected_features = [feature.strip() for feature in selected_features]

def prepare_data(X, y, t, ID, time_steps=10, selected_features=[]):
    # Convert datetime columns to timestamps
    for column in X.columns:
        if column.startswith('Timestamp') or column.startswith('Time'):
            X[column] = pd.to_datetime(X[column], errors='coerce').astype('int64', errors='ignore')
    
    # Filter features if selected_features is provided
    if selected_features:
        X, selected_features = filter_selected_features(X, selected_features)
    
    # Convert to numpy arrays for faster processing
    X = X.values.astype('float32')
    y = y.values.astype('float32')
    t = np.array(t)
    ID = np.array(ID)
    
    # Create sequences
    Xs = np.zeros((len(X) - time_steps, time_steps, X.shape[1]), dtype='float32')
    ys = np.zeros((len(y) - time_steps, y.shape[1]), dtype='float32')
    timestamps = np.zeros(len(t) - time_steps, dtype=object)
    IDs = np.zeros(len(ID) - time_steps, dtype=object)
    
    for i in range(len(X) - time_steps):
        Xs[i] = X[i:i + time_steps]
        ys[i] = y[i + time_steps]
        timestamps[i] = t[i + time_steps]
        IDs[i] = ID[i + time_steps]
    
    return Xs, ys, timestamps, IDs, selected_features

# Prepare sequential data with memory cleanup
X_test_seq1, y_test_seq1, y_test_timestamps1, y_test_ID1, selected_features = prepare_data(X_test1, y_test1, y_test_timestamps1, y_test_ID1, time_steps=10, selected_features=selected_features)
del X_test1, y_test1, y_test_timestamps1, y_test_ID1

X_train_seq1, y_train_seq1, y_train_timestamps1, y_train_ID1, selected_features = prepare_data(X_train1, y_train1, y_train_timestamps1, y_train_ID1, time_steps=10, selected_features=selected_features)
del X_train1, y_train1, y_train_timestamps1, y_train_ID1

X_val_seq1, y_val_seq1, y_val_timestamps1, y_val_ID1, selected_features = prepare_data(X_val1, y_val1, y_val_timestamps1, y_val_ID1, time_steps=10, selected_features=selected_features)
del X_val1, y_val1, y_val_timestamps1, y_val_ID1

# Process second company data similarly
X_test_seq2, y_test_seq2, y_test_timestamps2, y_test_ID2, selected_features = prepare_data(X_test2, y_test2, y_test_timestamps2, y_test_ID2, time_steps=10, selected_features=selected_features)
del X_test2, y_test2, y_test_timestamps2, y_test_ID2

X_train_seq2, y_train_seq2, y_train_timestamps2, y_train_ID2, selected_features = prepare_data(X_train2, y_train2, y_train_timestamps2, y_train_ID2, time_steps=10, selected_features=selected_features)
del X_train2, y_train2, y_train_timestamps2, y_train_ID2

X_val_seq2, y_val_seq2, y_val_timestamps2, y_val_ID2, selected_features = prepare_data(X_val2, y_val2, y_val_timestamps2, y_val_ID2, time_steps=10, selected_features=selected_features)
del X_val2, y_val2, y_val_timestamps2, y_val_ID2

# Feature selection function to identify the most predictive features
def select_important_features(X_train, y_train, X_val, X_test, k=20):
    """
    Select top k features based on ANOVA F-value statistical test.
    
    This function:
    1. Uses ANOVA F-test to score features by their correlation with the target variable
    2. Selects the top k features with highest correlation scores
    3. Transforms training, validation, and test sets to include only selected features
    
    Parameters:
    -----------
    X_train, X_val, X_test : DataFrames containing feature sets
    y_train : Target variable for training data
    k : Number of top features to select (default 20)
    
    Returns:
    --------
    Transformed DataFrames with only the k most important features
    """
    selector = SelectKBest(f_classif, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    
    # Get selected feature indices
    selected_indices = selector.get_support(indices=True)
    selected_features = X_train.columns[selected_indices]
    
    # Transform validation and test sets
    X_val_selected = selector.transform(X_val)
    X_test_selected = selector.transform(X_test)
    
    print(f"Selected {len(selected_features)} features: {selected_features.tolist()}")
    
    # Convert to DataFrames
    X_train_selected_df = pd.DataFrame(X_train_selected, columns=selected_features)
    X_val_selected_df = pd.DataFrame(X_val_selected, columns=selected_features)
    X_test_selected_df = pd.DataFrame(X_test_selected, columns=selected_features)
    
    return X_train_selected_df, X_val_selected_df, X_test_selected_df, selected_features

def filter_selected_features(df, selected_features):
    """
    Filter dataframe to only include selected features if they all exist.
    
    Args:
        df: pandas DataFrame
        selected_features: list of feature names to include
        
    Returns:
        filtered_df: DataFrame with only selected features if all exist
                     or original df if not all features exist
    """
    # Check if all selected features exist in the dataframe
    if all(feature in df.columns for feature in selected_features):
        return df[selected_features], selected_features
    else:
        # Find which features are missing
        missing_features = [feature for feature in selected_features if feature not in df.columns]
        print(f"Warning: selected features are not in the dataframe. Dropping the missing features.")
        selected_features = [feature for feature in selected_features if feature not in missing_features]
        return df[selected_features], selected_features

chromosomes = list()
for index, row in model_history_val.iterrows():
    hyperparameters = dict()
    hyperparameters['learning_rate'] = row['learning_rate']
    hyperparameters['batch_size'] = row['batch_size']
    hyperparameters['gru_units'] = eval(row['gru_units'])
    hyperparameters['optimizer'] = row['optimizer']
    # Add a timestamp to make the chromosome ID unique
    original_id = row['model_id']
    timestamp = int(time.time())
    hyperparameters['model_id'] = f"{original_id}_{timestamp}"
    hyperparameters['original_id'] = original_id  # Keep the original ID for reference
    chromosomes.append(hyperparameters)

def create_model_from_chromosome(chromosome = chromosomes, epoch=10, multiplicity=1, mutation_rate=[0.5, 0.5, 0.5, 0.5]):
    """
    Create, train, and evaluate neural network models based on chromosome configurations.
    
    This function:
    1. Builds GRU-based neural networks with specified architectures
    2. Implements bidirectional GRU layers with dropout regularization
    3. Handles class imbalance using computed class weights
    4. Employs early stopping and learning rate scheduling
    5. Tracks comprehensive metrics on training, validation, and test sets
    6. Saves trained models and their performance metrics
    7. Generates predictions on test data
    8. Creates folder for each chromosomes and then save the model, history, predictions and plots there
    
    The advanced architecture includes:
    - Bidirectional GRU layers to capture both past-to-future and future-to-past patterns
    - Batch normalization to stabilize learning
    - Dropout regularization to prevent overfitting
    - Adaptive learning rate scheduling to improve convergence
    - Class weight balancing to handle imbalanced data
    
    Parameters:
    -----------
    chromosome : List of model configurations to evaluate
    epoch : Maximum number of training epochs
    multiplicity : Factor to adjust learning rates
    mutation_rate : List of mutation rates for optimizer, learning rate, batch size, and num_gru_layers
    
    Returns:
    --------
    None (saves models and metrics to disk)
    """
    all_metrics_df = pd.DataFrame()

    for idx, i in enumerate(chromosome):
        chromosome_id = chromosome[idx]['model_id']
        current_chromosome = str(chromosome_id)
        chromosome_path = os.path.join(original_models, f'chromosome_{chromosome_id}')

        # Apply mutations with reduced rates
        if random.uniform(0, 1) < mutation_rate[0]:
            i['optimizer'] = random.choice(['adam', 'rmsprop', 'sgd', 'adadelta','nadam'])
        if random.uniform(0, 1) < mutation_rate[1]:
            # Reduce learning rate range for better stability
            i['learning_rate'] = random.uniform(0.0001, 0.01)  # Reduced from 0.001-0.1
        if random.uniform(0, 1) < mutation_rate[2]:
            # Reduce batch size options for better training
            i['batch_size'] = random.choice([32, 64, 128])  # Reduced from [64, 128, 256, 512]
        if random.uniform(0, 1) < mutation_rate[3]:
            i['num_gru_layers'] = random.choice([2, 3, 4])  # Reduced from [3, 4, 5, 6]
            possible_units = [128, 64, 32]  # Reduced from [256, 128, 64, 32]
            gru_layers = []
            for x in range(i['num_gru_layers']):
                valid_units = [u for u in possible_units if x == 0 or u <= gru_layers[-1]]
                if valid_units:
                    gru_layers.append(random.choice(valid_units))
            i['gru_units'] = str(gru_layers)
                
        model_id = chromosome_id
        model_dir = os.path.join(output_folder, f'{chromosome_id}')
        os.makedirs(model_dir, exist_ok=True)
        
        # Apply multiplicity to learning rate
        n_learning_rate = i['learning_rate'] * multiplicity
        
        if i['optimizer'] == 'adadelta':
            #we set lr to 1.0 for adadelta optimizer, as it is advised in keras documentation 
            i['learning_rate'] = 1.0
            
        # Extract batch size from chromosome configuration
        batch_size = i['batch_size']  # Fix: Get batch_size from the chromosome
        
        # Then create the optimizer with the calculated learning rate
        optimizer = i['optimizer']
        
        # Create a Sequential model with memory-efficient architecture
        model = tf.keras.Sequential()
        model.add(Input(shape=(X_train_seq1.shape[1], X_train_seq1.shape[2])))

        # Add GRU layers with memory optimizations and dropout
        gru_layers = eval(i['gru_units']) if isinstance(i['gru_units'], str) else i['gru_units']
        for k, units in enumerate(gru_layers):
            return_sequences = k < len(gru_layers) - 1
            model.add(Bidirectional(GRU(
                units=units,
                return_sequences=return_sequences,
                recurrent_initializer='glorot_uniform',
                activation='tanh',
                recurrent_activation='sigmoid',
                # Memory optimizations
                implementation=2,  # More memory efficient implementation
                unroll=False,  # Don't unroll the RNN for memory efficiency
                use_bias=True
            )))
            
            # Add dropout after each GRU layer (except the last one)
            if return_sequences:
                model.add(Dropout(0.3))  # Add dropout for regularization
                model.add(BatchNormalization())  # Add batch normalization

        # Add output layer - for binary classification, use sigmoid
        model.add(Dense(y_train_seq1.shape[1], activation='sigmoid'))

        # Compile with memory optimizations
        model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=['accuracy', Precision(name='precision'), Recall(name='recall'), AUC(name='auc')],
            jit_compile=True  # Enable XLA compilation for better memory efficiency
        )

        # Enable mixed precision training for memory efficiency
        tf.keras.mixed_precision.set_global_policy('mixed_float16')

        # Create memory-efficient data pipeline
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train_seq1, y_train_seq1))
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val_seq1, y_val_seq1))

        # Optimize data pipeline
        train_dataset = (train_dataset
            .batch(batch_size)
            .prefetch(tf.data.experimental.AUTOTUNE)
            .cache())  # Cache the dataset in memory

        val_dataset = (val_dataset
            .batch(batch_size)
            .prefetch(tf.data.experimental.AUTOTUNE)
            .cache())

        # Create callbacks with memory optimizations
        metrics_callback = MetricsCallback()
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            os.path.join(model_dir, f'model_{model_id}.h5'),
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            mode='min',
            verbose=1
        )

        # Early stopping with memory optimization
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=50,  # Reduced from 1000 for faster training
            restore_best_weights=True,
            mode='max',
            verbose=1
        )

        # Add learning rate reduction callback
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        )

        # Train with memory optimizations
        start_time = time.time()
        history = model.fit(
            train_dataset,
            epochs=epoch,
            validation_data=val_dataset,
            callbacks=[metrics_callback, checkpoint_callback, early_stopping, reduce_lr, gpu_monitor],
            verbose=1
        )
        training_time = time.time() - start_time

        # Clean up memory after training
        del train_dataset, val_dataset
        tf.keras.backend.clear_session()

        # Get metrics and clean up
        training_history_df = metrics_callback.get_logs_df()
        best_metrics = metrics_callback.get_best_epoch_metrics()
        model_file = os.path.join(model_dir, f'model_{model_id}.h5')

        # Load model for predictions
        model = tf.keras.models.load_model(model_file)

        # Make predictions in batches to save memory
        pred_batch_size = 32
        predictions = []
        for i in range(0, len(X_test_seq1), pred_batch_size):
            batch = X_test_seq1[i:i + pred_batch_size]
            batch_pred = model.predict(batch, verbose=0)
            predictions.append(batch_pred)
        predictions = np.concatenate(predictions)

        # Clean up
        del model
        tf.keras.backend.clear_session()

        # Calculate metrics for each output column
        # For binary classification, we'll use the first column as an example
        y_test_binary = y_test_seq1[:, 0] if y_test_seq1.shape[1] > 0 else y_test_seq1
        pred_binary = predictions[:, 0] if predictions.shape[1] > 0 else predictions
        
        # Calculate confusion matrix for test set
        cm_test = confusion_matrix(y_test_binary, pred_binary.round())
        if cm_test.shape == (2, 2):
            tn, fp, fn, tp = cm_test.ravel()  # Extract confusion matrix values
        else:
            tn, fp, fn, tp = 0, 0, 0, 0

        # Calculate additional advanced metrics
        # ROC AUC - Area Under the Receiver Operating Characteristic Curve
        try:
            roc_auc = roc_auc_score(y_test_binary, pred_binary)
        except:
            roc_auc = 0  # Handle cases where ROC AUC can't be calculated
            
        # PR AUC - Area Under the Precision-Recall Curve
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_test_binary, pred_binary)
            pr_auc = auc(recall_curve, precision_curve)
        except:
            pr_auc = 0
            
        # Matthews Correlation Coefficient
        mcc = matthews_corrcoef(y_test_binary, pred_binary.round())
        
        # Balanced Accuracy - Accounts for class imbalance in accuracy calculation
        balanced_acc = balanced_accuracy_score(y_test_binary, pred_binary.round())
        
        # Specificity (True Negative Rate) - Proportion of actual negatives correctly identified
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # False Positive Rate - Proportion of actual negatives incorrectly classified as positive
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # False Negative Rate - Proportion of actual positives incorrectly classified as negative
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Log Loss - Cross-entropy loss, measures certainty of predictions
        try:
            logloss = log_loss(y_test_binary, pred_binary)
        except:
            logloss = float('inf')
            
        # Brier Score - Measures accuracy of probabilistic predictions
        try:
            brier = brier_score_loss(y_test_binary, pred_binary)
        except:
            brier = float('inf')
            
        # Calculate positive predictive value and negative predictive value
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Same as precision
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # Calculate model size and complexity metrics
        model_params = model.count_params()
        
        # Get memory usage
        memory_usage = psutil.Process().memory_info().rss / (1024 * 1024)  # in MB
        
        # Store comprehensive metrics in DataFrame for analysis and reporting
        metrics_row = {
            # Timestamp and model identification
            'utc_date_plus_3_hours': datetime.fromtimestamp(time.time() + 10800, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
            'chromosome_id': chromosome_id,
            
            # Basic confusion matrix elements on test set
            'TP': tp,  # True Positives: Correctly predicted positive instances
            'FP': fp,  # False Positives: Incorrectly predicted positive instances (Type I error)
            'TN': tn,  # True Negatives: Correctly predicted negative instances
            'FN': fn,  # False Negatives: Incorrectly predicted negative instances (Type II error)
            
            # Core performance metrics on test set
            'accuracy': (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0,  # Overall accuracy: (TP+TN)/(TP+TN+FP+FN)
            'balanced_accuracy': balanced_acc,  # Average of recall for each class
            'precision': ppv,  # Precision (Positive Predictive Value): TP/(TP+FP)
            'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,  # Recall (Sensitivity, True Positive Rate): TP/(TP+FN)
            'specificity': specificity,  # Specificity (True Negative Rate): TN/(TN+FP)
            'f1_score': 2 * (ppv * tp / (ppv * tp + (1 - ppv) * fn)) if (ppv * tp + (1 - ppv) * fn) > 0 else 0,  # F1 Score: 2*(precision*recall)/(precision+recall)
            'mcc': mcc,  # Matthews Correlation Coefficient: Balanced even with class imbalance
            'roc_auc': roc_auc,  # Area Under ROC Curve: Discrimination ability
            'pr_auc': pr_auc,  # Area Under Precision-Recall Curve: For imbalanced data
            
            # Additional test set metrics
            'fpr': fpr,  # False Positive Rate: FP/(FP+TN)
            'fnr': fnr,  # False Negative Rate: FN/(FN+TP)
            'npv': npv,  # Negative Predictive Value: TN/(TN+FN)
            'logloss': logloss,  # Log Loss: Cross-entropy loss
            'brier_score': brier,  # Brier Score: Mean squared error of probabilistic predictions
            
            # Training set metrics from best epoch
            'train_TN': best_metrics.get('tn', 0),  # True Negatives on training set
            'train_TP': best_metrics.get('tp', 0),  # True Positives on training set
            'train_FP': best_metrics.get('fp', 0),  # False Positives on training set
            'train_FN': best_metrics.get('fn', 0),  # False Negatives on training set
            'train_loss': best_metrics.get('loss', 0),  # Training loss value
            'train_accuracy': best_metrics.get('accuracy', 0),  # Training accuracy
            'train_precision': best_metrics.get('precision', 0),  # Training precision
            'train_recall': best_metrics.get('recall', 0),  # Training recall
            'train_f1_score': best_metrics.get('f1_score', 0),  # Training F1 score
            'train_specificity': best_metrics.get('specificity', 0),  # Training specificity
            
            # Validation set metrics from best epoch
            'best_epoch': best_metrics.get('epoch', 0),  # Best epoch identified during training
            'val_loss': best_metrics.get('val_loss', 0),  # Validation loss
            'val_accuracy': best_metrics.get('val_accuracy', 0),  # Validation accuracy
            'val_precision': best_metrics.get('val_precision', 0),  # Validation precision
            'val_recall': best_metrics.get('val_recall', 0),  # Validation recall
            'val_f1_score': best_metrics.get('val_f1_score', 0),  # Validation F1 score
            'val_tp': best_metrics.get('val_tp', 0),  # Validation true positives
            'val_fp': best_metrics.get('val_fp', 0),  # Validation false positives
            'val_tn': best_metrics.get('val_tn', 0),  # Validation true negatives
            'val_fn': best_metrics.get('val_fn', 0),  # Validation false negatives
            'val_specificity': best_metrics.get('val_specificity', 0),  # Validation specificity
            
            # Model hyperparameters
            'model_optimizer': optimizer,  # Optimization algorithm used
            'model_batch_size': batch_size,  # Batch size used for training
            'model_learning_rate': n_learning_rate,  # Initial learning rate
            'model_gru_units': i["gru_units"],  # GRU layer architecture
            'model_epoch': epoch,  # Maximum training epochs
            
            # Computational metrics
            'training_time_seconds': training_time,  # Total training time in seconds
            'model_parameters': model_params,  # Number of trainable parameters
            'peak_memory_mb': memory_usage,  # Peak memory usage during training
        }
        
        # Append the metrics row to the all_metrics_df
        metrics_df = pd.DataFrame([metrics_row])
        all_metrics_df = pd.concat([all_metrics_df, metrics_df], ignore_index=True)
        
        # Append to the CSV file if it exists, otherwise create a new one
        csv_path = os.path.join(output_folder, 'all_metrics_df.csv')
        if os.path.exists(csv_path):
            all_metrics_df.to_csv(csv_path, mode='a', header=False, index=False)
        else:
            all_metrics_df.to_csv(csv_path, index=False)

# Call the function to create and train models with specified settings
# Using a multiplicity of 0.5 for conservative learning rate adjustment
# and 3 epochs with early stopping for optimal training
# The while True loop has been replaced with a single execution to avoid infinite training
# If you want to run multiple iterations, set a specific number of iterations instead
num_iterations = 1  # Change this to run more iterations
for i in range(num_iterations):
    print(f"Running iteration {i+1}/{num_iterations}")
    create_model_from_chromosome(chromosome=chromosomes, epoch=3, multiplicity=0.5, mutation_rate=[0.5, 0.5, 0.5, 0.5])
