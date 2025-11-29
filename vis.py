import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib.image as mpimg
from matplotlib.gridspec import GridSpec
import numpy as np
import sys



def ensure_path_exists(path, description=""):
    """Check if a path exists and print helpful messages if it doesn't."""
    if not os.path.exists(path):
        print(f"\nERROR: {description} not found at: {path}")
        print(f"Current working directory: {os.getcwd()}")
        print("\nAvailable directories:")
        try:
            parent_dir = os.path.dirname(path)
            if os.path.exists(parent_dir):
                print(f"\nContents of {parent_dir}:")
                for item in os.listdir(parent_dir):
                    print(f"  - {item}")
            else:
                print(f"\nParent directory {parent_dir} does not exist.")
                print("\nContents of current directory:")
                for item in os.listdir('.'):
                    print(f"  - {item}")
        except Exception as e:
            print(f"Error while listing directory contents: {e}")
        return False
    return True

def load_data(file_path):
    """Load data from CSV file with error handling."""
    try:
        if not ensure_path_exists(file_path, "Input file"):
            raise FileNotFoundError(f"Input file not found: {file_path}")
            
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data from {file_path}")
        print(f"Available columns: {', '.join(df.columns)}")
        return df
    except pd.errors.EmptyDataError:
        print(f"Error: The file {file_path} is empty")
        sys.exit(1)
    except pd.errors.ParserError as e:
        print(f"Error: Could not parse the file {file_path}")
        print(f"Parser error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error while reading {file_path}: {e}")
        sys.exit(1)

def plot_metric(metric='loss', df=None, folder=None, ID=None):
    """Plot training metrics with error handling."""
    if df is None:
        raise ValueError("DataFrame cannot be None")
    if folder is None:
        raise ValueError("Output folder cannot be None")
    if ID is None:
        raise ValueError("Model ID cannot be None")
        
    if metric not in df.columns:
        print(f"Warning: Metric '{metric}' not found in columns")
        print(f"Available columns: {', '.join(df.columns)}")
        return
        
    try:
        plt.figure(figsize=(10, 5))
        plt.plot(df.index, df[metric], label=metric, color='blue')
        
        # Check for test and validation metrics
        if all(col in df.columns for col in [f'test_{metric}', f'val_{metric}']):
            plt.plot(df.index, df[f'test_{metric}'], label=f'Test {metric}', color='green')
            plt.plot(df.index, df[f'val_{metric}'], label=f'Validation {metric}', color='orange')
        elif f'val_{metric}' in df.columns:
            plt.plot(df.index, df[f'val_{metric}'], label=f'Validation {metric}', color='orange')
            
        # Add vertical lines for company changes if company column exists
        if 'company' in df.columns:
            company_changes = df.index[df['company'] != df['company'].shift(1)]
            for idx in company_changes:
                plt.axvline(x=idx, color='red', linestyle='--', alpha=0.5)
                plt.text(idx, plt.ylim()[1], f' {df.loc[idx, "company"]}', 
                        rotation=90, verticalalignment='top')
        
        # Extract and display hyperparameters if they exist
        if all(param in df.columns for param in ['learning_rate', 'batch_size', 'gru_units']):
            learning_rate = df['learning_rate'].iloc[0]
            batch_size = df['batch_size'].iloc[0]
            gru_units = df['gru_units'].iloc[0]
            plt.text(0.05, 0.95,
                    f'Learning Rate: {learning_rate}\nBatch Size: {batch_size}\nGRU Units: {gru_units}',
                    transform=plt.gca().transAxes,
                    fontsize=10,
                    verticalalignment='top',
                    bbox=dict(facecolor='white', alpha=0.5))
        
        # Title and labels
        plt.title(f'{metric} and validation {metric} of {ID}')
        plt.xlabel('Epochs')
        plt.ylabel(metric)
        
        plt.legend()
        plt.grid()
        plt.margins(x=0.02)
        plt.tight_layout()
        
        # Save the plot
        os.makedirs(folder, exist_ok=True)
        save_path = os.path.join(folder, f'{metric}_plot_{ID}.png')
        plt.savefig(save_path)
        print(f"Saved plot to {save_path}")
        plt.close()
    except Exception as e:
        print(f"Error while plotting {metric}: {e}")

def transfer_learning_comparison(base_dir, model1_id, model2_id):
    """Create comparison plots with error handling."""
    try:
        # Verify directories exist
        model1_dir = os.path.join(base_dir, f'model_{model1_id}')
        model2_dir = os.path.join(base_dir, f'model_{model2_id}')
        
        if not (ensure_path_exists(model1_dir, "Model 1 directory") and 
                ensure_path_exists(model2_dir, "Model 2 directory")):
            return

        fig = plt.figure(figsize=(16, 18))
        gs = GridSpec(3, 2, figure=fig)
        
        metrics = ['accuracy', 'auc', 'loss']
        for i, metric in enumerate(metrics):
            for j, (model_dir, model_id) in enumerate([(model1_dir, model1_id), 
                                                     (model2_dir, model2_id)]):
                img_path = os.path.join(model_dir, f'{metric}_plot_{model_id}.png')
                ax = fig.add_subplot(gs[i, j])
                
                if os.path.exists(img_path):
                    img = mpimg.imread(img_path)
                    ax.imshow(img)
                    ax.axis('off')
        else:
                    print(f"Warning: Missing plot at {img_path}")
                    ax.text(0.5, 0.5, f'Missing plot:\n{metric}',
                           ha='center', va='center')
                    ax.axis('off')
        
        plt.tight_layout()
        fig.suptitle('Transfer Learning Results Comparison', fontsize=18, y=0.98)
        plt.subplots_adjust(top=0.95)
        
        save_path = os.path.join(model1_dir, 'transfer_learning_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison to {save_path}")
        plt.close()
    except Exception as e:
        print(f"Error in transfer learning comparison: {e}")

def main():
    try:
        # Define paths relative to the script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.abspath(os.path.join(script_dir, 'output'))
        
        if not ensure_path_exists(base_dir, "Base directory"):
            print("\nPlease check the path to your model directory.")
            sys.exit(1)
        
        model_id = '20251119_144850'
        model_dir = os.path.join(base_dir, f'model_{model_id}')
        input_file = os.path.join(model_dir, f'training_history_model_{model_id}.csv')
        
        print("\nStarting visualization process...")
        print(f"Base directory: {base_dir}")
        print(f"Model directory: {model_dir}")
        print(f"Input file: {input_file}")
        
        # Load and process data
        data = load_data(input_file)
        
        print("\nGenerating individual plots...")
        for metric in ['loss', 'auc', 'accuracy']:
            plot_metric(metric=metric, df=data, folder=model_dir, ID=model_id)
        print("Finished generating individual plots.")
        
        print("\nGenerating transfer learning comparison...")
        transfer_learning_comparison(base_dir, '20250414_144137', '20250418_233224')
        print("Finished generating transfer learning comparison.")
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("\nStack trace:")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()