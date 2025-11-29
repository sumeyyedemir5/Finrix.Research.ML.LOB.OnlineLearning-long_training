import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import sys


def ensure_path_exists(path, description=""):
    """Check if a path exists and print helpful messages if it doesn't."""
    if not os.path.exists(path):
        print(f"\nERROR: {description} not found at: {path}")
        print(f"Current working directory: {os.getcwd()}")
        return False
    return True


def load_data(file_path):
    """Load data from CSV file with error handling."""
    try:
        if not ensure_path_exists(file_path, "Input file"):
            raise FileNotFoundError(f"Input file not found: {file_path}")
            
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data from {file_path}")
        print(f"Total rows: {len(df)}")
        print(f"Companies: {df['company'].unique()}")
        return df
    except Exception as e:
        print(f"Error while reading {file_path}: {e}")
        sys.exit(1)


def identify_training_rounds(df, company):
    """
    Identify training rounds for a company by detecting when epoch resets to 0.
    Returns a list of DataFrames, one for each training round.
    """
    company_data = df[df['company'] == company].copy()
    company_data = company_data.reset_index(drop=True)
    
    # Find where epoch resets to 0 (new training round starts)
    rounds = []
    current_round_start = 0
    
    for i in range(1, len(company_data)):
        current_epoch = company_data.iloc[i]['epoch']
        prev_epoch = company_data.iloc[i-1]['epoch']
        
        # If epoch resets to 0 (or very close to 0), start new round
        if current_epoch == 0.0 or (current_epoch < 1.0 and prev_epoch > 5.0):
            rounds.append(company_data.iloc[current_round_start:i])
            current_round_start = i
    
    # Add the last round
    if current_round_start < len(company_data):
        rounds.append(company_data.iloc[current_round_start:])
    
    # If no clear rounds detected, treat as single round
    if len(rounds) == 0:
        rounds = [company_data]
    
    return rounds


def plot_company_metrics(df, company, model_id, output_dir):
    """
    Plot accuracy, auc, and loss metrics for a specific company.
    Shows all 4 rounds concatenated in a single graph for each metric,
    with vertical lines separating rounds to show model progress.
    """
    company_data = df[df['company'] == company].copy()
    
    if len(company_data) == 0:
        print(f"Warning: No data found for company {company}")
        return
    
    # Identify training rounds
    rounds = identify_training_rounds(df, company)
    num_rounds = len(rounds)
    
    print(f"  Company {company}: {num_rounds} training rounds detected")
    
    metrics = ['accuracy', 'auc', 'loss']
    metric_labels = ['Accuracy', 'AUC', 'Loss']
    
    company_name = company.replace('_', '')
    company_clean = company.replace('_', '')
    
    # Create a separate figure for each metric
    for metric_idx, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
        fig, ax = plt.subplots(figsize=(14, 5))
        
        # Calculate cumulative epoch positions for concatenating rounds
        cumulative_epoch = 0
        round_boundaries = [0]  # Start position of each round
        
        # Plot all rounds concatenated
        for round_idx, round_data in enumerate(rounds):
            round_data = round_data.copy()
            
            # Create epoch positions for this round (starting from cumulative_epoch)
            round_epochs = np.arange(len(round_data)) + cumulative_epoch
            
            # Plot training metric
            if metric in round_data.columns:
                ax.plot(round_epochs, round_data[metric], 
                       label=metric_label if round_idx == 0 else '', 
                       color='blue', linewidth=1.5)
            
            # Plot test metric
            test_metric = f'test_{metric}'
            if test_metric in round_data.columns:
                ax.plot(round_epochs, round_data[test_metric], 
                       label=f'Test {metric_label}' if round_idx == 0 else '', 
                       color='green', linewidth=1.5)
            
            # Plot validation metric
            val_metric = f'val_{metric}'
            if val_metric in round_data.columns:
                ax.plot(round_epochs, round_data[val_metric], 
                       label=f'Validation {metric_label}' if round_idx == 0 else '', 
                       color='orange', linewidth=1.5)
            
            # Update cumulative epoch position
            cumulative_epoch += len(round_data)
            round_boundaries.append(cumulative_epoch)
        
        # Get y-axis limits after all plots are drawn
        y_min, y_max = ax.get_ylim()
        
        # Add vertical lines to separate rounds
        for round_idx in range(1, num_rounds):
            ax.axvline(x=round_boundaries[round_idx], color='red', linestyle='--', 
                      linewidth=1.5, alpha=0.7)
        
        # Add round labels at the top of each round section
        for round_idx in range(num_rounds):
            label_x = round_boundaries[round_idx] + (round_boundaries[round_idx + 1] - round_boundaries[round_idx]) / 2
            ax.text(label_x, y_max * 1.02, 
                   f'Round {round_idx + 1}', 
                   ha='center', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        
        # Set labels and title
        ax.set_xlabel('Epochs', fontsize=11, fontweight='bold')
        ax.set_ylabel(metric_label, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
        
        # Add hyperparameters text box
        if len(rounds) > 0 and all(param in rounds[0].columns for param in ['learning_rate', 'batch_size', 'gru_units']):
            lr = rounds[0]['learning_rate'].iloc[0]
            bs = rounds[0]['batch_size'].iloc[0]
            gru = rounds[0]['gru_units'].iloc[0]
            ax.text(0.02, 0.98,
                   f'Learning Rate: {lr}\nBatch Size: {bs}\nGRU Units: {gru}',
                   transform=ax.transAxes,
                   fontsize=10,
                   verticalalignment='top',
                   bbox=dict(facecolor='white', alpha=0.7))
        
        # Main title
        ax.set_title(f'{metric_label} and validation {metric_label} of {model_id}', 
                     fontsize=13, fontweight='bold', pad=15)
        
        plt.tight_layout()
        
        # Save the plot
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'{company_clean}_{metric}_{model_id}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        plt.close()


def main():
    try:
        # Define paths
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.abspath(os.path.join(script_dir, 'output'))
        
        model_id = '20251110_230328'
        model_dir = os.path.join(base_dir, f'model_{model_id}')
        input_file = os.path.join(model_dir, f'training_history_model_{model_id}.csv')
        
        print("=" * 60)
        print("Company-Specific Metrics Visualization")
        print("=" * 60)
        print(f"Model ID: {model_id}")
        print(f"Input file: {input_file}")
        print()
        
        # Load data
        df = load_data(input_file)
        
        # Get unique companies
        companies = sorted(df['company'].unique())
        print(f"\nFound {len(companies)} companies: {companies}")
        print()
        
        # Create output directory for company plots
        company_plots_dir = os.path.join(model_dir, 'company_plots')
        os.makedirs(company_plots_dir, exist_ok=True)
        
        # Generate plots for each company
        print("Generating plots for each company...")
        for company in companies:
            print(f"\nProcessing {company}...")
            plot_company_metrics(df, company, model_id, company_plots_dir)
        
        print("\n" + "=" * 60)
        print("All plots generated successfully!")
        print(f"Output directory: {company_plots_dir}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

