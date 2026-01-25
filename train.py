import argparse
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from utils import get_df_per_location, create_lagged_feature, cut_top_rows


def analyze_pit(pit_values_by_dist, output_dir):
    """
    Analyze the Probability Integral Transform (PIT) values for each distribution.

    If a distribution is correctly specified, the PIT values (CDF applied to residuals)
    should be uniformly distributed between 0 and 1.

    Parameters:
    - pit_values_by_dist: dict mapping distribution name to array of PIT values
    - output_dir: directory to save the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    colors = {'Normal': 'red', "Student's t": 'green', 'Laplace': 'magenta'}
    uniformity_scores = {}

    for idx, (dist_name, pit_values) in enumerate(pit_values_by_dist.items()):
        ax = axes[idx]

        # Plot histogram of PIT values - should be uniform if distribution is correct
        ax.hist(pit_values, bins=10, density=True, alpha=0.7,
                color=colors[dist_name], edgecolor='black', range=(0, 1))

        # Add reference line for perfect uniformity
        ax.axhline(y=1.0, color='black', linestyle='--', lw=2, label='Ideal (uniform)')

        # Compute uniformity score (lower = more uniform)
        # Using Kolmogorov-Smirnov test against uniform distribution
        ks_stat, ks_pvalue = stats.kstest(pit_values, 'uniform')
        uniformity_scores[dist_name] = ks_stat

        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(2.5, ax.get_ylim()[1]))
        ax.set_xlabel('PIT value (percentile)', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'{dist_name}\nKS statistic: {ks_stat:.3f} (p={ks_pvalue:.3f})', fontsize=12)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    # Find best distribution (lowest KS statistic = most uniform)
    best_dist = min(uniformity_scores.keys(), key=lambda k: uniformity_scores[k])

    fig.suptitle('PIT Calibration Check: Which distribution fits best?\n'
                 '(A uniform histogram means the distribution is well-calibrated)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, 'residual_analysis.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()

    # Print results to console
    print("\n" + "="*60)
    print("PIT CALIBRATION ANALYSIS")
    print("="*60)
    print(f"Number of validation residuals: {len(pit_values_by_dist['Normal'])}")
    print("\nUniformity test (Kolmogorov-Smirnov statistic, lower = better):")
    for name, score in sorted(uniformity_scores.items(), key=lambda x: x[1]):
        print(f"  {name:12s}: KS = {score:.4f}")
    print(f"\n>>> Best fit: {best_dist}")
    print(f">>> Plot saved to: {plot_path}")
    print("="*60 + "\n")

    return uniformity_scores, best_dist


def train(csv_fn, model_fn):
    models = {}
    # Collect PIT values for each distribution across all regions
    pit_values_by_dist = {'Normal': [], "Student's t": [], 'Laplace': []}

    locations = get_df_per_location(csv_fn)

    for location, df in locations.items():
        model_dict, region_pit_values = train_single_region(df)
        models[location] = model_dict

        # Aggregate PIT values from all regions
        for dist_name in pit_values_by_dist:
            pit_values_by_dist[dist_name].extend(region_pit_values[dist_name])

    # Convert to arrays
    for dist_name in pit_values_by_dist:
        pit_values_by_dist[dist_name] = np.array(pit_values_by_dist[dist_name])

    # Analyze PIT values
    output_dir = os.path.dirname(model_fn) if os.path.dirname(model_fn) else 'output'
    analyze_pit(pit_values_by_dist, output_dir)

    joblib.dump(models, model_fn)


def train_single_region(df, validation_fraction=0.2):
    features = ['rainfall', 'mean_temperature']
    X = df[features].copy()
    df['disease_cases'] = df['disease_cases'].fillna(0)
    Y = df['disease_cases']

    create_lagged_feature(X, 'mean_temperature', 1)
    create_lagged_feature(X, 'rainfall', 1)
    create_lagged_feature(X, 'disease_cases', 1, df)
    X = cut_top_rows(X, 1)
    Y = cut_top_rows(Y, 1)

    # Convert to numpy
    X_all = X.to_numpy(dtype=np.float64, copy=True)
    Y_all = Y.to_numpy(dtype=np.float64, copy=True)

    # Split into train and validation
    X_train, X_val, Y_train, Y_val = train_test_split(
        X_all, Y_all, test_size=validation_fraction, random_state=42
    )

    # Fit model on training data
    model = LinearRegression()
    model.fit(X_train, Y_train)

    # Compute TRAINING residuals (for fitting distributions)
    Y_train_pred = model.predict(X_train)
    train_residuals = Y_train - Y_train_pred

    # Fit distributions to TRAINING residuals
    norm_params = stats.norm.fit(train_residuals)
    t_params = stats.t.fit(train_residuals)
    laplace_params = stats.laplace.fit(train_residuals)

    # Compute VALIDATION residuals
    Y_val_pred = model.predict(X_val)
    val_residuals = Y_val - Y_val_pred

    # Compute PIT values: CDF of validation residuals under each fitted distribution
    # If distribution is correct, these should be uniform [0, 1]
    pit_values = {
        'Normal': stats.norm.cdf(val_residuals, *norm_params),
        "Student's t": stats.t.cdf(val_residuals, *t_params),
        'Laplace': stats.laplace.cdf(val_residuals, *laplace_params)
    }

    # Use std from training residuals for prediction
    residual_std = np.std(train_residuals)

    # Refit model on ALL data for final model
    model_final = LinearRegression()
    model_final.fit(X_all, Y_all)

    model_dict = {
        'model': model_final,
        'std': residual_std,
    }

    return model_dict, pit_values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a minimalist forecasting model.')
    parser.add_argument('csv_fn', type=str, help='Path to the CSV file containing input data.')
    parser.add_argument('model_fn', type=str, help='Path to save the trained model.')
    args = parser.parse_args()
    train(args.csv_fn, args.model_fn)
