# Adding Uncertainty to Any Model: An Empirical Approach

This tutorial demonstrates how to add uncertainty quantification to **any** predictive model by analyzing the distribution of validation residuals. Unlike methods that assume a specific error distribution, this approach lets you **look at your errors first, then decide how to model them**.

## The Key Idea

Most models only give point predictions. To generate probabilistic forecasts with uncertainty, we need to understand how our predictions typically miss. The workflow is:

1. **For each region**: Split data into training and validation sets
2. **Train your model** on the training set
3. **Fit candidate distributions** (e.g. Normal, Student's t, Laplace) to the training residuals
4. **Compute PIT values** for validation residuals - if the distribution is correct, these should be uniform
5. **Check the calibration plot** - the most uniform histogram indicates the best distribution
6. **Refit model** on all data, then generate predictions by sampling from the chosen distribution


## Setting Up the Environment

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate it:
```bash
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

This installs: numpy, pandas, scikit-learn, joblib, matplotlib, scipy

## Step 1: Run the Training Pipeline

Run the complete pipeline:
```bash
python isolated_run.py
```

This trains the model and generates a residual analysis. You should see output in the console showing which distribution fits best.

**Note:** The sample data in `input/trainData.csv` has very few data points, so the calibration plots will look sparse. When running with real data in CHAP, you'll see much clearer histograms.

## Step 2: Examine the PIT Calibration Plot

Open `output/residual_analysis.png`. You'll see three histograms - one for each candidate distribution (Normal, Student's t, Laplace).

**What are you looking at?** Each histogram shows the Probability Integral Transform (PIT) values. For each validation residual, we compute what percentile it falls at according to the fitted distribution. If the distribution is correct, these percentiles should be uniformly distributed between 0 and 1.

**Look at the plot and ask yourself:**
- Which histogram is most uniform (bars roughly the same height)?
- The dashed line at y=1 shows perfect uniformity - which distribution is closest to this?
- Are there spikes near 0 or 1? That means the distribution has tails that are too light.
- Are values concentrated in the middle (around 0.5)? That means the distribution has tails that are too heavy.

The console output reports the Kolmogorov-Smirnov statistic for each distribution - lower means more uniform, which means better calibration.

Note that Normal, Student's t, and Laplace are just examples. Depending on your data and model, other distributions may be more appropriate. The key principle is to check calibration empirically.

## Step 3: Update the Prediction Code (If Needed)

The code in `predict.py` uses Normal by default. Based on what you saw in the residual plot, you may want to change this.

Open `predict.py` and find the line:
```python
samples = np.random.normal(y_one_pred, std, size=number_of_samples)
```

**If Laplace fits better** (sharper peak, heavier tails), change it to:
```python
scale = std / np.sqrt(2)  # Convert std to Laplace scale parameter
samples = np.random.laplace(y_one_pred, scale, size=number_of_samples)
```

**If Student's t fits better** (heavier tails than Normal), change it to:
```python
from scipy import stats
# Use the df value from the residual analysis output
samples = stats.t.rvs(df=df, loc=y_one_pred, scale=scale, size=number_of_samples)
```

These are just examples - you can use any distribution from `scipy.stats` or `numpy.random` that fits your residuals. The key is to match the sampling distribution to what you observed in the residual analysis.

After making changes, run `python isolated_run.py` again to generate new predictions.

## How It Works

### Training (`train.py`)
For each region separately:

```python
# Split data into train and validation
X_train, X_val, Y_train, Y_val = train_test_split(X_all, Y_all, test_size=0.2)

# Fit model on training data
model.fit(X_train, Y_train)

# Fit distributions to TRAINING residuals
train_residuals = Y_train - model.predict(X_train)
norm_params = stats.norm.fit(train_residuals)
t_params = stats.t.fit(train_residuals)
laplace_params = stats.laplace.fit(train_residuals)

# Compute PIT values for VALIDATION residuals
val_residuals = Y_val - model.predict(X_val)
pit_normal = stats.norm.cdf(val_residuals, *norm_params)
pit_t = stats.t.cdf(val_residuals, *t_params)
pit_laplace = stats.laplace.cdf(val_residuals, *laplace_params)
```

The PIT values from all regions are collected and analyzed together. The `analyze_pit()` function:
1. Plots a histogram of PIT values for each distribution
2. Tests for uniformity using the Kolmogorov-Smirnov test
3. The most uniform histogram indicates the best-calibrated distribution
4. Saves the plot to `output/residual_analysis.png`

### Prediction (`predict.py`)

```python
y_one_pred = model.predict(X_input)
# Sample from error distribution
samples = np.random.normal(y_one_pred, std, size=number_of_samples)
```

Each sample represents a possible outcome given the model's uncertainty.

## Running with CHAP

When running this model through CHAP, the residual analysis plot is saved to the "run" folder in the chat interface, so you can inspect it directly.

The model interface is defined in `MLproject`:

```yaml
entry_points:
  train:
    parameters:
      train_data: path
      model: str
    command: "python train.py {train_data} {model}"
  predict:
    parameters:
      historic_data: path
      future_data: path
      model: str
      out_file: path
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
```

Run through CHAP:
```bash
chap eval --model-name /path/to/this/directory --dataset-csv https://raw.githubusercontent.com/dhis2-chap/chap-core/master/example_data/laos_subset.csv --output-file eval.nc --plot --run-config.ignore-environment --run-config.debug
```

This writes the evaluation results to `eval.nc` and a plot to `eval.html`. The example dataset is monthly data for a few provinces in Laos; use your own CSV in the Chap data format to evaluate on other data.

## Summary

The key insight: **don't assume your errors follow a normal distribution - check calibration first!**

This empirical approach:
- Works for any model (not just linear regression)
- Handles regions with different scales by fitting distributions per region
- Uses PIT calibration to objectively compare distributions
- Produces more honest uncertainty estimates
