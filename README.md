# Minimalist example of uncertainty quantification with manual standard deviation calculation
This document demonstrates a minimalist example of how to write a functional CHAP-compatible forecasting model that generates probabilistic predictions by manually calculating uncertainty estimates. The example extends the lagged features tutorial by using standard Linear Regression with manually computed residual standard deviation, enabling the generation of multiple samples from the predictive distribution.

## Setting Up the Environment
Before running this example, you need to have Python installed on your system.

We recommend that you create a virtual environment to isolate the dependencies for this project. This prevents conflicts with other Python projects and keeps your system clean. You can do this using the built-in `venv` module in Python (explained beneath) or by using the tool `uv`. If you are new to virtual environments, you can check out our [guide on virtual environments](https://chap.dhis2.org/tech-intro/virtual-environments/).

If you are on Windows, we assume you are using WSL ([see our terminal setup guide here](https://chap.dhis2.org/tech-intro/terminal/)).

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
```bash
source venv/bin/activate
```

3. Install the required dependencies:
```bash
pip install -r requirements.txt
```

This will install the following packages:
- `numpy` - numerical computing
- `pandas` - data manipulation
- `scikit-learn` - machine learning (includes LinearRegression)
- `joblib` - model serialization

## Adding Uncertainty to Any Model

Many models only provide point predictions without uncertainty. This tutorial shows how to add uncertainty estimates to **any** model by calculating the **residual standard deviation** from the training data.

After training, predict on the training data and compute:

```
residual_std = sqrt(sum of squared residuals / (n - p - 1))
```

Where:
- **Residuals** = actual values - predicted values
- **n** = number of training samples
- **p** = number of features
- **n - p - 1** = degrees of freedom, which corrects for the parameters estimated by the model to avoid underestimating uncertainty

This value tells us how much predictions typically deviate from true values, and can be used to generate probabilistic forecasts by sampling from a normal distribution centered on each point prediction.


## Running the model without CHAP integration
The example can be run in isolation (e.g. from the command line) using the file isolated_run.py:
```
python isolated_run.py
```

The output predictions will be saved to `./output/`.

For details on code files and data, please consult the "minimalist_example_lag" tutorial. The key differences are:

* The train function (in "train.py") uses standard `LinearRegression` and manually calculates the residual standard deviation. The standard deviation is computed from training residuals and stored alongside the model:
```python
    model = LinearRegression()
    X_train = X.to_numpy(dtype=np.float64, copy=True)
    Y_train = Y.to_numpy(dtype=np.float64, copy=True)
    model.fit(X_train, Y_train)

    # Calculate residual standard deviation
    residual_std = calculate_residual_std(model, X_train, Y_train)

    # Return model with its standard deviation
    model_dict = {
        'model': model,
        'std': residual_std
    }
```
Note: The conversion to numpy arrays with explicit `dtype=np.float64` ensures compatibility with numpy 2.x. The `calculate_residual_std` function computes: `sqrt(sum of squared residuals / (n - p - 1))` where n is the number of samples and p is the number of features.

* The `predict` function (in `predict.py`) extracts the model and manually calculated standard deviation, then uses them to generate multiple probabilistic samples. Instead of a single point prediction, we generate 100 samples from the predictive distribution:
```python
    model_dict = models[location]
    model = model_dict['model']
    std = model_dict['std']
    ...
    y_one_pred = model.predict(X_input)
    samples = np.random.normal(y_one_pred, std, size=number_of_samples)
```
These samples are stored in columns `sample_0`, `sample_1`, ..., `sample_99`, representing different possible realizations of the forecast given the model's uncertainty.

* The autoregressive prediction loop incorporates uncertainty at each step using the manually calculated standard deviation:
```python
    prev_disease = historic_df['disease_cases'].iloc[-1]
    for i in range(X.shape[0]):
        X.loc[i, last_disease_col] = prev_disease
        X_input = X.iloc[i:i+1].to_numpy(dtype=np.float64, copy=True)
        y_one_pred = model.predict(X_input)
        samples = np.random.normal(y_one_pred, std, size=number_of_samples)
        samples_array[i, :] = samples
        prev_disease = y_one_pred
```

## Running the minimalist model as part of CHAP
To run the model in CHAP, we define the model interface in an MLFlow-based yaml specification as we did in the previous examples (in the file "MLproject", which defines :

```yaml
name: min_py_ex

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

After you have installed chap-core (see here for installation instructions: https://github.com/dhis2-chap/chap-core), you can run this model through CHAP as follows (remember to replace '/path/to/your/model/directory' with your local path):
```
chap evaluate --model-name /path/to/your/model/directory --dataset-name ISIMIP_dengue_harmonized --dataset-country brazil --report-filename report.pdf --ignore-environment  --debug
```

