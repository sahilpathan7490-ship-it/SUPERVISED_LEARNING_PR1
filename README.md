# Predictive Insight Engine

A Jupyter notebook project for exploring and estimating residential property prices using regression. The analysis covers data inspection, feature relationships, model fitting and evaluation, diagnostics, and three gradient descent implementations.

> **Project status:** This is an educational analysis notebook. The supplied notebook needs a few variable definitions and a valid dataset path before it will run from top to bottom. Its saved results show weak predictive performance, so predictions should not be treated as reliable property valuations.

## Table of contents

- [Project goals](#project-goals)
- [Repository contents](#repository-contents)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Setup and execution](#setup-and-execution)
- [Analysis and models](#analysis-and-models)
- [Evaluation metrics](#evaluation-metrics)
- [Recorded results](#recorded-results)
- [Notebook fixes and known issues](#notebook-fixes-and-known-issues)
- [Limitations](#limitations)
- [Possible next steps](#possible-next-steps)

## Project goals

The notebook aims to:

- Inspect and profile a real estate dataset.
- Explore how property attributes relate to house prices.
- Predict `house_price_inr` using simple, multiple, and polynomial regression.
- Evaluate predictions on a held-out test set and inspect residuals.
- Implement batch, stochastic, and mini-batch gradient descent manually.
- Discuss model fit, bias and variance, and how price estimates might support business decisions.

## Repository contents

| File | Purpose |
|---|---|
| `predictive_insight_engine.ipynb` | Notebook containing analysis, visualizations, models, and saved output. |
| `RealEstate_HousePrice_Dataset_4200.xlsx` | Input workbook expected by the notebook. It was not included with the notebook provided for this README. |
| `README.md` | Project documentation and run instructions. |

## Dataset

The notebook expects an Excel workbook named `RealEstate_HousePrice_Dataset_4200.xlsx`. The filename suggests 4,200 records; confirm the actual row count after loading the file.

Expected columns, based on the notebook's preview and model code:

| Column | Meaning | Model use |
|---|---|---|
| `house_id` | House identifier | Excluded from predictors |
| `area_sqft` | House area in square feet | Predictor; used alone in simple and polynomial models |
| `bedrooms` | Bedroom count | Predictor |
| `bathrooms` | Bathroom count | Predictor |
| `location_score` | Numeric location score | Predictor |
| `age_years` | Property age in years | Predictor |
| `distance_city_km` | Distance to city in kilometres | Predictor |
| `lot_size_sqft` | Lot size in square feet | Predictor |
| `has_garage` | Garage indicator (shown as 0/1) | Predictor |
| `has_pool` | Pool indicator (shown as 0/1) | Predictor |
| `renovation_years_ago` | Years since renovation | Predictor |
| `house_price_inr` | House price in Indian rupees | Prediction target |

The notebook loads the file from a Google Colab-specific location:

```python
df = pd.read_excel('/content/RealEstate_HousePrice_Dataset_4200.xlsx')
```

Change this path to the workbook's actual location if you run the notebook locally. Keep the target and predictor column names consistent with the table above, or update the notebook code to match your file.

## Requirements

- Python 3
- Jupyter Notebook, JupyterLab, or Google Colab
- The Excel dataset listed above

Install the Python packages with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter
```

`openpyxl` allows pandas to read `.xlsx` workbooks.

## Setup and execution

### Run in Google Colab

1. Upload `predictive_insight_engine.ipynb` to Colab.
2. Upload the Excel workbook to the runtime, or mount Google Drive and update the path in the data-loading cell.
3. Apply the variable-definition fix in [Notebook fixes and known issues](#notebook-fixes-and-known-issues).
4. Select **Runtime → Restart session and run all** so cells run in a clean, consistent order.

### Run locally

1. Place the notebook and dataset in a convenient project folder.
2. Open a terminal in that folder and install the requirements.
3. Start Jupyter:

   ```bash
   jupyter lab
   ```

   Or use `jupyter notebook`.
4. Open the notebook, update the Excel path, and apply the variable-definition fix below.
5. Restart the kernel and run all cells from the top.

## Analysis and models

The notebook's workflow is organized into these stages:

1. **Load and profile data:** imports pandas, NumPy, Matplotlib, and Seaborn; reads the Excel workbook; previews rows, dimensions, data types, and missing-value counts.
2. **Select target and predictors:** uses `house_price_inr` as the target and excludes `house_id` from model inputs.
3. **Explore relationships:** calculates numeric correlations with price and plots them as a bar chart. Correlation is descriptive and does not show causation.
4. **Create a holdout split:** reserves 20% of the rows for testing, using `random_state=42` for repeatability on the same data.
5. **Simple linear regression:** fits house price from `area_sqft` alone. It also plots the fit and examines residuals against fitted values and their distribution.
6. **Multiple linear regression:** fits a linear model using the ten property attributes (all listed predictors except `house_id` and the target).
7. **Polynomial regression:** adds degree 2 and degree 3 polynomial terms for `area_sqft`, then compares their holdout metrics and curves with the simple linear fit.
8. **Gradient descent from scratch:** standardizes the predictors and target, then implements batch, stochastic, and mini-batch updates. It reports test RMSE, normalized training loss, and elapsed time, and plots loss over epochs.
9. **Model diagnostics and reporting:** compares training and test RMSE to discuss fit, selects the lowest-RMSE model among the models included in that comparison, and summarizes practical use and limitations.

## Evaluation metrics

The notebook computes the following metrics on the held-out data:

| Metric | Interpretation | Preferred direction |
|---|---|---|
| MSE | Mean squared prediction error, in rupees squared; larger misses are penalized more heavily. | Lower |
| MAE | Mean absolute prediction error, in rupees. | Lower |
| RMSE | Square root of MSE, in rupees; more sensitive to large misses than MAE. | Lower |
| R² | Performance relative to predicting the test-set mean. A negative value means worse performance than that baseline on this split. | Higher |
| Adjusted R² | R² adjusted for predictor count; useful when comparing models with different numbers of predictors. | Higher |

Training-versus-test RMSE is also used as a rough diagnostic. It can suggest underfitting or overfitting, but a single split is not enough to establish either conclusively.

## Recorded results

The notebook contains saved outputs from one particular run. They are included here as a reference, not a promise of what a fresh run will produce:

| Model | Test RMSE (approximately) | Test R² (approximately) |
|---|---:|---:|
| Simple linear regression (area only) | ₹14.70 million | -0.500 |
| Multiple linear regression (10 predictors) | ₹12.16 million | -0.026 |
| Polynomial regression, degree 2 (area only) | ₹14.71 million | -0.502 |
| Polynomial regression, degree 3 (area only) | ₹14.71 million | -0.502 |

Multiple linear regression has the lowest recorded test RMSE among these four models. However, its R² is still slightly negative: on the saved split it did not beat the baseline of predicting the mean test-set price by that measure. The recorded gradient descent runs also have different test RMSE and timing, and the timing depends on the machine and runtime. Re-run the notebook against the dataset you intend to use before drawing conclusions.

## Notebook fixes and known issues

### 1. Define variables used by later cells

The supplied notebook refers to `X1`, `X1_train`, `X1_test`, `y1_train`, `y1_test`, and `features` without defining them in the provided cells. After creating `X_train`, `X_test`, `y_train`, and `y_test`, add:

```python
features = X_train.columns.tolist()

# One-feature datasets for simple and polynomial regression
X1_train = X_train[['area_sqft']]
X1_test = X_test[['area_sqft']]
y1_train = y_train
y1_test = y_test
X1 = df[['area_sqft']]
```

This assumes the earlier split has already been created and `df` still contains `area_sqft`. `features` is used in printed labels and the multiple-model adjusted R² calculation.

### 2. Avoid dropping `house_id` twice

One cell drops `house_id` from `df`; later code also attempts to drop it. The later `errors='ignore'` prevents an exception, but repeated mutation makes the notebook harder to follow. Prefer keeping one consistent dataframe and excluding the identifier when defining `X`:

```python
X = df.drop(columns=['house_price_inr', 'house_id'], errors='ignore')
y = df['house_price_inr']
```

Then do not overwrite or mutate `df` to remove the identifier. Restart the kernel and run all cells in order after making changes.

### 3. Metric interpretation and validation

The saved outputs use a single fixed train/test split. Keep in mind that a model selected on one split may not perform as well on other samples. Repeated cross-validation or a fresh validation dataset would provide stronger evidence about expected performance.

## Limitations

- The dataset workbook was not included with the supplied notebook, so the saved outputs cannot be independently reproduced from the notebook alone.
- The notebook uses one holdout split; results can vary with the sample and split.
- The saved R² values are negative for all four listed regression models, indicating weak performance on that test set.
- Correlation and regression associations do not establish that a property attribute causes a price change.
- Feature quality, missing values, outliers, market location, and transaction dates can strongly affect property valuations. The notebook does not demonstrate that these factors have been handled for deployment.
- Gradient descent runtime is hardware- and runtime-dependent; timings are not directly comparable across machines.
- Price estimates should be treated as exploratory decision support, not as appraisals, offers, or guaranteed market values.

## Possible next steps

- Add the dataset workbook and document its source, coverage, units, and licensing.
- Use a pipeline with explicit missing-value handling and consistent preprocessing.
- Evaluate with cross-validation and compare against a simple mean-price baseline.
- Inspect outliers and residuals; report error in rupees and by relevant market segments.
- Try regularized regression and suitable tree-based models, tuning them only on training data.
- Validate on recent, representative transactions from the intended local market before any operational use.
AUTHOR
PATHAN SAHIL
