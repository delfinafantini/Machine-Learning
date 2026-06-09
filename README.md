# Regression Models — California Housing Dataset

**Diplomatura en Ciencia de Datos, Aprendizaje Automático y sus Aplicaciones — 2026**  
FaMAF, Universidad Nacional de Córdoba

## Description

This notebook trains and evaluates multiple regression models on the **California Housing Dataset**, comparing their performance at predicting median house values across different feature combinations and polynomial degrees.

## Dataset

Sourced from `sklearn.datasets.fetch_california_housing`, the dataset contains census block-level information from California. Original features:

| Feature | Description |
|---|---|
| `MedInc` | Median income of the block |
| `HouseAge` | Median house age |
| `AveRooms` | Average number of rooms per household |
| `AveBedrms` | Average number of bedrooms per household |
| `Population` | Block population |
| `AveOccup` | Average number of occupants per household |
| `Latitude` | Latitude |
| `Longitude` | Longitude |

**Target:** `MedHouseVal` — Median house value (in units of $100,000 USD).

## Data Curation

Percentile-based and domain-informed filters were applied to remove outliers:

- `MedInc`: values between 0 and 11
- `AveRooms`: between 1 and the 99th percentile
- `AveBedrms`: between 0 and the 99th percentile
- `AveOccup`: between 0 and the 99th percentile
- `Population`: between 0 and 3,000 (per dataset documentation)
- `HouseAge`: values piled up at the 52-year cap were removed
- `Target`: between 0 and 4 (excludes the artificial $500,000 ceiling)

Approximately 70% of the original data was retained.

## Models

### 1. Linear Regression
Baseline model using `MedInc` as the sole feature. Train and test MSE < 0.5, but the linear fit is clearly insufficient to capture the data distribution.

### 2. Polynomial Regression — One feature (`MedInc`)
Pipeline: `StandardScaler → PolynomialFeatures → LinearRegression`.  
Degrees 2 through 10 are evaluated. Optimal degree (minimum validation error) is around 6–8.

### 3. Polynomial Regression — Two features (`MedInc` + `AveRooms`)
Same pipeline. Adding a second feature improves MSE but requires higher degree for a good fit.

### 4. Polynomial Regression — All features
Pipeline with all 8 original features. Degrees 2 through 5 are evaluated. Best model is **degree 3** with validation MSE ≈ 0.20, the lowest across all polynomial models.

### 5. Ridge Regularization
L2 regularization applied on top of the best polynomial model (all features, degree 3). Alphas from `0.001` to `10⁶` are evaluated. Error reduction compared to the unregularized model is marginal.

## Results

| Model | Features | Optimal Degree | Validation MSE (approx.) |
|---|---|---|---|
| Linear | 1 | — | ~0.50 |
| Polynomial | 1 | ~7 | ~0.40 |
| Polynomial | 2 | ~6 | ~0.30 |
| Polynomial | 8 (all) | 3 | ~0.20 |
| Ridge | 8 (all) | 3 | ~0.20 |

The model with **all features and degree 3** achieves the best validation error at the lowest complexity. Even so, errors remain high, suggesting that more advanced non-linear models should be explored.

## Visualizations

- Feature distributions before and after curation
- MSE vs. polynomial degree curves for each configuration
- MSE vs. alpha curve for Ridge regularization
- **Predicted vs. Actual** panel (8 subplots, train and test) with ±σ error band for all models

## Dependencies

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

## Structure

```
RegressionModels.ipynb   # Main notebook
predicted_vs_actual.png  # Exported plot
```

## Usage

```bash
jupyter notebook RegressionModels.ipynb
```
