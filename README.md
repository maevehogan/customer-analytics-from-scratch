# Customer Analytics From Scratch

Implementing linear regression, logistic regression, and k-means using only
NumPy — no scikit-learn for the actual modeling — applied to the
[Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
(200 customers: Age, Annual Income, Spending Score, Gender).

Goal: understand the math behind each algorithm, not just call `.fit()`.
scikit-learn is used only afterward, as a sanity check on the from-scratch results.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the CSV from Kaggle (link above — click "Download") and save it as
`data/Mall_Customers.csv`.

## Project structure

```
data/         raw dataset (gitignored except for a .gitkeep placeholder)
notebooks/    one notebook per stage of the analysis (see below)
src/          from-scratch implementations backing each notebook
```

### `notebooks/01_eda.ipynb`
Loads the raw CSV and checks it over (shape, dtypes, missing values, summary stats).
Plots histograms for Age, Income, and Spending Score, and scatter plots for
Income vs. Spending Score and Age vs. Spending Score. Decides how to handle
Gender as a feature, standardizes Age and Income, and creates the `high_spender`
binary column used later for logistic regression. Ends with predictions for
what each algorithm should find, based on the shape of the data.

### `notebooks/02_linear_regression.ipynb` + `src/linear_regression.py`
Fits Age vs. Spending Score and Income vs. Spending Score using gradient
descent, written from scratch. Checks convergence via the cost history, tunes
the learning rate, and validates the final coefficients against scikit-learn's
`LinearRegression`.

### `notebooks/03_logistic_regression.ipynb` + `src/logistic_regression.py`
Predicts `high_spender` from Age, Income, and Gender using a from-scratch
logistic regression. Checks accuracy, sweeps the classification threshold to
look at the precision/recall tradeoff, and validates against scikit-learn's
`LogisticRegression`.

### `notebooks/04_kmeans.ipynb` + `src/k_means.py`
Clusters customers on Income vs. Spending Score using a from-scratch k-means
implementation. Uses the elbow method to pick `k`, visualizes the resulting
segments, and validates against scikit-learn's `KMeans`.

### Why scale features before gradient descent?

Annual Income (roughly 15–140) and Age (roughly 18–70) live on very different scales.
Unscaled, gradient descent takes uneven steps — the larger-magnitude feature dominates
the gradient and the optimizer can zig-zag or converge slowly. Standardizing
(subtract the mean, divide by the standard deviation) puts every feature on a
comparable scale so a single learning rate works well for all of them.
