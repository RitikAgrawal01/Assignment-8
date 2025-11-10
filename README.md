# DA5401 A8: Ensemble Learning for Complex Regression

This project is an academic assignment (DA5401 A8) focused on applying and comparing three primary ensemble learning techniques—Bagging, Boosting, and Stacking—to solve a complex, time-series-based regression problem. The goal is to predict hourly bike-sharing demand.

## 🎯 Objective

The primary objective is to evaluate the effectiveness of different ensemble strategies in minimizing prediction error (RMSE). The project demonstrates an understanding of how these methods address the bias-variance trade-off and how a diverse stack of models can achieve superior performance compared to any single model.

## 🚲 Dataset

This project uses the **Bike Sharing Demand Dataset** from the UCI Machine Learning Repository.

-   **Dataset:** [Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset)
-   **File Used:** `hour.csv` (containing over 17,000 hourly samples)
-   **Target Variable:** `cnt` (count of total bike rentals)

## 🛠️ Methodology

The project is structured in a Jupyter Notebook (`.ipynb`) and follows these steps:

1.  **Part A: Data Preprocessing and Baseline**
    * Loaded the `hour.csv` data.
    * Engineered features and applied One-Hot Encoding to categorical variables (`season`, `weathersit`, `mnth`, `hr`).
    * Dropped irrelevant or leaky columns (`instant`, `dteday`, `casual`, `registered`).
    * Established two baseline models: `LinearRegression` and `DecisionTreeRegressor(max_depth=6)`. The `LinearRegression` model was determined to be the better baseline.

2.  **Part B: Ensemble Techniques**
    * **Bagging (Variance Reduction):** Implemented a `BaggingRegressor` using the `DecisionTreeRegressor` as the base estimator to test its effect on variance.
    * **Boosting (Bias Reduction):** Implemented a `GradientBoostingRegressor` to demonstrate a powerful bias-reduction technique.

3.  **Part C: Stacking for Optimal Performance**
    * Implemented a `StackingRegressor` to find the optimal combination of diverse models.
    * **Base Learners (Level-0):** `KNeighborsRegressor`, `BaggingRegressor`, and `GradientBoostingRegressor`.
    * **Meta-Learner (Level-1):** `RidgeRegression`.

4.  **Part D: Final Analysis**
    * Compared the RMSE of all models in a summary table.
    * Analyzed the results, concluding why the best-performing ensemble model was superior by referencing the bias-variance trade-off and model diversity.

## 📈 Final Results

The **Stacking Regressor** was the best-performing model, achieving the lowest prediction error (RMSE). The results clearly show the progression from high-bias/high-variance single models to powerful, well-balanced ensembles.

| Model | RMSE | Purpose / Type |
| :--- | :---: | :--- |
| Decision Tree (max_depth=6) | 118.53 | Baseline (Single) |
| Bagging Regressor | 112.27 | Ensemble (Variance Reduction) |
| **Baseline Single Model (Best)** | **100.44** | **Linear Regression** |
| Gradient Boosting Regressor | 59.19 | Ensemble (Bias Reduction) |
| **Stacking Regressor** | **55.07** | **Ensemble (Optimal Combo)** |

## 🚀 How to Run

1.  **Requirements:**
    This project uses standard Python data science libraries. You can install them using `pip`:
    ```sh
    pip install pandas numpy scikit-learn matplotlib seaborn
    ```

2.  **Get the Data:**
    Download the [Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/Bike+Sharing+Dataset) and ensure the `hour.csv` file is in the same directory as the Jupyter Notebook.

3.  **Run the Notebook:**
    Open and run the Jupyter Notebook (`.ipynb`) cell by cell to see the full analysis, from data preprocessing to the final model comparison.