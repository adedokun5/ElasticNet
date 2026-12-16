# ElasticNet
# Elastic Net Regression: Combining L1 and L2 Regularisation

## Project Overview

This project explores **Elastic Net Regression**, a regularised linear regression algorithm that combines the strengths of Ridge Regression (L2 regularisation) and Lasso Regression (L1 regularisation).

After studying Linear Regression, Ridge Regression, and Lasso Regression, I discovered that Lasso Regression can be unstable when selecting features, particularly when dealing with highly correlated input variables. Depending on the training data, Lasso may select one feature while eliminating another highly correlated feature.

Elastic Net addresses some of these limitations by combining L1 and L2 regularisation. This allows the model to perform automatic feature selection while encouraging correlated features to remain together in the model.

The project uses the California Housing dataset to implement Elastic Net Regression and investigate how its regularisation parameters influence model performance.

This is an educational project focused on understanding the underlying concepts, implementation, hyperparameter optimisation, and evaluation of regularised regression models.

## Learning Objectives

The primary objectives of this project are to:

- Understand the mathematical foundation of Elastic Net Regression.
- Understand how Elastic Net combines L1 (Lasso) and L2 (Ridge) regularisation.
- Understand the roles of `alpha` and `l1_ratio` in controlling regularisation.
- Understand how Elastic Net can perform automatic feature selection.
- Explore the grouping effect of L2 regularisation when dealing with correlated features.
- Understand how Elastic Net relates to ordinary Linear Regression, Ridge Regression, and Lasso Regression.
- Understand why feature scaling is important when implementing regularised regression models.
- Implement hyperparameter tuning using `ElasticNetCV` and `GridSearchCV`.
- Understand how to tune multiple hyperparameters simultaneously.
- Learn how to construct and use Scikit-learn Pipelines.
- Evaluate regression models using appropriate performance metrics.
- Understand cross-validation and learning curves for diagnosing model performance.

## Dataset

**Dataset:** California Housing Dataset

**File:** `housing.csv`

The dataset contains information about housing characteristics and geographical locations in California. The objective is to predict the median house value using the available input features.

### Dataset Description

| Attribute | Description |
|---|---|
| Initial observations | 20,640 |
| Initial columns | 10 |
| Missing values | 207 |
| Observations after cleaning | 20,433 |
| Input features after encoding | 12 |
| Target variable | `median_house_value` |

### Target Variable

`median_house_value` is the continuous numerical variable the model attempts to predict.

### Data Preprocessing

The following preprocessing operations were performed:

1. Loaded the dataset using Pandas.
2. Inspected the first five observations using `head()`.
3. Examined the dataset dimensions using `shape`.
4. Investigated descriptive statistics using `describe()`.
5. Checked for missing values using `isna().sum()`.
6. Removed rows containing missing values using `dropna()`.
7. Inspected the data types of the input variables.
8. Separated the target variable from the input features.
9. Applied One-Hot Encoding to the categorical feature `ocean_proximity` using `pd.get_dummies()`.
10. Split the dataset into training and testing sets using an 80/20 split.

The resulting dataset contained 20,433 observations and 12 numerical input features after encoding.

**Note:** This project intentionally excludes extensive Exploratory Data Analysis (EDA), outlier treatment, and advanced feature engineering because the primary objective is to understand Elastic Net Regression.

## Understanding Elastic Net Regression

Elastic Net Regression combines two regularisation techniques:

- **L1 Regularisation (Lasso):** Encourages sparsity by shrinking some coefficients exactly to zero, making automatic feature selection possible.
- **L2 Regularisation (Ridge):** Penalises large coefficients and encourages more stable coefficient estimates, particularly when input features are correlated.

By combining these techniques, Elastic Net can achieve a balance between coefficient shrinkage and feature selection.

### Important Hyperparameters

**1. Alpha (`alpha`)**

Controls the overall strength of regularisation.

- Smaller values result in weaker regularisation.
- Larger values result in stronger regularisation.
- When `alpha = 0`, the regularisation penalties disappear, resulting in ordinary Least Squares regression.

**2. L1 Ratio (`l1_ratio`)**

Controls the balance between L1 and L2 regularisation.

- `l1_ratio = 1`: Equivalent to Lasso regularisation.
- `l1_ratio = 0`: Equivalent to Ridge regularisation.
- `0 < l1_ratio < 1`: Combines both regularisation techniques.

Understanding and optimising these parameters is essential to obtaining a well-performing Elastic Net model.

## Model Implementation

The project follows these major implementation stages:

### 1. Data Preparation

- Load and inspect the California Housing dataset.
- Handle missing observations.
- Separate input features and target variable.
- Encode categorical variables.
- Split the dataset into training and testing sets.

### 2. Feature Scaling

Implemented `StandardScaler` to standardise input features before fitting the Elastic Net model.

Feature scaling is particularly important for regularised regression because the regularisation penalties operate on coefficient magnitudes. Features with significantly different scales can otherwise influence the regularisation process unevenly.

### 3. Hyperparameter Tuning

Two hyperparameter optimisation techniques were investigated:

**ElasticNetCV**

Used to identify suitable values for `alpha` and `l1_ratio` through cross-validation.

**GridSearchCV**

Used to systematically evaluate combinations of `alpha` and `l1_ratio` using a predefined parameter grid.

Both approaches were implemented using Scikit-learn Pipelines to ensure that feature scaling was performed correctly within the cross-validation process.

### 4. Model Training

The selected hyperparameters were used to train the final Elastic Net Regression model.

The model was implemented using:

- `ElasticNet`
- `StandardScaler`
- `Pipeline`

The trained model's coefficients, intercept, and number of iterations were also examined.

### 5. Model Evaluation

The model was evaluated using the following regression metrics:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R²)

Performance was examined on both the training and testing datasets.

### 6. Model Diagnostics

The following diagnostic techniques were explored:

**Cross-Validation**

Used to investigate how consistently the model performs across different training and validation folds.

**Learning Curve**

Used to examine how training and validation performance change as more training observations are introduced.

The learning curve also helps investigate potential underfitting and overfitting.

## Key Findings and Observations

Some of the important findings from this project include:

1. Elastic Net combines the coefficient-shrinking properties of Ridge Regression with the feature-selection capabilities of Lasso Regression.
2. The L2 component encourages the grouping of correlated features, helping address some of Lasso's feature-selection instability.
3. Elastic Net has two important hyperparameters, `alpha` and `l1_ratio`, which can be optimised simultaneously.
4. `GridSearchCV` can become computationally expensive when evaluating many combinations of hyperparameters across multiple cross-validation folds.
5. Both `ElasticNetCV` and `GridSearchCV` identified the same optimal hyperparameter combination within the search space used in this experiment.
6. The final model retained all input features rather than eliminating any coefficients.
7. Cross-validation indicated relatively consistent performance across the evaluated folds.
8. The learning curve suggested that the model's validation performance did not improve significantly as more training data was introduced, raising the possibility of underfitting.

These observations reinforced the importance of combining model evaluation metrics with diagnostic techniques instead of relying on a single performance score.

## Technologies and Libraries

The project was implemented using Python and the following libraries:

| Library | Purpose |
|---|---|
| Pandas | Data loading and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Scikit-learn | Model implementation and evaluation |

### Scikit-learn Modules

- `sklearn.linear_model`: ElasticNet, ElasticNetCV
- `sklearn.model_selection`: train_test_split, GridSearchCV, cross_val_score, learning_curve, KFold
- `sklearn.preprocessing`: StandardScaler
- `sklearn.pipeline`: Pipeline
- `sklearn.metrics`: mean_squared_error, mean_absolute_error, root_mean_squared_error, r2_score

Open `elastic_net_regression.ipynb` to explore the implementation, experiments, and findings.

## Project Limitations

Although this project provides an opportunity to understand Elastic Net Regression, some limitations should be acknowledged:

- Extensive Exploratory Data Analysis was not performed.
- Outlier detection and treatment were excluded.
- Advanced feature engineering was not explored.
- The model was not optimised for production deployment.
- Additional diagnostic investigations would be necessary to establish the underlying cause of the suspected underfitting.
- The project focuses on learning and experimentation rather than building a production-ready housing price prediction system.

## Future Improvements

Potential areas for further investigation include:

- Exploring nonlinear relationships using Polynomial Regression.
- Investigating feature interactions.
- Performing more extensive residual analysis.
- Comparing Elastic Net with other regression algorithms.
- Investigating feature selection and coefficient stability.
- Exploring additional feature engineering techniques.

## Conclusion

This project strengthened my understanding of regularised regression by demonstrating how L1 and L2 regularisation can work together to address some of the limitations of using either technique independently.

Moving from Linear Regression to Ridge, Lasso, and finally Elastic Net has helped me appreciate the mathematical reasoning behind regularisation, the importance of hyperparameter optimisation, and the role of model diagnostics in machine learning.

**This is part of my continuous journey towards mastering Machine Learning, Data Mining, Optimisation, and Artificial Intelligence.**

## Author

**Adedokun Julius Ayobami**

- Medium: [From Lasso to Elastic Net: Understanding the Power of Combining L1 and L2 Regularisation](https://medium.com/@adedokunjuliusayobami/from-lasso-to-elastic-net-understanding-the-power-of-combining-l1-and-l2-regularisation-2e68aed93708)

---

*Learning Machine Learning, one algorithm at a time.*
