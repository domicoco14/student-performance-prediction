# Student Performance — EDA, Feature Engineering & Pass/Fail Prediction

An end-to-end data analysis and machine learning project exploring what factors influence student academic performance, using the UCI Student Performance dataset. The project moves from raw data through exploratory analysis, feature engineering, and model building to predict whether a student will pass or fail.

## Dataset

[Student Performance Dataset (UCI Machine Learning Repository)](https://archive.ics.uci.edu/dataset/320/student+performance) — student-level data from Portuguese secondary schools, covering demographics, family background, study habits, and grades (G1, G2, G3).

## Project Structure

| Notebook | Focus |
|----------|-------|
| `DAY_6.ipynb` | Exploratory Data Analysis |
| `DAY_7.ipynb` | Feature Engineering |
| `DAY_8.ipynb` | Encoding, Feature Selection & Baseline Model |
| `DAY_9.ipynb` | Hyperparameter Tuning & Prediction |

---

### Exploratory Data Analysis
Derived a `Pass`/`Fail` target from final grade (G3, pass threshold ≥10) and explored how it related to other variables. Key insights:
- **Female students performed better than male students** overall
- **Absences** showed a visible relationship with pass/fail outcomes
- **Internet access at home** was associated with better performance
- **Parental education** (mother's and father's) correlated with pass rate
- A correlation matrix was used to identify which numeric features were most related to final grades

### Feature Engineering
Built new features to capture patterns not present in the raw columns:
- `grade_improved` — whether a student's grade rose from G1 to G2
- `has_failed_before` — flag for prior class failures
- `parent_edu_avg` — average of mother's and father's education level
- `social_life` — combined score from "going out" and "free time" ratings
- `age_group` — binned age categories (young / mid / old)

### Encoding, Feature Selection & Baseline Model
Encoded categorical variables (sex, address, parental status, age group) into dummy variables, mapped binary yes/no columns (school support, family support, internet, romantic relationship, etc.) to 0/1, and dropped non-predictive columns. Checked pass rate across each candidate feature before finalizing the feature set. Built a baseline **Logistic Regression** model inside a scikit-learn pipeline (with `StandardScaler`), trained on an 80/20 train-test split, and evaluated using a classification report and confusion matrix.

### Hyperparameter Tuning & Prediction
Tuned the Logistic Regression model using `GridSearchCV` across regularization strength (`C`) and solver options, comparing cross-validation score against test-set performance to check for overfitting. The final model was saved with `joblib` and tested against a mock set of new student records to generate pass/fail predictions, visualized with a distribution plot of predicted outcomes.

## Tools & Libraries
`Python` · `Pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` (Pipeline, StandardScaler, LogisticRegression, GridSearchCV) · `joblib`

## What This Project Demonstrates
- Deriving a meaningful target variable from raw data
- Exploratory analysis that directly informs which features to engineer
- Feature engineering grounded in real patterns, not guesswork
- Building and evaluating a classification model inside a reusable pipeline
- Hyperparameter tuning and checking for overfitting using train/test and cross-validation scores
- Applying a saved model to new, unseen data to generate predictions

---
*Part of a personal data analysis and machine learning practice series.*
