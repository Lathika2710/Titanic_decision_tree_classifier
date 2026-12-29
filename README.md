# First Machine Learning Classifier

**InternCircle Data Science & AI Internship | Project 04**

## Project Overview
A beginner-friendly supervised learning project that uses a Scikit-Learn Decision Tree to classify Titanic passengers as survived or not.

## Problem Statement
Predict whether a passenger survived from their class, sex, age and fare. `survived` is the target; the rest are features. This is binary classification (0 = did not survive, 1 = survived).

## Dataset
Titanic dataset, loaded with `sns.load_dataset('titanic')` (891 rows).

| Column | Meaning |
|---|---|
| `survived` | Target: 0 = no, 1 = yes |
| `pclass` | Passenger class: 1, 2 or 3 |
| `sex` | Encoded as male = 0, female = 1 |
| `age` | Age in years |
| `fare` | Ticket fare |

`age` has 177 missing values. Those rows are removed, leaving 714.

## Technologies
Python 3.10+, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn.

## Machine Learning Workflow
Load data → explore → clean and encode → split 80:20 (stratified, `random_state=42`) → set baseline → train → predict → evaluate → study overfitting and feature importance.

## Model
`DecisionTreeClassifier(max_depth=4, random_state=42)`, fitted on the training data only. A Decision Tree predicts by asking a series of yes/no questions about the features. Limiting the depth helps control overfitting.

## Evaluation Metrics
- **Accuracy:** share of correct predictions.
- **Confusion matrix:** correct and incorrect predictions for each class.
- **MSE (supplementary):** for 0/1 predictions it equals 1 - accuracy.
- **Baseline:** accuracy from always guessing the most common class in the test set.

## Results
| Measure | Value |
|---|---|
| Training / testing records | 571 / 143 |
| Baseline accuracy | 59.44% |
| Model accuracy (test) | 79.72% |
| Improvement | 20.28 percentage points |
| MSE | 0.2028 |
| Best test depth (1 to 12) | 3 (81.12%) |

| | Predicted: did not survive | Predicted: survived |
|---|---|---|
| **Actual: did not survive** | 72 (TN) | 13 (FP) |
| **Actual: survived** | 16 (FN) | 42 (TP) |

**Feature importance:** sex 0.545, pclass 0.235, age 0.138, fare 0.082.

The model beat the baseline. Depth 3 scored highest on the test set, but the main model uses depth 4 as the project guide specifies. Since depth 3 was picked using test scores, its 81.12% is likely an optimistic estimate.

## Visualizations
![Survival distribution](images/survival_distribution.png)
![Survival by gender](images/survival_by_gender.png)
![Survival by class](images/survival_by_class.png)
![Age distribution](images/age_distribution.png)
![Fare distribution](images/fare_distribution.png)
![Confusion matrix](images/confusion_matrix.png)
![Overfitting analysis](images/overfitting.png)
![Feature importance](images/feature_importance.png)

## Limitations
- The dataset is small (143 test passengers), so results are noisy.
- Removing rows with missing ages may bias the results.
- Trees can overfit: at depth 12, training accuracy is 96.8% but test accuracy is 77.6%.
- Only four features are used.
- Accuracy alone does not show which kinds of errors occur.

This is an educational demonstration, not a historically complete explanation of passenger survival.

## Conclusion
The Decision Tree performed clearly better than the baseline, with sex and passenger class contributing most. The project shows why unseen test data, a baseline and a confusion matrix matter, and how deeper trees can fit training data without predicting new data better.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook titanic_classifier.ipynb
```
Then choose **Run All**. An internet connection is needed the first time, to download the dataset. You can also upload the notebook to Google Colab.
