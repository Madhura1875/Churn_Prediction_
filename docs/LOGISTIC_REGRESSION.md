# Logistic Regression for Customer Churn Prediction

## 1. Introduction

Logistic Regression is a supervised machine learning algorithm used for classification problems. In this project, it is included as one of the models for predicting customer churn.

Customer churn refers to customers discontinuing a service or subscription. The objective is to estimate the probability that a customer will leave so that the business can identify customers who may need retention support.

Since the target variable has two classes:
- `0` – Customer does not churn
- `1` – Customer churns

Logistic Regression is suitable for this binary classification task.

## 2. How Logistic Regression Works

Logistic Regression calculates a weighted combination of input features and converts the result into a probability using the sigmoid function.

The sigmoid function is:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

Where:

- \(z\) is the weighted sum of input features.
- \(e\) is the mathematical constant.
- The output is a probability between 0 and 1.

For example, a predicted probability of `0.80` indicates an estimated 80% probability of churn.

For the model comparison in this project, a probability threshold of `0.5` is used:
- Probability greater than or equal to 0.5: predicted churn.
- Probability below 0.5: predicted non-churn.

## 3. Input Features

The project uses the IBM Telco Customer Churn dataset.

Customer information includes features such as:

- Tenure – How long the customer has used the service.
- MonthlyCharges – Monthly amount paid by the customer.
- TotalCharges – Total amount charged.
- Contract – Type of customer contract.
- InternetService – Internet service subscribed to.
- PaymentMethod – Customer's payment method.
- TechSupport – Whether technical support is included.

These features help the model identify patterns associated with customer churn.

## 4. Preprocessing Used in the Project

Before training the models, the project applies preprocessing to prepare the dataset.

1. **Numerical feature scaling:** `StandardScaler` is used to standardize numerical features.
2. **Categorical encoding:** `OneHotEncoder` converts categorical values into numerical representations.
3. **Class imbalance handling:** SMOTE is applied to the training data to address the imbalance between churn and non-churn customers.
4. **Pipeline:** Preprocessing, SMOTE, and the classifier are combined into a pipeline.

This allows the same preprocessing and training workflow to be applied consistently during model comparison.

## 5. Logistic Regression Implementation

The project imports Logistic Regression from Scikit-learn:

```python
from sklearn.linear_model import LogisticRegression
```

The model is initialized as:

```python
LogisticRegression(max_iter=1000)
```

The `max_iter=1000` parameter allows the optimization process up to 1,000 iterations to help the model converge during training.

In the model comparison workflow, Logistic Regression is included alongside Random Forest and XGBoost.

The pipeline is constructed using preprocessing, SMOTE, and the classifier:

```python
pipe = Pipeline([
    ("pre", pre),
    ("smote", SMOTE(random_state=42)),
    ("clf", clf)
])
```

The pipeline is trained on the training data and evaluated on the held-out test data.

## 6. Model Evaluation

The project compares the models using the following evaluation metrics:

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | How many predicted churn customers actually churned |
| Recall | How many actual churn customers were identified |
| F1-score | Balance between precision and recall |
| ROC-AUC | How well the model distinguishes between the two classes |

These metrics are important because identifying customers who may leave is a key objective of churn prediction.

The project uses a stratified 80:20 train-test split with `random_state=42` for model comparison.

## 7. Advantages of Logistic Regression

- Simple and easy to understand.
- Suitable for binary classification.
- Produces probability-based predictions.
- Computationally efficient for many classification problems.
- Provides a useful baseline for comparing more complex models.

## 8. Limitations

- It may not capture complex non-linear relationships effectively.
- Its performance can be affected by highly correlated input features.
- It may perform less effectively when the relationship between features and the target is complex.

## 9. Role in Customer Churn Prediction

Within this project, Logistic Regression serves as one of the three classification algorithms evaluated for predicting customer churn.

Its predicted probabilities can help identify customers who may be at risk of leaving. These predictions support further analysis and retention planning.

The model comparison also includes Random Forest and XGBoost to evaluate different approaches to the same classification problem.

## 10. Conclusion

Logistic Regression provides an interpretable baseline for the Customer Churn Prediction project. By estimating the probability of churn from customer information, it helps demonstrate how machine learning can support customer retention decisions.

Comparing Logistic Regression with Random Forest and XGBoost provides a broader evaluation of classification approaches for the churn prediction task.

---

**Project:** Customer Churn Prediction & Attrition Analysis  
**Documentation contribution:** Logistic Regression methodology and its role in the project
