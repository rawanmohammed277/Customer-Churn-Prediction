# Customer Churn Prediction

### Machine Learning Project | Logistic Regression, Random Forest & XGBoost

## 📌 Project Overview

Customer Churn Prediction is a Machine Learning project that aims to predict whether a customer is likely to stop using a company's products or services.

Customer churn is an important business problem because losing customers can negatively affect revenue and business growth.

This project uses historical customer data and classification algorithms to identify customers who are at risk of leaving, helping businesses make data-driven decisions and develop effective customer retention strategies.

## 🎯 Project Objectives

- Predict whether a customer is likely to churn.
- Identify customers who are at risk of leaving.
- Apply and compare different Machine Learning classification algorithms.
- Evaluate model performance using multiple evaluation metrics.
- Support business decisions through predictive analytics.

## ⚙️ Machine Learning Workflow

The project follows these main stages:

1. **Data Understanding:** Explore the dataset and understand its structure and features.
2. **Data Preprocessing:** Prepare the data for Machine Learning.
3. **Feature Engineering:** Select and prepare relevant features for model training.
4. **Model Training:** Train different classification algorithms.
5. **Model Evaluation:** Compare model performance using evaluation metrics.
6. **Model Comparison:** Analyze the results and identify the most suitable model.

## 🤖 Machine Learning Algorithms

Three classification algorithms are used in this project:

### 1. Logistic Regression
A supervised Machine Learning classification algorithm used to estimate the probability of a customer leaving a service.

It provides a baseline model and helps understand the relationship between customer features and churn probability.

### 2. Random Forest
An ensemble learning algorithm that combines multiple Decision Trees to improve prediction performance.

It can capture complex relationships between customer features and identify important factors affecting churn.

### 3. XGBoost
An advanced gradient boosting algorithm that builds decision trees sequentially.

Each new tree attempts to correct errors made by previous trees, making XGBoost a powerful algorithm for structured and tabular datasets.

## 📊 Model Evaluation

The models are evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness. |
| Precision | Measures how many predicted churn cases are actually churn cases. |
| Recall | Measures how many actual churn cases are correctly identified. |
| F1-Score | Balances Precision and Recall. |
| Confusion Matrix | Shows correct and incorrect classifications. |

The evaluation results are stored in:

`results/model_evaluation_results.csv`

Prediction probabilities are stored in:

`results/predictions_probabilities.csv`


## 📁 Repository Structure

```text
Customer-Churn-Prediction/
│
├── Forcasting_Project.ipynb
│
├── make_sample_data.py
│
├── train_models.py
│
├── models/
│   ├── logistic_regression_model.pkl
│   └── random_forest_model.pkl
│
├── results/
│   ├── model_evaluation_results.csv
│   └── predictions_probabilities.csv
│
├── README.md
│
└── LICENSE
```


## 📈 Expected Outcomes

- Predict customer churn using Machine Learning.
- Compare different classification algorithms.
- Evaluate model performance using classification metrics.
- Generate prediction probabilities.
- Help businesses identify customers who may require retention strategies.

## 🔮 Future Improvements

- Hyperparameter tuning to improve model performance.
- Feature importance analysis.
- Handling class imbalance.
- Model explainability using SHAP.
- Developing an interactive dashboard.
- Deploying the best-performing model as a web application.

## 👥 Team

Developed collaboratively as a Foracsting Analysis  project.

**GitHub Repository:** [Customer-Churn-Prediction](https://github.com/rawanmohammed277/Customer-Churn-Prediction)

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for more details.
