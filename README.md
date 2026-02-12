
---

# Customer Churn Prediction ML Project

An end-to-end machine learning project that predicts customer churn using advanced modeling techniques, structured data analysis, and an interactive web interface.

---

## Project Overview

This project demonstrates:

* Data preprocessing and feature engineering
* Implementation of multiple machine learning models (Random Forest, XGBoost, LightGBM, Neural Networks)
* Model evaluation, comparison, and performance optimization
* Data visualization and interpretability analysis
* Deployment using a Streamlit-based web application

The objective is to identify customers at risk of churn and provide actionable insights for business decision-making.

---

## Features

* Automated data preprocessing pipeline
* Feature importance and model interpretability analysis
* Benchmarking and comparison of multiple ML models
* Hyperparameter tuning for performance optimization
* Interactive dashboard built with Streamlit
* Comprehensive reporting with visualizations

---

## Dataset

The project uses a structured synthetic customer churn dataset containing features such as:

* Customer demographics
* Service usage patterns
* Subscription and contract details
* Billing and payment information
* Customer support interactions

This dataset is used for demonstration and model experimentation purposes.

---

## Technologies Used

* Python 3.8+
* Scikit-learn
* XGBoost
* LightGBM
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Plotly
* Streamlit

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/customer-churn-ml.git
cd customer-churn-ml
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Train models:

```bash
python train_models.py
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

For exploratory analysis, open:

```
churn_analysis.ipynb
```

---

## Model Performance

The best-performing models achieved:

* Accuracy: greater than 85%
* Precision: greater than 82%
* Recall: greater than 80%
* F1-Score: greater than 81%
* ROC-AUC: greater than 0.88

Tree-based ensemble models (Random Forest and Gradient Boosting variants) showed the strongest overall performance.

---

## Key Insights

* Contract type and tenure are strong churn indicators
* Higher monthly charges correlate with increased churn probability
* Frequent customer support interactions can signal churn risk
* Risk-based segmentation enables targeted retention strategies

---

## Project Structure

```
│── data/
│── models/
│── notebooks/
│── train_models.py
│── app.py
│── requirements.txt
│── README.md
```

---

## Future Improvements

* Cross-validation with stratified K-fold
* SHAP-based model explainability
* REST API deployment
* Docker containerization
* CI/CD integration

---
