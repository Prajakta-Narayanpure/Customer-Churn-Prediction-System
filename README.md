# 📉 Customer Churn Prediction System
## Steps
customer_churn_ml/
│── app.py
│── train_model.py
│── churn_model.pkl
│── requirements.txt
│── README.md
│── data/
│    └── churn.csv


## 📌 Overview
An end-to-end machine learning project that predicts customer churn using Random Forest and deploys an interactive web app using Streamlit.

## 🚀 Features
- Customer churn prediction with probability
- Full customer input form
- Feature importance visualization
- Clean ML pipeline
- Deployed Streamlit application

## 🛠️ Tech Stack
- Python
- Pandas & NumPy
- Scikit-learn
- Streamlit
- Joblib

## 📂 Dataset
Telco Customer Churn Dataset containing customer demographics, services, and billing information.

## ▶️ How to Run Locally
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
