# 📡 ChurnSight – Customer Churn Prediction System

ChurnSight is a machine learning–powered web application that predicts whether a telecom customer is likely to churn. The system is built using the Telco Customer Churn dataset and implements a complete end-to-end data science pipeline, from model training to deployment via an interactive Streamlit interface.

---

## 🚀 Features

* 🔍 Predict customer churn (Yes/No) with probability score
* 📊 Interactive dashboard with real-time user input
* 🧠 Displays key factors influencing churn
* 📈 Model comparison and performance visualization
* ⚙️ Hyperparameter tuning using GridSearchCV & RandomizedSearchCV
* 🔁 Cross-validation using K-Fold technique
* 🧩 Ensemble learning implementation
* 🎯 Clean and modern UI built with Streamlit

---

## 🧠 Machine Learning Pipeline

* **Dataset:** Telco Customer Churn Dataset

* **Preprocessing:**

  * Handling missing values
  * Label encoding for categorical variables
  * Feature scaling using StandardScaler

* **Models Implemented:**

  * Logistic Regression
  * Decision Tree
  * Random Forest
  * Support Vector Machine (SVM)
  * K-Nearest Neighbors (KNN)
  * XGBoost (Best performing model)

* **Evaluation Metrics:**

  * Accuracy
  * Mean Squared Error (MSE)
  * Root Mean Squared Error (RMSE)

* **Validation Techniques:**

  * Holdout Method (70:30 and 80:20 splits)
  * K-Fold Cross Validation

* **Optimization:**

  * RandomizedSearchCV
  * GridSearchCV

---

## 🏆 Results

* ✅ Best Model: XGBoost
* 📈 Accuracy: ~85–86%
* 📊 ROC-AUC Score: ~0.93
* 🔁 Cross-validation Accuracy: ~85.5%

---

## 💻 Tech Stack

* Python
* scikit-learn
* XGBoost
* pandas, numpy
* Streamlit
* matplotlib

---

## 🖥️ Application Interface

The Streamlit app allows users to:

* Input customer details (services, billing, tenure, etc.)
* Predict churn probability
* View risk level (High / Low)
* Understand key reasons behind predictions
* Get actionable retention recommendations

---

## ⚠️ Important Note

The training pipeline and deployment pipeline are carefully aligned to ensure consistent feature engineering and accurate predictions.

---

## 📌 Future Improvements

* Integration of SHAP for model explainability
* Deployment on cloud (Streamlit Cloud / AWS / Render)
* Real-time API integration
* Improved feature engineering for higher accuracy

---

## 👩‍💻 Author

Riya Gawde
IT Engineering Student | Data Science Enthusiast

---

## ⭐ If you found this useful, consider giving it a star!
