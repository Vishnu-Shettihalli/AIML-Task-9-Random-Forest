# Credit Card Fraud Detection using Random Forest

## 📌 Overview
This project focuses on detecting fraudulent credit card transactions using machine learning techniques.  
The primary objective is to handle a **highly imbalanced dataset** and build a robust fraud detection model using **ensemble learning**.

A baseline Logistic Regression model was first trained for comparison, followed by a Random Forest classifier to improve fraud detection performance.

---

## 📂 Dataset
- **Source:** Kaggle – Credit Card Fraud Dataset
- **Description:**  
  The dataset contains anonymized credit card transactions, where:
  - `Class = 0` → Non-Fraud  
  - `Class = 1` → Fraud  
- The dataset is extremely imbalanced, with fraudulent transactions forming a very small percentage of the total data.
- Dataset excluded due to size constraints; available on Kaggle.

---

## 🛠 Tools & Libraries Used
- Python  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib, Seaborn  
- Joblib  

---

## 🧠 Project Workflow

### 1. Data Exploration & Imbalance Analysis
- Loaded the dataset and inspected structure and data types
- Analyzed fraud vs non-fraud distribution
- Visualized class imbalance to highlight the skewed nature of the data

### 2. Data Preparation
- Separated features (`X`) and target (`y`)
- Verified absence of non-useful identifiers
- Prepared data for modeling without data leakage

### 3. Stratified Train-Test Split
- Performed an 80–20 split using stratification
- Ensured fraud ratio remained consistent in both training and test sets

### 4. Baseline Model – Logistic Regression
- Trained Logistic Regression as a reference model
- Evaluated using precision, recall, and F1-score instead of accuracy
- Observed low fraud recall due to class imbalance

### 5. Random Forest Model
- Trained Random Forest with `n_estimators = 100`
- Achieved improved recall and F1-score for fraud detection
- Compared performance against baseline model

### 6. Feature Importance Analysis
- Extracted feature importances from Random Forest
- Visualized top contributing features to understand fraud indicators

### 7. Model Saving
- Saved the trained Random Forest model using Joblib
- Enables reuse and future deployment without retraining

---

## 📊 Evaluation Metrics
Due to the imbalanced nature of the dataset:
- **Accuracy was not used**
- Focus was placed on:
  - Precision
  - Recall
  - F1-score  

These metrics better reflect fraud detection performance.

---

## 📁 Project Structure
```
AIML TASK-9/
│
├── datasets/
│ └── creditcard.csv
│
├── notebooks/
│ └── fraud_detection_rf.ipynb
│
├── models/
│ └── random_forest_model.pkl
│
├── outputs/
│ ├── feature_importance.png
│ └── evaluation_report.txt
│
├── Report.txt
└── README.md
```

---

## 🎯 Key Learnings
- Importance of handling imbalanced datasets
- Why accuracy is misleading in fraud detection
- How ensemble models outperform linear models
- Practical use of Random Forest and feature importance
- Saving models for real-world reuse

---

## ✅ Conclusion
This project demonstrates a structured and practical approach to fraud detection using ensemble learning.  
By combining proper evaluation metrics, baseline comparison, and model interpretability, the solution aligns well with real-world machine learning practices.
