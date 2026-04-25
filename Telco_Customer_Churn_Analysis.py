"""
Telco Customer Churn Prediction model using KNN
Author: Elizabeta Marku
Description: Predict whether a telco customer will churn using KNN
"""
# ============================================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("Telco-Customer-Churn.csv")

print("\n=== Dataset Loaded ===")
print(df.head())

print("\n=== Shape ===")
print(df.shape)

print("\n=== Data Types ===")
print(df.dtypes)

print("\n=== Missing Values ===")
print(df.isna().sum())

# Visualizations
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Churn')
plt.title("Churn Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['tenure'], bins=30, kde=True)
plt.title("Tenure Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(data=df, x='Churn', y='MonthlyCharges')
plt.title("Monthly Charges vs Churn")
plt.show()


# ============================================================
# STEP 2: DATA PREPROCESSING
# ============================================================

# Fix TotalCharges — it's sometimes stored as a string with spaces
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Drop customerID — not a useful feature
df.drop(columns=['customerID'], inplace=True)

# One-hot encode all object/categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\n=== Encoded Columns ===")
print(df_encoded.columns.tolist())

# ============================================================
# STEP 3: TRAIN/TEST SPLIT
# ============================================================

X = df_encoded.drop('Churn_Yes', axis=1)
y = df_encoded['Churn_Yes']

# Stratify keeps churn ratio consistent
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\n=== Training Set Shape ===", X_train.shape)
print("=== Test Set Shape ===", X_test.shape)


# ============================================================
# STEP 4: TRAIN KNN MODEL
# ============================================================

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

print("\nKNN model trained successfully!")

# ============================================================
# STEP 5: PREDICTIONS + EVALUATION
# ============================================================

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\n=== Evaluation Metrics ===")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# ============================================================
# STEP 6: EXPERIMENT WITH DIFFERENT K VALUES
# ============================================================

k_values = [1, 3, 5, 7, 9, 11, 15]
results = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_k = knn.predict(X_test)

    results.append([
        k,
        accuracy_score(y_test, y_k),
        precision_score(y_test, y_k),
        recall_score(y_test, y_k)
    ])

results_df = pd.DataFrame(results, columns=["K", "Accuracy", "Precision", "Recall"])
print("\n=== KNN Performance for Different K Values ===")
print(results_df)

plt.figure(figsize=(8,5))
plt.plot(results_df["K"], results_df["Accuracy"], marker='o', label="Accuracy")
plt.plot(results_df["K"], results_df["Precision"], marker='o', label="Precision")
plt.plot(results_df["K"], results_df["Recall"], marker='o', label="Recall")
plt.title("KNN Performance by K Value")
plt.xlabel("K")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.show()

print("\n=== Script Completed Successfully ===")

# ============================================================
# STEP 6: EXPERIMENT WITH DIFFERENT K VALUES
# ============================================================
#The model's accuracy is 74.6% at K=5, and peaks at 76.9% with K=11. 
# However the model struggles specifically with identifying churners, which is the whole point.
#   it only catches 43% of customers who actually churn. 
#   That means it misses more than half the people you'd want to flag and retain.
#It's much better at predicting customers who stay (86% recall) than those who leave (43% recall). 
#   This is because there are way more non-churners in the dataset, so the model leans toward predicting "won't churn" by default.
#On K values — higher K (like 11) gives slightly better accuracy, 
#   but K=7 is the best balance between catching churners and not crying wolf too often.

#MOST IMPORTANT FEATURES:
#KNN doesn't rank features directly, but based on what's known about this dataset and the feature distributions you visualized:

#Contract type — month-to-month customers churn far more than those on 1 or 2 year contracts. Likely the strongest signal.
#Tenure — newer customers churn much more. The longer someone stays, the more loyal they tend to be.
#Monthly charges — higher bills correlate with more churn. Customers feeling they overpay are more likely to leave.
#Internet service type — Fiber optic customers churn more, possibly due to higher costs or competition.
#Online security & tech support — customers without these add-ons churn more, suggesting they feel less "locked in."

#RECOMMENDATIONS:
#Focus retention efforts on month-to-month customers, especially those with high monthly charges and short tenure.
#Consider offering incentives to new customers to encourage them to stay past the critical first few months.  
#Explore bundling internet services with online security or tech support to reduce churn among fiber optic customers.

#LIMITATIONS:
#KNN is a simple model and may not capture complex patterns in the data.
#The dataset is imbalanced, which can bias the model toward predicting the majority class (non-churners).
#Feature importance isn't directly provided by KNN, so we rely on domain knowledge and visualizations to infer which features matter most.
#KNN doesn't explain itself — you can't extract feature importance scores like you can with Random Forest or Logistic Regression, so the "important features" above are educated guesses rather than model outputs
#Static snapshot — the model is trained on historical data and won't adapt to changing customer behavior over time without retraining