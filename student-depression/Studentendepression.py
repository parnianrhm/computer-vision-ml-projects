#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 26 18:39:40 2026

@author: parnian
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import re
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, f1_score, accuracy_score, roc_auc_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier

#%%
# load the dataset
data = pd.read_csv("student_depression_dataset.csv")

print(data.head(5))

data.info()
data.shape
#%%

# data cleaning and preprocessing
# for our analysis, we need to ensure that:
    # the target column (depression) is nummeric
    # categorical variables are either encoded or marked as such
    # nummeric columns stored as objects (like sleep duration) are converted

# convert float64 into int. 
data['Depression'] = data['Depression'].astype(int)

# Check for leading/trailing spaces in categorical values
print(data['Gender'].value_counts())
#%%
num_cols = ['Age', 'Academic Pressure', 'Work Pressure', 'CGPA',
            'Study Satisfaction', 'Job Satisfaction', 'Work/Study Hours']

cat_cols = ['Gender', 'City', 'Profession',
            'Degree', 'Have you ever had suicidal thoughts ?', 
            'Family History of Mental Illness']
# order important: 'Dietary Habits', 'Financial Stress', Degree
for col in cat_cols:
    data[col] = data[col].astype('category')
    
# checking unique values in some columns to decide cleaning strategy
#print(data["Sleep Duration"].unique())
#print(data['City'].unique())
for col in data.select_dtypes(include=['object', 'category']).columns:
    print(f"\n--- {col} ---")
    print(data[col].unique())
#%%

# Define a function to extract numeric hours from Sleep Duration column
def extract_hours(s):
    # Find a number (including decimals)
    match = re.search(r"(\d+(\.\d+)?)", str(s))
    return float(match.group(1)) if match else np.nan

data['Sleep Duration'] = data['Sleep Duration'].apply(extract_hours)

# Convert Financial Stress to categorical if it represents levels (e.g., Low, Medium, High)
data['Financial Stress'] = data['Financial Stress'].astype('category')



# checking for missing values 
#print(data.isnull()) # Count missing values in each column
print(data.isnull().sum()) # 18 missing values in sleep duration. so impute them with the median
data['Sleep Duration'].dtype

median_sleep = data['Sleep Duration'].median()
data['Sleep Duration'] = data['Sleep Duration'].fillna(median_sleep)

data['Sleep Duration'] = data['Sleep Duration'].fillna(
    data['Sleep Duration'].median()
)

print(data['Sleep Duration'].isnull().sum())

for col in data.select_dtypes(include='object').columns:
    data[col] = data[col].astype(str).str.strip().str.replace("'", "").str.replace('"', '')
    
print(data['City'].unique())
# prepare data for modeling

drop_cols = ['id', 'City']
data_clean = data.drop(columns=drop_cols)

# Convert Financial Stress to numeric values
data_clean['Financial Stress'] = pd.to_numeric(data_clean['Financial Stress'], errors='coerce')
data_clean['Financial Stress'] = data_clean['Financial Stress'].fillna(data_clean['Financial Stress'].median()).astype(int)

# Encode binary categorical variables
binary_map = {'Yes': 1, 'No': 0}

binary_cols = [
    'Have you ever had suicidal thoughts ?',
    'Family History of Mental Illness'
]

for col in binary_cols:
    data_clean[col] = (
        data_clean[col]
        .astype(str)
        .str.strip()
        .map(binary_map)
    )

#one-hot encoding for other categoricals
onehot_cols = ['Gender', 'Profession', 'Degree', 'Dietary Habits']
onehot_cols = [c for c in onehot_cols if c in data_clean.columns] # Keep only columns that exist in the dataset
data_clean = pd.get_dummies(data_clean, columns=onehot_cols, drop_first=True) 

data_clean.info()
print(data_clean.isnull().sum()) 

data_clean[['Age', 'Sleep Duration', 'CGPA']].describe()

bool_cols = data_clean.select_dtypes(include='bool').columns

#%%
# correlation analysis
data_corr = data_clean.copy()
data_corr[bool_cols] = data_corr[bool_cols].astype(int)

# Correlation analysis
corr_with_dep = data_corr.corr(numeric_only=True)['Depression'].sort_values(ascending=False)
print(corr_with_dep)

print("Top positive correlations:")
print(corr_with_dep.head(15))

print("\nTop negative correlations:")
print(corr_with_dep.tail(15))

top_cols = corr_with_dep.abs().sort_values(ascending=False).head(15).index
plt.figure(figsize=(10,6))
sns.heatmap(data_corr[top_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap (Top 15 related to Depression)")
plt.show()

#%%

# standardizing numerical features 
num_features = [
    'Age',
    'Academic Pressure',
    'Work Pressure',
    'CGPA',
    'Study Satisfaction',
    'Job Satisfaction',
    'Sleep Duration',
    'Work/Study Hours',
    'Financial Stress'
]

scaler = StandardScaler()

data_scaled = data_clean.copy()
data_scaled[num_features] = scaler.fit_transform(data_clean[num_features])

#%%

# check class distribution (important for metric choice)
y_full = data_scaled['Depression']

print("Class distribution (counts):")
print(y_full.value_counts())

print("\nClass distribution (percentages):")
print(y_full.value_counts(normalize=True))

#%%
# train/test split
X = data_scaled.drop(columns=['Depression'])
y = data_scaled['Depression']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# logistic regression model
logreg = LogisticRegression(max_iter=2000, n_jobs=-1)
logreg.fit(X_train, y_train)

pred_lr = logreg.predict(X_test)
proba_lr = logreg.predict_proba(X_test)[:, 1]

print("LogReg Accuracy:", accuracy_score(y_test, pred_lr))
print("LogReg F1:", f1_score(y_test, pred_lr))
print("LogReg ROC-AUC:", roc_auc_score(y_test, proba_lr))
print(classification_report(y_test, pred_lr))

#%%
coef_df = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': logreg.coef_[0]
})

coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()

coef_df = coef_df.sort_values(by='Abs_Coefficient', ascending=False)

print(coef_df)

#%%
cm = confusion_matrix(y_test, pred_lr)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")

plt.title("Confusion Matrix – Logistic Regression")
plt.tight_layout()
plt.show()

#%%

# random forest
rf = RandomForestClassifier(
    n_estimators=400,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)
proba_rf = rf.predict_proba(X_test)[:, 1]

print("RF Accuracy:", accuracy_score(y_test, pred_rf))
print("RF F1:", f1_score(y_test, pred_rf))
print("RF ROC-AUC:", roc_auc_score(y_test, proba_rf))
print(classification_report(y_test, pred_rf))
#%%
cm_rf = confusion_matrix(y_test, pred_rf)

disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf)
disp_rf.plot(cmap="Greens")

plt.title("Confusion Matrix – Random Forest")
plt.tight_layout()
plt.show()

#%%
svm = SVC(
    kernel='rbf',
    C=1.0,
    probability=True,
    random_state=42
)

svm.fit(X_train, y_train)

pred_svm = svm.predict(X_test)
proba_svm = svm.predict_proba(X_test)[:, 1]

print("SVM Accuracy:", accuracy_score(y_test, pred_svm))
print("SVM F1:", f1_score(y_test, pred_svm))
print("SVM ROC-AUC:", roc_auc_score(y_test, proba_svm))
print(classification_report(y_test, pred_svm))

#%%
results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "SVM"],
    "Accuracy": [0.8439, 0.8405, 0.8412],
    "F1-Score": [0.8685, 0.8662, 0.8674],
    "ROC-AUC": [0.9178, 0.9149, 0.9130]
})

print(results)
#%%
# Cross-validation for Logistic Regression (F1-Score)
cv_scores_log = cross_val_score(
    logreg,
    X,
    y,
    cv=5,
    scoring='f1'
)

print("5-Fold CV F1 for Logistic Regression:", cv_scores_log)
print("Mean CV F1 for Logistic Regression:", cv_scores_log.mean())
#%%
# Cross-validation for Random Forest (F1-Score)
cv_scores_rf = cross_val_score(
    rf,
    X,
    y,
    cv=5,
    scoring='f1'
)

print("5-Fold CV F1 for Random Forest:", cv_scores_rf)
print("Mean CV F1 for Random Forest:", cv_scores_rf.mean())
