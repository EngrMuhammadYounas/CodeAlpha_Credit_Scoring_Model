import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
import zipfile
import os

# --- 1. SETTING THE THEME ---
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# --- 2. DATA LOADING & DEEP CLEANING ---
# Ensure you have 'credit_risk_dataset.csv' in your directory

# Unzip the Credit.zip file first
zip_file_path = '/content/Credit.zip'
extraction_path = '/content/'

with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
    zip_ref.extractall(extraction_path)

print(f" Extracted all files from {zip_file_path} to {extraction_path}")

try:
    df = pd.read_csv(os.path.join(extraction_path, 'credit_risk_dataset.csv'))
    print(" Dataset Loaded Successfully.")
except FileNotFoundError:
    print(" Error: Dataset file not found. Please check the filename.")

# Debugging: Print columns to check for 'person_age' and 'person_income'
print("DataFrame Columns:", df.columns)

# Observation: Financial data often has outliers that skew the model
# Removing extreme outliers in Age and Income for a 'Careful' analysis
df = df[df['age'] < 90]
df = df[df['annual_income'] < 1000000]

# Handling missing values with Median (More robust than Mean for financial data)
# Removed lines for 'person_emp_length' and 'loan_int_rate' as these columns do not exist in the dataset.
# If there are other columns you'd like to impute, please specify.

# --- 3. PROFESSIONAL EXPLORATORY PLOTS ---
# Visualizing the Target Variable Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='credit_risk', data=df, palette='viridis', hue='credit_risk', legend=False)
plt.title('Distribution of Credit Risk (0: Safe, 1: Default)')
plt.show()

# --- 4. DATA PREPARATION ---
le = LabelEncoder()
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop('credit_risk', axis=1)
y = df['credit_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 5. MODELING (RANDOM FOREST) ---
# Professional tuning: using class_weight='balanced' because default
model = RandomForestClassifier(random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()
df = df.drop(columns=['loan_default_history'])
print(" 'loan_default_history' column removed to prevent data leakage.")

# Re-check columns to confirm removal
print("Updated DataFrame Columns:", df.columns)
X = df.drop('credit_risk', axis=1)
y = df['credit_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(" Data re-prepared: features and target separated, split into training/testing sets, and scaled.")
model = RandomForestClassifier(random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("" \
" Random Forest Classifier retrained on the cleaned dataset.") 
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show() 
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Get feature importances from the retrained model
feature_importances = model.feature_importances_
feature_names = X.columns # Use the columns from the pre-scaled X DataFrame for correct names

# Create a DataFrame for better visualization
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values(by='Importance', ascending=False)

# Ensure the 'plots' directory exists
os.makedirs('plots', exist_ok=True)

plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importances from Random Forest Classifier')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('plots/feature_importance.png') # Save the plot
plt.show()
