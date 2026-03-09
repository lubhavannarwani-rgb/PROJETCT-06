import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib

# Load cleaned data
df = pd.read_csv('cleaned_loan_data.csv')

# Prepare features and target
X = df.drop('loan_status', axis=1)
y = df['loan_status']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Load the scaler
scaler = joblib.load('scaler.pkl')

# Scale the features
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# Train SVM model
svm_model = SVC(kernel='rbf', random_state=42, probability=True)
svm_model.fit(X_train_scaled, y_train_resampled)

# Make predictions
y_pred = svm_model.predict(X_test_scaled)

# Evaluate the model
train_accuracy = svm_model.score(X_train_scaled, y_train_resampled)
test_accuracy = svm_model.score(X_test_scaled, y_test)

print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the model
joblib.dump(svm_model, 'loan_prediction_model.pkl')

print("Model training completed and saved!")