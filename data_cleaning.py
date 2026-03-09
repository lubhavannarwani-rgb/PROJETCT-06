import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

# Load the data
df = pd.read_csv('loan_data.csv')

# Data cleaning and preprocessing
def clean_and_preprocess_data(df):
    # Encode categorical variables
    loan_intent_dict = {
        'PERSONAL': 1, 'EDUCATION': 2, 'MEDICAL': 3,
        'VENTURE': 4, 'HOMEIMPROVEMENT': 5, 'DEBTCONSOLIDATION': 6
    }

    person_gender_dict = {
        'female': 1, 'male': 0
    }

    person_edu_dict = {
        'Master': 1, 'High School': 2, 'Bachelor': 3, 'Associate': 4, 'Doctorate': 5
    }

    person_home_ownership_dict = {
        'RENT': 1, 'OWN': 2, 'MORTGAGE': 3, 'OTHER': 4
    }

    previous_loan_defaults_dict = {
        'No': 0, 'Yes': 1
    }

    # Apply mappings
    df['loan_intent'] = df['loan_intent'].map(loan_intent_dict)
    df['person_gender'] = df['person_gender'].map(person_gender_dict)
    df['person_education'] = df['person_education'].map(person_edu_dict)
    df['person_home_ownership'] = df['person_home_ownership'].map(person_home_ownership_dict)
    df['previous_loan_defaults_on_file'] = df['previous_loan_defaults_on_file'].map(previous_loan_defaults_dict)

    return df

# Clean the data
df_cleaned = clean_and_preprocess_data(df)

# Save cleaned data
df_cleaned.to_csv('cleaned_loan_data.csv', index=False)

# Prepare features and target
X = df_cleaned.drop('loan_status', axis=1)
y = df_cleaned['loan_status']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_resampled)
X_test_scaled = scaler.transform(X_test)

# Save the scaler
joblib.dump(scaler, 'scaler.pkl')

print("Data cleaning and preprocessing completed!")
print(f"Original data shape: {df.shape}")
print(f"Cleaned data shape: {df_cleaned.shape}")
print(f"Training data shape after SMOTE: {X_train_resampled.shape}")
print(f"Test data shape: {X_test.shape}")