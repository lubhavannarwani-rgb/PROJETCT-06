# Loan Prediction System

A machine learning-powered web application for predicting loan approval status using Flask and SVM classifier.

## Features

- **Data Cleaning & Preprocessing**: Automated data cleaning with categorical encoding and feature scaling
- **Machine Learning Model**: SVM classifier trained on balanced dataset using SMOTE
- **Web Interface**: Beautiful, responsive web interface built with Bootstrap
- **Real-time Predictions**: Instant loan approval predictions with confidence scores
- **API Endpoint**: REST API for programmatic access

## Dataset

The model is trained on loan data with the following features:
- Person demographics (age, gender, education, income)
- Employment experience
- Home ownership status
- Loan details (amount, intent, interest rate)
- Credit history and score
- Previous loan defaults

## Installation

1. **Clone or download the project files**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run data cleaning and model training:**
   ```bash
   python data_cleaning.py
   python train_model.py
   ```

4. **Start the Flask application:**
   ```bash
   python app.py
   ```

5. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

## Usage

### Web Interface
1. Fill in all the required fields in the loan application form
2. Click "Predict Loan Status"
3. View the prediction result with confidence score and recommendations

### API Usage
Send a POST request to `/api/predict` with JSON data:

```json
{
    "person_age": 30,
    "person_gender": "male",
    "person_education": "Bachelor",
    "person_income": 50000,
    "person_emp_exp": 5,
    "person_home_ownership": "RENT",
    "loan_amnt": 10000,
    "loan_intent": "PERSONAL",
    "loan_int_rate": 12.5,
    "loan_percent_income": 0.2,
    "cb_person_cred_hist_length": 4,
    "credit_score": 650,
    "previous_loan_defaults_on_file": "No"
}
```

## Model Performance

- **Training Accuracy**: 90.82%
- **Test Accuracy**: 87.04%
- **Precision (Approved)**: 0.96
- **Recall (Approved)**: 0.87
- **F1-Score (Approved)**: 0.91

## Project Structure

```
LOAN_prediction/
├── app.py                      # Flask web application
├── data_cleaning.py           # Data preprocessing script
├── train_model.py             # Model training script
├── loan_data.csv              # Raw dataset
├── cleaned_loan_data.csv      # Processed dataset
├── loan_prediction_model.pkl  # Trained SVM model
├── scaler.pkl                 # Feature scaler
├── requirements.txt           # Python dependencies
├── templates/
│   ├── index.html            # Main prediction form
│   ├── result.html           # Prediction results page
│   └── error.html            # Error handling page
└── static/                   # Static assets (CSS, JS, images)
```

## Technologies Used

- **Backend**: Python Flask
- **Machine Learning**: Scikit-learn, SVM, SMOTE
- **Data Processing**: Pandas, NumPy
- **Frontend**: HTML5, CSS3, Bootstrap 5, Font Awesome
- **Model Persistence**: Joblib

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.