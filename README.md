# Customer Churn Prediction API

A Machine Learning REST API built with Flask and Random Forest to predict customer churn using the Telco Customer Churn dataset.

## Model Performance
- **Accuracy:** 78.92%
- **Dataset:** IBM Telco Customer Churn (7,043 customers, 20 features)
- **Algorithm:** Random Forest (200 trees)

## Top Churn Indicators
1. TotalCharges
2. MonthlyCharges
3. Tenure
4. Contract Type
5. Payment Method

## API Endpoints

### Health Check
GET /

### Predict Churn
POST /predict

Request Body:
    gender, SeniorCitizen, Partner, Dependents, tenure,
    PhoneService, MultipleLines, InternetService, OnlineSecurity,
    OnlineBackup, DeviceProtection, TechSupport, StreamingTV,
    StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
    MonthlyCharges, TotalCharges

Response:
    churn: 0 or 1
    churn_probability: float between 0 and 1

## Tech Stack
- Python
- Flask
- Scikit-learn
- Pandas
- Pickle
- Gunicorn
- Render (deployment)

## Local Setup
    pip install -r requirements.txt
    python app.py
