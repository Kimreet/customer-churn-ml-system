
# Customer Churn Prediction – Mini Production ML System

## 1. Project Overview

This project develops a machine learning system to predict customer churn using the IBM Telco Customer Churn dataset.

The objective is to identify customers who are likely to discontinue their services so that businesses can take proactive customer retention measures.

The project covers the complete machine learning lifecycle, including data preparation, exploratory data analysis, model development, evaluation, REST API deployment, automated testing, and monitoring.

## 2. Dataset

- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Total original columns: 21
- Target variable: Churn
- Positive class: Yes
- Negative class: No

The customerID column was excluded from model training because it is an identifier rather than a predictive feature.

## 3. Technologies Used

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- FastAPI
- Pydantic
- Uvicorn
- Joblib
- Requests
- SciPy

## 4. Project Structure

```text
customer_churn_ml_system/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── splits/
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── artifacts/
│   └── churn_pipeline.joblib
│
├── src/
│   ├── data_pipeline.py
│   ├── split_data.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── threshold_tuning.py
│   └── evaluate_model.py
│
├── serving/
│   └── app.py
│
├── monitoring/
│   ├── drift_monitoring.py
│   └── performance_monitoring.py
│
├── tests/
│   ├── test_api.py
│   └── test_edge_cases.py
│
├── README.md
└── requirements.txt
```

## 5. Model Development

The dataset was divided using stratified sampling:

- Training: 70%
- Validation: 15%
- Testing: 15%

A preprocessing pipeline was developed using:

- Median imputation and standard scaling for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.

The following models were evaluated:

1. Dummy Classifier (baseline)
2. Logistic Regression
3. Random Forest Classifier

Logistic Regression was selected based on its highest validation PR-AUC.

Class imbalance was addressed using class-weighted learning.

The classification threshold was tuned using validation data, with 0.55 selected based on the highest validation F1 score.

## 6. Final Model Performance

The selected Logistic Regression model achieved the following results on the independent test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 0.7644 |
| Precision | 0.5417 |
| Recall | 0.7402 |
| F1 Score | 0.6256 |
| ROC-AUC | 0.8447 |
| PR-AUC | 0.6588 |

Selected classification threshold: 0.55.

## 7. API Deployment

A REST API was developed using FastAPI.

Available endpoints:

### Health Check

```http
GET /health
```

Checks whether the application and trained model are available.

### Churn Prediction

```http
POST /predict
```

Accepts customer information and returns:

- Churn prediction
- Churn probability
- Classification threshold

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## 8. Testing

Automated API tests cover:

- Health endpoint functionality.
- Successful customer churn prediction.
- Invalid numerical inputs.
- Missing required fields.
- Invalid categorical values.
- Extreme numerical values.

All three API tests and all four edge-case tests passed.

## 9. Monitoring

### Data Drift Monitoring

Population Stability Index (PSI) was calculated for:

- Tenure: 0.0067
- MonthlyCharges: 0.0124
- TotalCharges: 0.0099

No significant drift was detected in the simulated comparison between training and validation data.

### API Performance Monitoring

The FastAPI prediction endpoint was benchmarked using 100 consecutive HTTP POST requests. Each request was measured from the client side to capture the end-to-end API response time.

| Performance Metric | Result |
|---|---:|
| Total Requests | 100 |
| Successful Requests | 100 |
| Failed Requests | 0 |
| Mean Latency | 57.73 ms |
| P50 Latency | 38.91 ms |
| P95 Latency | 85.98 ms |
| P99 Latency | 614.25 ms |
| Error Rate | 0.00% |
| Approximate Throughput | 17.32 requests/second |

All 100 requests completed successfully, resulting in a 0% error rate. The P95 latency was 85.98 ms, indicating that 95% of requests were processed within approximately 86 ms. The higher P99 latency of 614.25 ms indicates occasional slow requests and highlights the importance of monitoring tail latency in production environments.

These results provide a baseline for evaluating API responsiveness and identifying performance degradation during future deployments.

## 10. How to Run the Project

### Step 1: Create and activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 3: Start the API

```powershell
uvicorn serving.app:app --reload
```

### Step 4: Open API documentation

```text
http://127.0.0.1:8000/docs
```

### Step 5: Run automated API tests

```powershell
python tests/test_api.py
```

### Step 6: Run edge-case tests

```powershell
python tests/test_edge_cases.py
```

### Step 7: Run drift monitoring

```powershell
python monitoring/drift_monitoring.py
```

### Step 8: Run performance monitoring

```powershell
python monitoring/performance_monitoring.py
```

## 11. Limitations and Future Improvements

- The current dataset is a historical sample and may not represent current customer behaviour.
- Drift monitoring currently uses validation data as simulated incoming data.
- PSI monitoring currently covers selected numerical features.
- Performance benchmarking measures local model inference rather than full production API latency.
- Additional monitoring, automated retraining, cloud deployment, authentication, and production logging can be introduced in future versions.

## 12. Conclusion

This project demonstrates the development of an end-to-end machine learning system for customer churn prediction. It combines data preparation, model training, evaluation, REST API deployment, input validation, automated testing, and monitoring.

The implementation provides a foundation for a production-oriented ML workflow and demonstrates how a trained model can be integrated into an accessible prediction service.
