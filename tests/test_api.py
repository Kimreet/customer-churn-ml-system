
import requests

BASE_URL = "http://127.0.0.1:8000"

# Sample customer data
sample_customer = {
    "SeniorCitizen": 0,
    "tenure": 2,
    "MonthlyCharges": 70.5,
    "TotalCharges": 141.0,
    "gender": "Female",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
}


def test_health_endpoint():
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    print("Health endpoint test: PASSED")


def test_prediction_endpoint():
    response = requests.post(
        f"{BASE_URL}/predict",
        json=sample_customer
    )
    assert response.status_code == 200

    result = response.json()
    assert result["churn_prediction"] in ["Yes", "No"]
    assert 0 <= result["churn_probability"] <= 1

    print("Prediction endpoint test: PASSED")
    print("Prediction response:", result)


def test_invalid_input():
    invalid_customer = sample_customer.copy()
    invalid_customer["SeniorCitizen"] = 5

    response = requests.post(
        f"{BASE_URL}/predict",
        json=invalid_customer
    )

    assert response.status_code == 422
    print("Invalid input validation test: PASSED")


if __name__ == "__main__":
    print("\nRUNNING API TESTS")
    print("=" * 40)

    test_health_endpoint()
    test_prediction_endpoint()
    test_invalid_input()

    print("\nAll API tests completed successfully!")
