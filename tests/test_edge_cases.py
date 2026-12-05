
import requests

BASE_URL = "http://127.0.0.1:8000"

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


def test_missing_field():
    customer = sample_customer.copy()
    del customer["tenure"]

    response = requests.post(
        f"{BASE_URL}/predict",
        json=customer
    )

    assert response.status_code == 422
    print("Missing field test: PASSED")


def test_invalid_category():
    customer = sample_customer.copy()
    customer["gender"] = "Unknown"

    response = requests.post(
        f"{BASE_URL}/predict",
        json=customer
    )

    assert response.status_code == 422
    print("Invalid category test: PASSED")


def test_negative_numeric_value():
    customer = sample_customer.copy()
    customer["MonthlyCharges"] = -50

    response = requests.post(
        f"{BASE_URL}/predict",
        json=customer
    )

    assert response.status_code == 422
    print("Negative numeric value test: PASSED")


def test_extreme_numeric_value():
    customer = sample_customer.copy()
    customer["MonthlyCharges"] = 1000000

    response = requests.post(
        f"{BASE_URL}/predict",
        json=customer
    )

    assert response.status_code == 422
    print("Extreme numeric value rejection test: PASSED")


if __name__ == "__main__":
    print("\nRUNNING EDGE-CASE TESTS")
    print("=" * 45)

    test_missing_field()
    test_invalid_category()
    test_negative_numeric_value()
    test_extreme_numeric_value()

    print("\nAll edge-case tests completed successfully!")
