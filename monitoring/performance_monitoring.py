
import requests
import time
import numpy as np

BASE_URL = "http://127.0.0.1:8000"

# Sample customer payload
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

# Number of API requests
NUM_REQUESTS = 100

latencies = []
successful_requests = 0
failed_requests = 0

print("\nAPI PERFORMANCE MONITORING")
print("=" * 50)

# Measure actual HTTP request-response latency
for _ in range(NUM_REQUESTS):

    start_time = time.perf_counter()

    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=sample_customer,
            timeout=10
        )

        end_time = time.perf_counter()

        if response.status_code == 200:
            successful_requests += 1
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
        else:
            failed_requests += 1

    except requests.RequestException:
        failed_requests += 1


# Calculate latency metrics
if latencies:

    latencies = np.array(latencies)

    print("\nAPI Request Latency Results:")
    print("Total requests:", NUM_REQUESTS)
    print("Successful requests:", successful_requests)
    print("Failed requests:", failed_requests)

    print(f"Mean latency: {np.mean(latencies):.2f} ms")
    print(f"P50 latency: {np.percentile(latencies, 50):.2f} ms")
    print(f"P95 latency: {np.percentile(latencies, 95):.2f} ms")
    print(f"P99 latency: {np.percentile(latencies, 99):.2f} ms")

    print(
        "Error rate:",
        f"{(failed_requests / NUM_REQUESTS) * 100:.2f}%"
    )

    total_time = np.sum(latencies) / 1000
    throughput = successful_requests / total_time

    print(f"Approximate request throughput: {throughput:.2f} requests/second")

else:
    print("No successful API requests were recorded.")

print("\nAPI performance monitoring completed!")
