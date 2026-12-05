
import pandas as pd
import joblib
import time
import numpy as np
from pathlib import Path

# Load test dataset and trained model
TEST_PATH = Path("data/processed/splits/test.csv")
MODEL_PATH = Path("artifacts/churn_pipeline.joblib")

test_df = pd.read_csv(TEST_PATH)
X_test = test_df.drop(columns=["Churn"])

model = joblib.load(MODEL_PATH)

# Select 100 customer records for benchmarking
sample_data = X_test.head(100)

latencies = []

print("\nMODEL PERFORMANCE MONITORING")
print("=" * 50)

# Measure prediction latency for each request
for _, customer in sample_data.iterrows():

    input_data = pd.DataFrame([customer])

    start_time = time.perf_counter()

    model.predict_proba(input_data)

    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000
    latencies.append(latency_ms)

# Calculate latency percentiles
latencies = np.array(latencies)

p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)

print("\nPrediction Latency Results:")
print("Number of predictions:", len(latencies))
print(f"Mean latency: {np.mean(latencies):.2f} ms")
print(f"P50 latency: {p50:.2f} ms")
print(f"P95 latency: {p95:.2f} ms")
print(f"P99 latency: {p99:.2f} ms")

# Measure batch prediction throughput
batch_start = time.perf_counter()

model.predict_proba(sample_data)

batch_end = time.perf_counter()

batch_duration = batch_end - batch_start
throughput = len(sample_data) / batch_duration

print("\nBatch Performance:")
print(f"Batch size: {len(sample_data)}")
print(f"Batch processing time: {batch_duration:.4f} seconds")
print(f"Throughput: {throughput:.2f} predictions/second")

print("\nPerformance monitoring completed successfully!")
