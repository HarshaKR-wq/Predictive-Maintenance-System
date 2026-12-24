from src.predict import run_prediction

file_path = "data/processed/test_FD001_processed.csv"

results = run_prediction(file_path)

print("Predictive Maintenance Results")
print("------------------------------")

print(results.head())

print("\nTotal engines:", len(results))

print("\nPrediction summary:")
print(results["predicted_RUL"].describe())