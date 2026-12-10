import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(42)

n = 500
df = pd.DataFrame({
    "tenure": rng.integers(1, 72, size=n),
    "MonthlyCharges": np.round(rng.uniform(20, 120, size=n), 2),
    "TotalCharges": np.round(rng.uniform(50, 8000, size=n), 2),
    "num_services": rng.integers(1, 7, size=n),
    "contract_two_year": rng.integers(0, 2, size=n),
    "Churn": rng.integers(0, 2, size=n)
})

df.to_csv("data/final_features_data.csv", index=False)