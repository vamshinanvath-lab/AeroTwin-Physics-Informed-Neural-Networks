from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results" / "pde_residual_pointwise.csv"

df = pd.read_csv(FILE)

models = [
    "original",
    "weighted",
    "balanced",
    "experiment4",
    "experiment5",
]

x = df["x"]
y = df["y"]
z = df["z"]
t = df["t"]

boundary = (
    (x <= 0.05) | (x >= 0.95) |
    (y <= 0.05) | (y >= 0.95) |
    (z <= 0.05) | (z >= 0.95)
)

regions = {
    "Initial time (t <= 0.05)": t <= 0.05,
    "Spatial boundary": boundary,
    "Interior": (
        (x > 0.05) & (x < 0.95) &
        (y > 0.05) & (y < 0.95) &
        (z > 0.05) & (z < 0.95)
    ),
    "Later time (t > 0.05)": t > 0.05,
    "Boundary + initial time": boundary & (t <= 0.05),
}

rows = []

for model in models:
    residual = df[f"{model}_residual"].to_numpy()
    absolute = np.abs(residual)

    for region_name, mask in regions.items():
        values = absolute[mask.to_numpy()]

        rows.append({
            "Model": model,
            "Region": region_name,
            "Points": len(values),
            "Mean_abs_residual": np.mean(values),
            "RMSE": np.sqrt(np.mean(values ** 2)),
            "Maximum_abs_residual": np.max(values),
        })

result = pd.DataFrame(rows)

print("\n===== REGIONAL PDE RESIDUAL ANALYSIS =====")
print(result.to_string(index=False))

output = ROOT / "results" / "pde_regional_analysis.csv"
result.to_csv(output, index=False)

print("\nRegional analysis saved to:", output)
