"""Type in a building's design and get a predicted Heating Load (kWh/m^2).
Run AFTER "Linear Regression Model.py" has created outputs/trained_model.json:   python use_model.py
Everything here is plain matrix arithmetic with the numbers learned from the TRAINING data."""
import json, sys
from pathlib import Path
import numpy as np

path = Path(__file__).resolve().parent / "outputs" / "trained_model.json"   # works from any folder
if not path.exists():
    sys.exit('outputs/trained_model.json not found. Run "Linear Regression Model.py" first (it saves the trained model).')
m = json.loads(path.read_text())
names = m["features"]
mu, sigma = np.array(m["mu"]), np.array(m["sigma"])
M = np.diag(1.0 / sigma)
V_k, bf, bp = np.array(m["V_k"]), np.array(m["beta_full"]), np.array(m["beta_pca"])
lo, hi = np.array(m["train_min"]), np.array(m["train_max"])
np.set_printoptions(precision=4, suppress=True, linewidth=120)

print(f"\nHeating-Load predictor  (data: {m['data_source']})")
print("Enter the building's features (press Enter to use the training average).\n")
x = []
for i, n in enumerate(names):
    while True:
        raw = input(f"  {n:<28} [training range {lo[i]:g} to {hi[i]:g}]: ").strip()
        try:
            x.append(float(raw) if raw else float(mu[i])); break
        except ValueError:
            print("   please type a number")
x = np.array(x).reshape(1, -1)

out_of_range = [n for n, v, a, b in zip(names, x.ravel(), lo, hi) if v < a or v > b]
if out_of_range:
    print("\n(!) Outside the range the model was trained on (predictions are extrapolation, not reliable):",
          ", ".join(out_of_range))

z = (x - mu) @ M
zk = z @ V_k
y_full = float(np.hstack([[1.0], z.ravel()]) @ bf)
y_pca = float(np.hstack([[1.0], zk.ravel()]) @ bp)

print("\n--- the math, step by step ---")
print("1. raw features x          ", x.shape, x.ravel())
print("2. subtract training mean  ", (x - mu).shape, (x - mu).ravel())
print("3. scale by M = diag(1/sd) ", z.shape, z.ravel(), "   <- z = (x - mu) M")
print(f"4. [1, z] . beta_full        (1, {len(bf)}) . ({len(bf)},)")
print(f"5. z V_k  (PCA, k={m['k']})        ", zk.shape, zk.ravel(), "   then [1, zV_k] . beta_pca")
print("\n=========== PREDICTION ===========")
print(f"Full model : {y_full:8.2f} kWh/m^2   (typical error about +/- {m['test_rmse_full']:.2f})")
print(f"PCA model  : {y_pca:8.2f} kWh/m^2   (typical error about +/- {m['test_rmse_pca']:.2f})")
