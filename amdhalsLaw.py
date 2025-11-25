import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("scaling_results.csv")  

threads = df["Threads"].values
times = df["Time(ms)"].values

# Compute Speedup
T1 = times[0]
speedup = T1 / times

# Estimate p (parallel fraction) using least-squares fit of Amdahl's law
# S(n) = 1 / ( (1-p) + p/n )
def amdahl_speedup(n, p):
    return 1 / ((1 - p) + p / n)

# Find p that minimizes error
p_values = np.linspace(0.5, 0.999, 2000)   # search interval
errors = []

for p in p_values:
    predicted = amdahl_speedup(threads, p)
    errors.append(np.sum((predicted - speedup)**2))

p_best = p_values[np.argmin(errors)]
print("Estimated parallel fraction p =", p_best)

# Generate theoretical curve using p_best
theoretical = amdahl_speedup(threads, p_best)

# -------------------------------
# 1) Plot Execution Time vs Threads
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(threads, times, marker='o')
plt.xlabel("Threads")
plt.ylabel("Execution Time (ms)")
plt.title("Execution Time vs Number of Threads")
plt.grid(True)
plt.show()

# -------------------------------
# 2) Plot Speedup (Actual S-Curve)
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(threads, speedup, marker='o')
plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title("Actual Speedup (S-Curve)")
plt.grid(True)
plt.show()

# -------------------------------
# 3) Plot Amdahl's Law vs Actual Speedup
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(threads, speedup, marker='o', label="Actual Speedup")
plt.plot(threads, theoretical, marker='x', label=f"Amdahl Prediction (p={p_best:.3f})")
plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title("Actual Speedup vs Amdahl's Law")
plt.legend()
plt.grid(True)
plt.show()
