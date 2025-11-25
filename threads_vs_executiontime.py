import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("scaling_results.csv")

plt.plot(df["Threads"], df["Time(ms)"], marker="o")
plt.xlabel("Number of Threads")
plt.ylabel("Execution Time (ms)")
plt.title("Scaling Curve (Gaussian Blur / HistEq)")
plt.grid()
plt.show()
