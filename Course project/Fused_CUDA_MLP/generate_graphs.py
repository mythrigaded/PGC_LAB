
import csv
import matplotlib.pyplot as plt
import os

# Create graphs folder if it doesn't exist
os.makedirs("graphs", exist_ok=True)

# Store benchmark data
workloads = []
baseline = []
tiled = []
speedups = []
improvements = []

# Read CSV safely
with open(
    "results/scalability_results.csv",
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        # Remove unwanted spaces from column names
        row = {
            key.strip(): value.strip()
            for key, value in row.items()
            if key is not None and value is not None
        }

        workloads.append(row["Workload"])
        baseline.append(float(row["Baseline_ms"]))
        tiled.append(float(row["Tiled_ms"]))
        speedups.append(float(row["Speedup"]))
        improvements.append(
            float(row["Improvement_percent"])
        )

# Check that data was loaded
if not workloads:
    raise ValueError("No benchmark data found in CSV file.")

print("Benchmark data loaded successfully!")

# ==========================================
# GRAPH 1: EXECUTION TIME COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

x = range(len(workloads))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    baseline,
    width,
    label="Fused Baseline"
)

plt.bar(
    [i + width / 2 for i in x],
    tiled,
    width,
    label="Tiled Fused"
)

plt.xticks(list(x), workloads)
plt.xlabel("Workload Size")
plt.ylabel("Execution Time (ms)")
plt.title("Execution Time Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(
    "graphs/execution_time.png",
    dpi=300
)

plt.close()

# ==========================================
# GRAPH 2: SPEEDUP COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(workloads, speedups)

plt.axhline(
    y=1.0,
    linestyle="--",
    label="No Speedup"
)

plt.xlabel("Workload Size")
plt.ylabel("Speedup (x)")
plt.title("CUDA Kernel Speedup Comparison")
plt.legend()
plt.tight_layout()

plt.savefig(
    "graphs/speedup.png",
    dpi=300
)

plt.close()

# ==========================================
# GRAPH 3: PERFORMANCE IMPROVEMENT
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(workloads, improvements)

plt.xlabel("Workload Size")
plt.ylabel("Performance Improvement (%)")
plt.title("Performance Improvement Through Tiling")
plt.tight_layout()

plt.savefig(
    "graphs/improvement.png",
    dpi=300
)

plt.close()

# ==========================================
# COMPLETION MESSAGE
# ==========================================

print("\n====================================")
print(" PERFORMANCE GRAPHS GENERATED")
print("====================================")

print("1. graphs/execution_time.png")
print("2. graphs/speedup.png")
print("3. graphs/improvement.png")

print("\nAll performance graphs generated successfully!")
