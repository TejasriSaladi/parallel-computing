import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

# Paste timing data directly as multiline string
data_text = """
8 262144 1 0.512125
8 262144 2 0.512610
8 262144 3 0.512618
8 262144 4 0.512242
8 262144 5 0.512684
8 1048576 1 2.034080
8 1048576 2 2.034141
8 1048576 3 2.035651
8 1048576 4 2.035770
8 1048576 5 2.039051
16 262144 1 1.018152
16 262144 2 1.017969
16 262144 3 1.020382
16 262144 4 1.020419
16 262144 5 1.021566
16 1048576 1 4.030978
16 1048576 2 4.032467
16 1048576 3 4.030267
16 1048576 4 4.031552
16 1048576 5 4.031883
32 262144 1 1.608434
32 262144 2 1.606191
32 262144 3 1.606761
32 262144 4 1.609293
32 262144 5 1.603774
32 1048576 1 6.330319
32 1048576 2 6.329008
32 1048576 3 6.341736
32 1048576 4 6.336094
32 1048576 5 6.344870
"""

# Convert string to DataFrame
df = pd.read_csv(StringIO(data_text), sep=" ", 
                 names=["P","M","Run","Time"])

# Create figure
plt.figure(figsize=(10,6))

positions = []
data = []
labels = []
pos = 0

for M in sorted(df["M"].unique()):
    for P in sorted(df["P"].unique()):
        subset = df[(df["P"]==P) & (df["M"]==M)]
        data.append(subset["Time"].values)
        labels.append(f"P={P}\nM={M}")
        positions.append(pos)
        pos += 1
    pos += 1  # spacing between different M values

plt.boxplot(data, positions=positions)

plt.xticks(positions, labels)
plt.xlabel("Processes (P)")
plt.ylabel("Time (seconds)")
plt.title("MPI Data Exchange Time")

plt.tight_layout()
plt.savefig("Group36_plot.pdf")
plt.show()

