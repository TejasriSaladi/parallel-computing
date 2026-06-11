import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Timing data extracted from output files (5 runs each)
data = {
    'N120': {
        32: [0.568928, 0.570271, 0.568364, 0.568037, 0.569178],
        48: [0.651292, 0.654879, 0.661690, 0.653454, 0.655121],
        64: [1.372519, 1.374390, 1.373704, 1.372433, 1.369741],
        96: [1.382888, 1.375355, 1.358982, 1.405112, 1.380482],
    },
    'N240': {
        32: [4.838153, 4.850498, 4.837389, 4.835029, 4.836685],
        48: [5.625887, 5.623606, 5.637986, 5.627553, 5.648141],
        64: [11.255865, 11.268294, 11.252480, 11.273672, 11.243169],
        96: [11.318116, 11.305412, 11.302743, 11.310375, 11.310139],
    }
}

processes = [32, 48, 64, 96]
colors = {'N120': '#2196F3', 'N240': '#E53935'}
labels = {'N120': 'nx=ny=nz=120', 'N240': 'nx=ny=nz=240'}

fig, ax = plt.subplots(figsize=(8, 5))

# width and positions for side-by-side boxplots
width = 0.35
x = np.arange(len(processes))

for i, (key, color, offset) in enumerate([('N120', colors['N120'], -width/2),
                                            ('N240', colors['N240'],  width/2)]):
    plot_data = [data[key][p] for p in processes]
    bp = ax.boxplot(plot_data,
                    positions=x + offset,
                    widths=width * 0.85,
                    patch_artist=True,
                    notch=False,
                    boxprops=dict(facecolor=color, alpha=0.7, linewidth=1.2),
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.2),
                    flierprops=dict(marker='o', markersize=4, markerfacecolor=color))
    # dummy patch for legend
    ax.plot([], [], color=color, linewidth=6, alpha=0.7, label=labels[key])

ax.set_xticks(x)
ax.set_xticklabels(processes, fontsize=12)
ax.set_xlabel('Number of Processes (P)', fontsize=13)
ax.set_ylabel('Time (seconds)', fontsize=13)
ax.set_title('MPI 3D Stencil: Execution Time vs Process Count\n(5 runs per configuration, d=7, T=5, F=2, seed=1000)',
             fontsize=12)
ax.legend(fontsize=11, loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_xlim(-0.6, len(processes) - 0.4)

plt.tight_layout()
plt.savefig('plot.png', dpi=180, bbox_inches='tight')
print("Plot saved")
