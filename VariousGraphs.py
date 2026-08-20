import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from mpl_toolkits.mplot3d import Axes3D



# GLOBAL PLOT SETTINGS
# Set the font used throughout all figures.
# Times New Roman is commonly used for academic figures.
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 30
plt.rcParams['axes.titlesize'] = 24
plt.rcParams['axes.labelsize'] = 24
plt.rcParams['xtick.labelsize'] = 24
plt.rcParams['ytick.labelsize'] = 24


# ============================================================
# Figure 5 from paper
# Smoothed 3D MSE Surface Across Loss Weights
# ============================================================

# These values represent the possible values tested for
# the two loss-function weighting parameters.
lambda_vals = np.array([
    0, 0.01, 0.02, 0.03, 0.04, 0.05,
    0.1, 0.2, 0.3, 0.4, 0.5
])

# λ2 corresponds to the columns of the MSE table.
# λ1 corresponds to the rows of the MSE table.
lambda_2 = lambda_vals
lambda_1 = lambda_vals

# Create a 2D coordinate grid from the λ1 and λ2 values.
# X and Y contain the coordinates associated with each MSE value.
X, Y = np.meshgrid(lambda_2, lambda_1)


# ------------------------------------------------------------
# MSE DATA
# ------------------------------------------------------------
# Each row corresponds to one λ1 value.
# Each column corresponds to one λ2 value.
# Therefore, each value represents the MSE obtained from
# one particular combination of λ1 and λ2.

Z = np.array([
    [1.708690, 0.445205, 0.009198, 0.003858, 0.004972, 0.004164, 0.003743, 0.007484, 0.001826, 0.004744, 0.003756],
    [0.032385, 0.003317, 0.002623, 0.006618, 0.062377, 0.006493, 0.003678, 0.008858, 0.004957, 0.004190, 0.003859],
    [2.325755, 0.002772, 0.004106, 0.002165, 0.007896, 0.002279, 0.004184, 0.005566, 0.002635, 0.003150, 0.030127],
    [0.403781, 0.002724, 0.121470, 0.005693, 0.003179, 0.002803, 0.003261, 0.004571, 0.002983, 0.002498, 0.002600],
    [0.056189, 0.003528, 0.004133, 0.002776, 0.002509, 0.002564, 0.002456, 0.001640, 0.002740, 0.006767, 0.004770],
    [0.339210, 0.004003, 0.001850, 0.002923, 0.002306, 0.001158, 0.005348, 0.002986, 0.002489, 0.002039, 0.002413],
    [0.039591, 0.002085, 0.003056, 0.003406, 0.002508, 0.016702, 0.009295, 0.001257, 0.001845, 0.002053, 0.010047],
    [0.018179, 0.006488, 0.002947, 0.002664, 0.033010, 0.069105, 0.003450, 0.003377, 0.001909, 0.002039, 0.003598],
    [0.029921, 0.001983, 0.004813, 0.005817, 0.002981, 0.003829, 0.002548, 0.003514, 0.002939, 0.002534, 0.003271],
    [0.155648, 0.002907, 0.003532, 0.003895, 0.004685, 0.004074, 0.003063, 0.007865, 0.002011, 0.002385, 0.006251],
    [0.175433, 0.005785, 0.002300, 0.003631, 0.002892, 0.002477, 0.004735, 0.003658, 0.004336, 0.014117, 0.002177]
])


# ------------------------------------------------------------
# LIMIT EXTREME VALUES FOR VISUALIZATION
# ------------------------------------------------------------
# Some MSE values are much larger than the majority of the data.
# These extreme values would dominate the vertical scale and
# make the smaller differences difficult to see.
#
# np.clip() limits values above 0.05 to 0.05.
# IMPORTANT: This only changes the values used for the plot;
# the original Z data remains unchanged.

Z_plot = np.clip(Z, None, 0.05)



# INTERPOLATION
# The original data contains only 11 x 11 measured points.
# Interpolation creates a denser 200 x 200 grid so that the
# surface appears smooth rather than consisting of large
# individual sections.

xi = np.linspace(lambda_2.min(), lambda_2.max(), 200)
yi = np.linspace(lambda_1.min(), lambda_1.max(), 200)
XI, YI = np.meshgrid(xi, yi)
ZI = griddata(
    (X.flatten(), Y.flatten()),
    Z_plot.flatten(),
    (XI, YI),
    method='cubic'
)

fig = plt.figure(figsize=(12, 7))

# Add a 3D set of axes to the figure.
ax = fig.add_subplot(111, projection='3d')


# PLOT THE MSE SURFACE
# The surface height represents MSE.
# The x-axis represents λ2.
# The y-axis represents λ1.
surf = ax.plot_surface(
    XI,
    YI,
    ZI,
    cmap='viridis',
    edgecolor='none',
    antialiased=True
)

ax.tick_params(axis='z', pad=12)

ax.set_xlabel(
    r'$\lambda_2$ (l$_K$)',
    labelpad=15
)

ax.set_ylabel(
    r'$\lambda_1$ (l$_S$)',
    labelpad=15
)

ax.zaxis.set_rotate_label(False)

ax.set_zlabel(
    'MSE',
    rotation=90,
    labelpad=21
)

ax.set_title(
    'Smoothed MSE Surface Across Loss Weights'
)


# COLOR BAR
# The color bar shows how the surface color corresponds
# to the MSE magnitude.
fig.colorbar(
    surf,
    shrink=0.6,
    aspect=12
)

plt.tight_layout()
plt.show()


# ============================================================
# Figure 7 from paper
# Predicted vs. True Deviations for Printers 1–3
# ============================================================

# Font sizes used specifically for this figure.
title_fontsize = 20
axis_label_fontsize = 16
tick_fontsize = 12


# PRINTER 1 DATA
# "pred" contains the model's predicted deviation.
# "true" contains the experimentally measured deviation.

p1_pred = [
    0.3042, 0.2366, 0.1545, 0.2023, 0.2262,
    0.2100, 0.1584, 0.1575, 0.1955, 0.1573,
    0.2178, 0.1566, 0.1648
]

p1_true = [
    0.2200, 0.1950, 0.1800, 0.2300, 0.2250,
    0.2050, 0.1900, 0.1550, 0.1500, 0.1550,
    0.3000, 0.1600, 0.1600
]


# PRINTER 2 DATA

p2_pred = [
    0.1514, 0.0626, 0.1321, 0.1492, 0.1707
]

p2_true = [
    0.1550, 0.1000, 0.1300, 0.1600, 0.1350
]

# PRINTER 3 DATA

p3_pred = [
    0.1378, 0.1309, 0.1658, 0.1294, 0.1595,
    0.1439, 0.1634, 0.1513, 0.1539, 0.0965,
    0.1428, 0.1380
]

p3_true = [
    0.2330, 0.1300, 0.1580, 0.1380, 0.1470,
    0.1340, 0.1260, 0.1370, 0.1460, 0.0810,
    0.1620, 0.1460
]


plt.figure(figsize=(7, 7))


# Plot each printer's predictions as a separate group.
# Each point represents one predicted/true deviation pair.

plt.scatter(
    p1_pred,
    p1_true,
    color='blue',
    label='Printer 1',
    s=60,
    alpha=0.7
)

plt.scatter(
    p2_pred,
    p2_true,
    color='green',
    label='Printer 2',
    s=60,
    alpha=0.7
)

plt.scatter(
    p3_pred,
    p3_true,
    color='orange',
    label='Printer 3',
    s=60,
    alpha=0.7
)


# IDEAL PREDICTION LINE
# Perfect predictions would occur when:
#     predicted deviation = true deviation
# Therefore, the ideal relationship is y = x.
# The dashed red line shows this relationship.

all_values = np.concatenate([
    p1_pred + p1_true,
    p2_pred + p2_true,
    p3_pred + p3_true
])

min_val = 0
max_val = max(all_values)

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color='red',
    linestyle='--',
    linewidth=2,
    label='Ideal (slope = 1)'
)

plt.xlabel(
    'Predicted Deviation',
    fontsize=axis_label_fontsize
)

plt.ylabel(
    'True Deviation',
    fontsize=axis_label_fontsize
)

plt.title(
    'Predicted vs. True Deviations per Printer',
    fontsize=title_fontsize
)

plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)

plt.legend(fontsize=12)

plt.grid(
    True,
    linestyle=':',
    alpha=0.6
)

# Equal scaling makes the x and y axes use the same physical scale.
plt.axis('equal')

# Force both axes to begin at zero.
plt.xlim(0, max_val + 0.05)
plt.ylim(0, max_val + 0.05)

plt.tight_layout()

# Save a high-resolution copy of Figure 7.
plt.savefig(
    "Figure7_highres.png",
    dpi=1000,
    bbox_inches='tight'
)

plt.show()


# ============================================================
# FIGURE 8
# Predicted vs. True Deviations for SIMULATED Printers 1–10
# ============================================================


# PRINTER 1

p1_true = [
    0.259, 0.326, 0.216, 0.121,
    0.211, 0.317, 0.220, 0.055,
    0.066, 0.225, 0.043, 0.010,
    0.308, 0.386, 0.253, 0.221
]

p1_pred = [
    0.250793, 0.336089, 0.183666, 0.087117,
    0.187197, 0.281374, 0.106414, 0.03766,
    0.110402, 0.243251, 0.066599, 0.025857,
    0.417974, 0.443613, 0.250999, 0.144277
]


# PRINTER 2

p2_true = [
    0.587, 0.693, 0.422, 0.240,
    0.097, 0.287, 0.094, 0.010,
    0.478, 0.540, 0.301, 0.160
]

p2_pred = [
    0.488884, 0.54197, 0.317535, 0.201859,
    0.111012, 0.238365, 0.072442, 0.03137,
    0.407332, 0.435329, 0.234721, 0.146487
]

# PRINTER 3

p3_true = [
    0.281, 0.351, 0.119, 0.120,
    0.258, 0.321, 0.154, 0.097
]

p3_pred = [
    0.224996, 0.307595, 0.137567, 0.051349,
    0.314832, 0.359767, 0.177545, 0.091945
]


# PRINTER 4

p4_true = [
    0.361, 0.355, 0.200, 0.053
]

p4_pred = [
    0.313981, 0.385072, 0.200238, 0.11371
]


# PRINTER 5

p5_true = [
    0.138, 0.214, 0.064, 0.011,
    0.210, 0.292, 0.147, 0.063,
    0.076, 0.129, 0.072, 0.099,
    0.173, 0.070, 0.064, 0.010
]

p5_pred = [
    0.13624, 0.237602, 0.058486, 0.022088,
    0.163046, 0.268558, 0.088342, 0.030368,
    0.139533, 0.213759, 0.073792, 0.03111,
    0.120191, 0.227618, 0.071498, 0.027604
]


# PRINTER 6

p6_true = [
    0.142, 0.142, 0.040, 0.010,
    0.149, 0.295, 0.075, 0.010
]

p6_pred = [
    0.164239, 0.268446, 0.088398, 0.032249,
    0.130181, 0.233466, 0.053304, 0.019218
]


# PRINTER 7

p7_true = [
    0.119, 0.210, 0.023, 0.060,
    0.053, 0.215, 0.010, 0.010,
    0.127, 0.180, 0.010, 0.010
]

p7_pred = [
    0.164512, 0.267513, 0.087731, 0.033297,
    0.120535, 0.218565, 0.053358, 0.022947,
    0.114832, 0.21502, 0.050348, 0.022322
]


# PRINTER 8

p8_true = [
    0.473, 0.496, 0.373, 0.247,
    0.189, 0.238, 0.051, 0.011
]

p8_pred = [
    0.450124, 0.483237, 0.231548, 0.163778,
    0.123638, 0.216249, 0.051322, 0.015544
]


# PRINTER 9

p9_true = [
    0.324, 0.359, 0.105, 0.017,
    0.371, 0.378, 0.255, 0.110,
    0.277, 0.398, 0.170, 0.148
]

p9_pred = [
    0.358468, 0.411845, 0.175314, 0.099845,
    0.403602, 0.453985, 0.209409, 0.135768,
    0.357795, 0.412564, 0.176094, 0.100279
]


# PRINTER 10

p10_true = [
    0.288, 0.306, 0.083, 0.051,
    0.442, 0.347, 0.161, 0.133,
    0.156, 0.225, 0.010, 0.010,
    0.170, 0.270, 0.083, 0.010,
    0.431, 0.483, 0.310, 0.135,
    0.414, 0.416, 0.295, 0.129
]

p10_pred = [
    0.262776, 0.325208, 0.121337, 0.054527,
    0.377594, 0.42709, 0.190139, 0.123454,
    0.213608, 0.28008, 0.106523, 0.047111,
    0.143505, 0.249257, 0.073127, 0.022452,
    0.49066, 0.546049, 0.268623, 0.186367,
    0.405661, 0.439142, 0.191295, 0.1176
]


plt.figure(figsize=(7, 7))


# Plot each printer as a separate group.
# Different colors make it possible to distinguish the
# predictions from each printer.

plt.scatter(p1_pred, p1_true, color='blue',
            label='Printer 1', s=60, alpha=0.7)

plt.scatter(p2_pred, p2_true, color='green',
            label='Printer 2', s=60, alpha=0.7)

plt.scatter(p3_pred, p3_true, color='orange',
            label='Printer 3', s=60, alpha=0.7)

plt.scatter(p4_pred, p4_true, color='purple',
            label='Printer 4', s=60, alpha=0.7)

plt.scatter(p5_pred, p5_true, color='cyan',
            label='Printer 5', s=60, alpha=0.7)

plt.scatter(p6_pred, p6_true, color='magenta',
            label='Printer 6', s=60, alpha=0.7)

plt.scatter(p7_pred, p7_true, color='brown',
            label='Printer 7', s=60, alpha=0.7)

plt.scatter(p8_pred, p8_true, color='pink',
            label='Printer 8', s=60, alpha=0.7)

plt.scatter(p9_pred, p9_true, color='olive',
            label='Printer 9', s=60, alpha=0.7)

plt.scatter(p10_pred, p10_true, color='gray',
            label='Printer 10', s=60, alpha=0.7)


# ------------------------------------------------------------
# IDEAL PREDICTION LINE
# ------------------------------------------------------------
# The ideal model would predict exactly the true deviation.
# Therefore, the ideal relationship is y = x.
# Points closer to this line represent more accurate predictions.

all_values = np.concatenate([
    p1_pred + p1_true,
    p2_pred + p2_true,
    p3_pred + p3_true,
    p4_pred + p4_true,
    p5_pred + p5_true,
    p6_pred + p6_true,
    p7_pred + p7_true,
    p8_pred + p8_true,
    p9_pred + p9_true,
    p10_pred + p10_true
])

min_val = 0
max_val = max(all_values)

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color='red',
    linestyle='--',
    linewidth=2,
    label='Ideal (slope = 1)'
)

plt.xlabel(
    'Predicted Deviation',
    fontsize=axis_label_fontsize
)

plt.ylabel(
    'True Deviation',
    fontsize=axis_label_fontsize
)

plt.title(
    'Predicted vs. True Deviations per Printer',
    fontsize=title_fontsize
)

plt.xticks(fontsize=tick_fontsize)
plt.yticks(fontsize=tick_fontsize)

plt.legend(fontsize=12)

plt.grid(
    True,
    linestyle=':',
    alpha=0.6
)

# Keep the x- and y-axis scales equal so that the ideal
# y = x line is displayed at a true 45-degree angle.
plt.axis('equal')


# Force both axes to start at zero.
plt.xlim(0, max_val + 0.05)
plt.ylim(0, max_val + 0.05)


# Adjust the layout so labels are not cut off.
plt.tight_layout()


# Save the figure as a high-resolution PNG.
plt.savefig(
    "Figure8_highres.png",
    dpi=1000,
    bbox_inches='tight'
)

plt.show()