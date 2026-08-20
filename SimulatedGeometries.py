import numpy as np


# Set the random seed so that the same simulated dataset can be
# reproduced every time the script is run.
np.random.seed(73)



# Simulation Settings

# Number of printers being simulated.
N_PRINTERS = 10

# Number of parts/samples generated across all printers.
N_PARTS = 150

# Number of output dimensions being simulated for each part.
DIM = 4



# Parameter Ranges

# Allowed ranges for the simulated process parameters.
# These values define the range from which random process settings
# are selected for each simulated part.
CURE_RANGE = (30, 120)
SUPPORT_RANGE = (0.3, 1.3)

# Process settings that produce the lowest expected deviation.
# These values are used by the mean response function below.
cure_opt = 60
support_opt = 0.5



# Printer Similarity

# Controls how similar the printers are to one another.
# rho = 1.0 -> printers share the same bias and are identical with respect to the simulated printer effect.
# rho = 0.0 -> printers have completely independent biases.
# Intermediate values create partially correlated printer behavior.
rho = 0.7


# Printer Bias and Process Noise

# Covariance matrix describing printer-to-printer bias.
# The diagonal values control the variance of each output dimension, while the off-diagonal values allow the output dimensions to vary together.
Sigma_b = np.array([
    [0.004, 0.002, 0.001, 0.001],
    [0.002, 0.005, 0.002, 0.001],
    [0.001, 0.002, 0.004, 0.002],
    [0.001, 0.001, 0.002, 0.003],
])


# Covariance matrix describing random process-level variation.
# Unlike printer bias, this variation is independently generated for each simulated part.
Sigma_process = np.array([
    [0.003, 0.001, 0.001, 0.0005],
    [0.001, 0.003, 0.001, 0.0005],
    [0.001, 0.001, 0.003, 0.0005],
    [0.0005, 0.0005, 0.0005, 0.002],
])


# Baseline expected deviations when the process is at its optimal settings and before printer-specific or random process effects are added.
mu_0 = np.array([0.12, 0.11, 0.10, 0.09])


# Coefficients controlling how strongly deviation increases as the process moves away from its optimal settings.

# alpha controls the effect of cure time.
# beta controls the effect of support thickness.
alpha = np.array([0.00015, 0.00012, 0.00010, 0.00008])
beta = np.array([0.012, 0.010, 0.009, 0.007])


# Mean Response Function

# Calculate the expected 4-dimensional output for a given combination of process parameters.

# The quadratic penalty means that the expected deviation increases as the process moves farther from the specified optimal cure time or support thickness.
def mu(x):

    cure, support = x

    penalty = (
        alpha * (cure - cure_opt) ** 2
        + beta * (support - support_opt) ** 2
    )

    return mu_0 + penalty


# Generate Correlated Printer Biases

# Generate a shared source of variation that influences all printers.
# This creates a common component of printer-to-printer behavior.
b_family = np.random.multivariate_normal(mean=np.zeros(DIM), cov=Sigma_b)



printer_biases = []


for _ in range(N_PRINTERS):

    # Generate an independent component for this printer.
    u_j = np.random.multivariate_normal(mean=np.zeros(DIM), cov=Sigma_b)

    # Combine the shared family effect with the printer-specific effect.

    # The value of rho determines how much of the printer bias comes from the shared component versus the independent component.
    b_j = (
        np.sqrt(rho) * b_family
        + np.sqrt(1 - rho) * u_j
    )

    printer_biases.append(b_j)


# Convert the list of printer bias vectors into a NumPy array.
# Each row corresponds to one printer.
printer_biases = np.array(printer_biases)


# ======================================================
# Generate Simulated Dataset
# ======================================================

# X will contain the printer number and process parameters.
# Y will contain the corresponding four-dimensional output.
X = []
Y = []


for _ in range(N_PARTS):

    # Randomly assign the part to one of the simulated printers.
    printer = np.random.randint(0, N_PRINTERS)

    # Randomly select the process parameters within their specified allowable ranges.
    cure_time = np.random.uniform(*CURE_RANGE)
    support_thickness = np.random.uniform(*SUPPORT_RANGE)

    x_i = (cure_time, support_thickness)


    # Generate independent process noise for this particular part.
    # This represents variation that is not explained by the process settings or printer-specific bias.
    eps = np.random.multivariate_normal(
        mean=np.zeros(DIM),
        cov=Sigma_process
    )


    # Prevent the simulated output from becoming negative.
    # EPSILON provides a small positive lower bound.
    EPSILON = 0.01

    y_ij = np.maximum(
        mu(x_i)
        + printer_biases[printer]
        + eps,
        EPSILON
    )


    # Store the printer number and process settings.
    # Printer numbers are shifted from 0-based indexing to 1-based numbering so they are easier to interpret in the exported data.
    X.append([
        printer + 1,
        cure_time,
        support_thickness
    ])

    # Store the corresponding four-dimensional output.
    Y.append(y_ij)


# Convert the generated lists into NumPy arrays.
X = np.array(X)
Y = np.array(Y)


# Display the dimensions and a few examples to verify that the simulated dataset was generated correctly.
print("X shape:", X.shape)
print("Y shape:", Y.shape)

print("\nFirst 5 inputs:\n", X[:5])
print("\nFirst 5 outputs:\n", Y[:5])



# Format Data

# Number of samples displayed on each line when printing the generated input data.
values_per_line = 20


# INPUT DATA

print("\n===== INPUT DATA (copy-paste ready) =====")

for i, row in enumerate(X):

    printer = int(row[0])
    cure = int(round(row[1]))
    support = round(row[2], 2)

    # Print each input as a compact list that can be copied directly into another Python script.
    print(
        f"[{printer}, {cure}, {support}],",
        end=" "
    )

    if (i + 1) % values_per_line == 0:
        print()


print("\n")


# Average Output for Each Part

print("===== AVERAGE DEVIATIONS (copy-paste ready) =====")


# Calculate the average of the four output dimensions for each simulated part.
Y_avg = np.mean(Y, axis=1)


for i, val in enumerate(Y_avg):

    print(
        f"[{round(val, 3)}],",
        end=" "
    )

    if (i + 1) % values_per_line == 0:
        print()


print()


# Full Four-Dimensional Outputs

print("===== FULL 4D DEVIATIONS (copy-paste ready) =====")


# Use fewer samples per line because each row contains four separate output values.
values_per_line2 = 10


for i, row in enumerate(Y):

    # Format each of the four output dimensions to three decimal places.
    vals = ", ".join(
        f"{v:.3f}"
        for v in row
    )

    print(
        f"[{vals}],",
        end=" "
    )

    if (i + 1) % values_per_line2 == 0:
        print()


print()
