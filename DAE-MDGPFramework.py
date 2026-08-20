import os

# Disable GPU usage so that the experiment runs entirely on the CPU.
# This can be altered if one wishes to use a GPU, though it will likely not make much difference.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from itertools import product

#======================================================
# Global Settings

# Small positive value used to prevent division by zero when converting distances into similarity values.
epsilon = 1e-5
# Observation noise variance used in the kernel regression.
# This corresponds to the sigma^2 term in the GP-inspired regularization K + sigma^2 I.
noise_var = 0.01
# Use 32-bit floating point values throughout the TensorFlow model.
tf.keras.backend.set_floatx("float32")
#======================================================

# Weights applied to the three components of the total loss:
#
#   Total Loss = W_RECON * Reconstruction Loss
#              + W_SIM   * Similarity Loss
#              + W_REG   * Kernel Regression Loss
#
# W_RECON is fixed at 1.0, while W_SIM and W_REG control the
# relative importance of the similarity and regression terms.
W_RECON = 1.0
W_SIM   = 0.05
W_REG   = 0.05


# Base random seed used to make the experiment reproducible.
BASE_SEED = 42

# Directory where the final predictions and summary information
# will be saved.
SAVE_DIR = "successful_run"



# LOOCV Data

# Input features used by the model.
#
# Each row represents one printed part.
#
# Columns:
#   1. Printer identity
#   2. Cure time
#   3. Support size
# These can be altered to include different printer parameters or include more.

input_data = np.array([
    [1, 60, 0.5], [1, 100, 1.16], [1, 110, 0.43], [1, 120, 1.3],
    [1, 30, 0.4], [1, 38, 1.19], [1, 115, 0.4], [1, 110, 0.44],
    [1, 115, 0.62], [1, 115, 0.4],
    [2, 60, 0.5], [2, 115, 0.62], [2, 90, 0.55], [2, 120, 1.3],
    [3, 65, 0.6], [3, 105, 0.5], [3, 45, 0.44], [3, 50, 0.87],
    [3, 90, 0.98], [3, 100, 0.55], [3, 35, 0.62], [3, 70, 1.2],
    [3, 60, 1.05], [3, 85, 0.8],
    [1, 60, 0.5], [1, 120, 0.76], [1, 115, 0.62],
    [2, 60, 0.5],
    [3, 115, 0.75], [3, 30, 1.3]
], dtype=np.float32)


# Measured average deviation corresponding to each input row.
# These are the target values that the model attempts to predict.
deviations = np.array([
    [0.22], [0.195], [0.18], [0.23],
    [0.225], [0.205], [0.19], [0.155],
    [0.15], [0.155],
    [0.155], [0.1], [0.13], [0.16],
    [0.233], [0.13], [0.158], [0.138],
    [0.147], [0.134], [0.126], [0.137],
    [0.146], [0.081],
    [0.3], [0.16], [0.16],
    [0.135],
    [0.162], [0.146]
], dtype=np.float32)


# ======================================================
# Full Kernel Model


# Custom TensorFlow model combining:
#
#   1. Autoencoder reconstruction
#   2. Kernel similarity learning
#   3. Kernel regression consistency
#

class FullKernelModel(tf.keras.Model):

    def __init__(self, encoder, decoder, train_input, y_targets):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.train_input = tf.constant(train_input, tf.float32)
        self.y_targets = tf.constant(y_targets, tf.float32)
        self.N = train_input.shape[0]


    def train_step(self, data):

        x_pairs, (x_recon, true_sim) = data

        x_pairs = tf.cast(x_pairs, tf.float32)
        x_recon = tf.cast(x_recon, tf.float32)
        true_sim = tf.cast(true_sim, tf.float32)


        # Record operations so TensorFlow can calculate gradients
        # and update the encoder/decoder weights.
        with tf.GradientTape() as tape:

            # Encode every training pair into a single learned
            # kernel value.
            k_flat = self.encoder(x_pairs)

            # Reshape the flattened kernel values into an N x N matrix.
            # Each entry K[i,j] represents the learned similarity
            # between training samples i and j.
            K = tf.reshape(k_flat, (self.N, self.N))


            # Reconstruction Loss

            # Decode the learned representation back into the
            # original six-dimensional pairwise input.
            x_hat = self.decoder(k_flat)

            # Penalize differences between the original pairwise
            # input and its reconstruction.
            recon_loss = tf.reduce_mean(tf.square(x_recon - x_hat))


            # Similarity Loss

            # Encourage the learned kernel values to reproduce
            # the similarity values calculated from the normalized
            # Euclidean distances between training samples.
            sim_loss = tf.reduce_mean(tf.square(k_flat - true_sim))


            # Kernel Regression Consistency Loss

            # Add observation noise to the diagonal of the kernel.
            # This improves numerical stability when the kernel
            # matrix is inverted.
            K_reg = (K + noise_var * tf.eye(self.N, dtype=tf.float32))

            # Calculate the inverse of the regularized training kernel.
            K_inv = tf.linalg.inv(K_reg)

            # Use the learned kernel to reconstruct the known
            # training deviation values.
            Y_hat = K @ (K_inv @ self.y_targets)

            # Penalize disagreement between the kernel regression
            # predictions and the known training deviations.
            reg_loss = tf.reduce_mean(tf.square(Y_hat - self.y_targets))


            # Total Loss

            # Combine the three objectives into the final loss.
            # This corresponds to the loss formulation described
            # in the paper:
            # L_TOTAL = L_RECON + lambda_1 L_SIM + lambda_2 L_K
            loss = (
                W_RECON * recon_loss
                + W_SIM * sim_loss
                + W_REG * reg_loss
            )

        grads = tape.gradient(loss, self.trainable_variables)

        # Update the model parameters using the Adam optimizer.
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))


        # Return the individual loss components so that they can
        # be monitored during training if desired.
        return {
            "loss": loss,
            "recon": recon_loss,
            "sim": sim_loss,
            "reg": reg_loss,
        }


# Experiment Function

results = []

def run_experiment(SEED):

    tf.random.set_seed(SEED)
    np.random.seed(SEED)


    # Store the prediction error from each LOOCV iteration.
    mse_list = []
    mae_list = []


    # Leave-One-Out Cross-Validation

    # Each iteration removes one sample from the dataset,
    # trains the model using all remaining samples, and then
    # predicts the held-out sample.
    for test_idx in range(len(input_data)):

        # Remove the current sample from the training data.
        train_input = np.delete(input_data, test_idx, axis=0)
        train_dev_raw = np.delete(deviations, test_idx, axis=0)

        # The single removed sample becomes the test point.
        test_input = input_data[test_idx:test_idx + 1]

        test_dev = deviations[test_idx:test_idx + 1]


        # Number of input features. This allows for more features to be added if desired.
        n_features = train_input.shape[1]


        # Min-Max Normalization

        # Calculate normalization ranges using ONLY the training
        # data. This prevents information from the held-out test
        # sample from leaking into the training process.
        col_min = train_input.min(axis=0)
        col_max = train_input.max(axis=0)
        dev_min = train_dev_raw.min()
        dev_max = train_dev_raw.max()

        # Normalize the training deviation values to [0, 1].
        train_dev = ((train_dev_raw - dev_min) / (dev_max - dev_min))

        # Number of training samples remaining after the
        # current sample has been removed.
        N = train_input.shape[0]


        # Construct All Training Pairs

        # Create every possible ordered pair of training samples.

        # For N training samples, this produces N^2 pairwise inputs.
        # Each pair contains six values:

        # [printer, cure, support, printer, cure, support]
        pairs = np.array(
            [np.concatenate(p)
                for p in product(
                    train_input,
                    repeat=2)
            ], dtype=np.float32)


        # Normalize the first and second members of each pair
        # using the training-data min/max values calculated above.
        A = (pairs[:, :n_features] - col_min) / (col_max - col_min)
        B = (pairs[:, n_features:] - col_min) / (col_max - col_min)
        x_pairs = np.hstack([A, B]).astype(np.float32)


        # Construct Target Similarity Matrix

        # Calculate the Euclidean distance between every pair
        # of normalized training samples.
        dist = np.linalg.norm(A - B, axis=1).reshape(N, N)


        # Convert distance into a similarity measure.
        # Smaller distances produce larger similarity values.
        true_sim = ((1.0 + epsilon) / (dist + epsilon))
        true_sim = np.log1p(true_sim)
        true_sim /= true_sim.max()
        true_sim_flat = true_sim.reshape(-1, 1).astype(np.float32)


        # TensorFlow Dataset

        # Create a dataset containing all N^2 pairwise samples.
        # Full-batch training is used so that the entire learned
        # kernel is considered during each optimization step.
        dataset = tf.data.Dataset.from_tensor_slices((x_pairs, (x_pairs, true_sim_flat))).batch(N * N)


        # Encoder

        # The encoder maps each six-dimensional pairwise input
        # to a single learned kernel value.

        # The final Softplus activation ensures that the learned
        # kernel values remain positive.

        # The number of neurons in each layer adn number of layers can be altered to change the encoder architecture.
        encoder = keras.Sequential([
            # The number in this one line below must be changed if more input features are added.
            # Currenly there are three features (Printer Number, Cure Time, Support Size) so 6 is used.
            # If a user wished to include four feature, the 6 must be changed to an 8.
            # If a user wished to include nine features, the 6 must be changed to an 18.
            keras.layers.Input(shape=(6,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(4, activation="relu"),
            keras.layers.Dense(1, activation="softplus")
        ])



        # Decoder

        # The number of neurons in each layer adn number of layers can be altered to change the decoder architecture.

        decoder = keras.Sequential([
            keras.layers.Input(shape=(1,)),
            keras.layers.Dense(4, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            # The number in this one line below must be changed if more input features are added.
            # Currenly there are three features (Printer Number, Cure Time, Support Size) so 6 is used.
            # If a user wished to include four feature, the 6 must be changed to an 8.
            # If a user wished to include nine features, the 6 must be changed to an 18.
            keras.layers.Dense(6)

        ])



        # Model Training

        # Combine the encoder and decoder with the custom
        # three-component loss function.
        model = FullKernelModel(encoder, decoder, train_input, train_dev)


        # Adam is used to optimize the autoencoder parameters.
        # The learning rate matches the value specified in the paper.
        model.compile(optimizer=keras.optimizers.Adam(3e-3))

        # The number of epochs matches the value specified in the paper and can be altered.
        model.fit(dataset, epochs=200, verbose=0)


        # Construct Test-to-Training Pairs

        # Pair the held-out test sample with every training sample.
        # These pairs are used to determine how the test sample
        # relates to the learned training kernel.
        combined = np.array(
            [np.concatenate((test_input[0], t))
                for t in train_input], dtype=np.float32)


        # Normalize the test-training pairs using the training
        # data ranges established earlier.
        A = (combined[:, :n_features] - col_min) / (col_max - col_min)
        B = (combined[:, n_features:] - col_min) / (col_max - col_min)
        comb_norm = np.hstack([A, B]).astype(np.float32)


        # Learned Training Kernel

        # Encode all training-training pairs to reconstruct
        # the final learned N x N kernel.
        K = encoder.predict(x_pairs, verbose=0).reshape(N, N)


        # Add observation noise to make the kernel matrix
        # numerically stable before inversion.
        K_reg = (K + noise_var * np.eye(N, dtype=np.float32))
        K_inv = np.linalg.inv(K_reg)


        # Test Prediction

        # Encode the test-training pairs to obtain the kernel
        # vector K(x*, x) between the held-out sample and
        # every training sample.
        k = encoder.predict(comb_norm, verbose=0).reshape(1, N)


        # Perform the GP-inspired kernel regression:
        # f(x*) = K(x*, x) [K(x,x) + sigma^2 I]^-1 y

        # The result is initially in the normalized deviation space.
        fx_norm = (k @ K_inv) @ train_dev

        # Convert the prediction back to the original deviation scale.
        fx = (fx_norm * (dev_max - dev_min) + dev_min)


        # Prediction Uncertainty

        # Construct the test point paired with itself.
        # This provides K(x*, x*) for estimating predictive variance.
        x_star_pair = np.concatenate((test_input[0], test_input[0]))[None, :]

        # Normalize the test-test pair using the training ranges.
        A_star = (x_star_pair[:, :n_features] - col_min) / (col_max - col_min)
        B_star = (x_star_pair[:, n_features:] - col_min) / (col_max - col_min)

        # Estimate the learned self-similarity K(x*, x*).
        k_star_star = encoder.predict(np.hstack([A_star, B_star]), verbose=0)[0, 0]


        # Calculate the predictive variance using the
        # GP-inspired variance expression.
        raw_var = float(k_star_star - (k @ K_inv @ k.T)[0, 0] + noise_var)


        # Protect against small negative values caused by
        # floating-point numerical errors.
        var = max(abs(raw_var), 1e-10)

        # Convert variance to standard deviation.
        std = np.sqrt(var)

        # Convert uncertainty from normalized deviation units
        # back to the original measurement scale.
        std_real = (std * (dev_max - dev_min))

        # Calculate an approximate 95% confidence interval
        # assuming a normal predictive distribution.
        lower = (fx[0, 0] - 1.96 * std_real)

        upper = (fx[0, 0] + 1.96 * std_real)


        # Record Test Results

        x = test_input[0]
        true_dev = test_dev[0, 0]
        pred_dev = fx[0, 0]

        # Display the prediction, true value, and estimated
        # uncertainty for the current held-out sample.
        input_str = ", ".join(f"{v:.3f}"
            for v in x)

        print(
            f"Test {test_idx:02d} | "
            f"Input: [{input_str}] | "
            f"True: [{true_dev:.4f}] | "
            f"Pred: [{fx[0, 0]:.4f}] | "
            f"CI95: [{lower:.10f}, {upper:.10f}] | "
            f"σ: {std_real:.10f}"
        )


        # Store the prediction for later analysis or export.
        results.append({
            "index": test_idx,
            "input": x.copy(),
            "true_deviation": true_dev,
            "predicted_deviation": pred_dev,
        })


        # Calculate the prediction error for this LOOCV iteration.
        mse_list.append(np.mean((test_dev - fx) ** 2))
        mae_list.append(np.mean(np.abs(test_dev - fx)))


    # Return the average LOOCV performance across all held-out samples.
    return (np.mean(mse_list), np.mean(mae_list), results)

# ======================================================
# Main Experiment
# ======================================================

if __name__ == "__main__":

    # Create the output directory if it does not already exist.
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Track the total execution time.
    total_start = time.time()

    run_start = time.time()

    # Have the option to change the seed for each independent experiment while
    # keeping the overall experiment reproducible.
    SEED = BASE_SEED

    # Clear any previous results before beginning a new run.
    results.clear()

    # Run the complete LOOCV experiment.
    mse, mae, run_results = run_experiment(SEED)

    # Calculate execution times.
    run_time = time.time() - run_start
    total_time = time.time() - total_start

    # Final Results

    print("\n===== PURE LOOCV (NO VALIDATION) =====")
    print(f"MSE = {mse:.6f}")
    print(f"MAE = {mae:.6f}")
    print(f"Run time: {run_time:.2f} seconds")


    # Save the individual LOOCV predictions so they can be
    # analyzed later without rerunning the model.
    np.save(os.path.join(SAVE_DIR, "predictions.npy"), run_results)


    # Save a human-readable summary of the experiment.
    with open(os.path.join(SAVE_DIR, "summary.txt"), "w") as f:
        f.write(f"Run ID: {run_id}\n")
        f.write(f"Seed: {SEED}\n")
        f.write(f"MSE: {mse:.6f}\n")
        f.write(f"MAE: {mae:.6f}\n")
        f.write(f"Run time: {run_time:.2f} seconds\n")
        f.write(f"Total time: {total_time:.2f} seconds\n")

    print(f"Results saved to '{SAVE_DIR}/'")
    print("Total elapsed time:", total_time, "seconds")
