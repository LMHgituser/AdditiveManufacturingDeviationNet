Real/Experimental Data Overview

This repository contains the implementation of a kernel-based neural model for predicting deviation values from structured input data using an encoder–decoder architecture and kernel regression.

Data pertaining to this overview is shown in FormtestPartData.csv


Dataset Description
The dataset consists of 30 samples, where each sample includes:
  Column 1: Category / group identifier (integer)
  Column 2: Process parameter (continuous)
  Column 3: Process parameter (continuous)
Target:
  Deviation value (continuous scalar)


Model Configuration and Experimental Setup
1. Hyperparameters
  The final model configuration used for all reported results:
  Reconstruction loss weight: 1.0
  Similarity loss weight (λ₁): 0.05
  Kernel regression loss weight (λ₂): 0.05
  Noise variance: 0.01
  Optimizer: Adam (learning rate = 0.003)
  Training epochs: 200

2. Data Preprocessing
  The input data was preprocessed using:
    Min–max normalization
    Scaling applied per LOOCV split
    Normalization parameters (min/max) computed only from training data
    Test samples were scaled using the corresponding training split parameters
    This avoids data leakage and ensures proper validation.

3. Model Architecture
  The model consists of an encoder–decoder structure:
    Encoder:
      Input: 6 features (pairwise concatenation)
      Layers: 64 → 32 → 16 → 4 → 1
      Activation: ReLU (hidden), Softplus (output)
    Decoder:
      Layers: 1 → 4 → 16 → 32 → 64 → 6
      Activation: ReLU (hidden), Linear (output)

4. Validation Method
  Model performance was evaluated using:
    Leave-One-Out Cross-Validation (LOOCV)
    Total samples: 30
    For each iteration:
      One sample held out for testing
      Remaining samples used for training
    No separate validation set was used

5. Randomization
  Random seed initialized 

---------------------------------------------------------------------------------------------------------------------------------------------------------------

Simulated Data Overview

This repository also contains the implementation of a kernel-based neural model for predicting simulated deviation values.

Data pertaining to this overview is shown in AllSimulatedPartData.csv & 20%SimulatedPartDataUsedforTesting.csv


Dataset Description
The dataset consists of samples with:
  Column 1: Category / group identifier (integer)
  Column 2: Process parameter (continuous)
  Column 3: Process parameter (continuous)
Target:
  Deviation vector (4-dimensional) representing multiple output responses per data point (continuous)


Data Generation
The dataset used in this study is synthetically generated to simulate realistic manufacturing variability across multiple printers and process conditions.
Simulation Overview
  Number of printers: 15
  Number of parts: 150
  Output dimension: 4 deviation values per sample
Each data point is generated as: 𝑦𝑖𝑗=𝜇(𝑥𝑖)+𝑏𝑗+𝜖
Where:
  𝑥𝑖: process parameters (cure time, support thickness)
  𝑏𝑗: printer-specific bias
  𝜖: stochastic process noise
Process Model
The baseline deviation function is defined as a quadratic penalty around optimal settings:
  Optimal cure time: 60
  Optimal support thickness: 0.5
Deviations increase as parameters move away from these optima.


Printer Variability
  Each printer has a bias vector sampled from a multivariate normal distribution
  Printers share a correlated family structure controlled by:  ρ=0.7
This creates realistic similarity between printers while preserving individual variation


Noise Model
Additive Gaussian noise is applied:
  Correlated across output dimensions
Ensures variability across repeated measurements


Constraints
Outputs are clipped to remain positive:
  Minimum value: 0.01

Model Configuration and Experimental Setup
1. Data Processing
Min–max normalization is applied to both inputs and targets
Scaling is performed using training data only
  Input normalization uses training set min/max per feature
  Target normalization uses training set min/max per output dimension
Test data is scaled using the corresponding training parameters
This prevents data leakage and ensures valid evaluation.


2. Model Architecture
The model uses an encoder–decoder structure:
  Encoder:
    Input: 6 features (pairwise concatenated samples)
    Layers: 64 → 32 → 16 → 2 → 1
    Activations: ReLU (hidden), Softplus (output)
  Decoder:
    Layers:
    1 → 2 → 16 → 32 → 64 → 6
    Activations: ReLU (hidden), Linear (output)


3. Training Configuration
Reconstruction loss weight: 1.0
Similarity loss weight (λ₁): 0.1
Kernel regression loss weight (λ₂): 0.1
Noise variance: 0.01
Optimizer: Adam (learning rate = 0.003)
Training epochs: 300


4. Validation Method
Data is split into:
  80% training
  20% testing
The split is randomized with a fixed seed (np.random.seed(42))
Model performance is evaluated on the held-out test set


Additional Implementation Details
Pairwise combinations of training samples are used to construct kernel inputs
A learned kernel matrix is regularized and inverted during training
Predictions are generated using kernel regression on encoded similarities
Output predictions are constrained to be non-negative before rescaling
