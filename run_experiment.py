"""
Scaling Collapse Experiment
===========================

This script runs experiments to study scaling collapse in neural network
generalization as a function of model size (N) and dataset size (D/T).

The experiment computes the expected loss for a random features model with
power-law distributed feature probabilities and magnitudes, controlled by
exponents alpha1 and alpha2.

The key finding is that when properly rescaled, the loss curves for different
model sizes collapse onto a universal curve, revealing a phase transition
at a critical point.

Usage:
    python run_experiment.py [--rounds N]

Output:
    - results/resultsSparseRound{i}.npy: Loss values on (N, T) grid for each round
    - results/experiment_log.txt: Progress log

The experiment is designed to be run multiple times (rounds) to reduce noise
through averaging. Each round produces independent results that can be combined
by the figure generation script.
"""

import numpy as np
import time
import os
import argparse
from multiprocessing import Pool, cpu_count
from functools import partial

# =============================================================================
# THREADING CONFIGURATION
# =============================================================================
# Control NumPy threading to avoid over-subscription when using multiprocessing.
# Each process will use only 1 thread, giving clean parallelism.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# =============================================================================
# EXPERIMENT PARAMETERS
# =============================================================================

# Feature space dimension (number of possible features)
M = 20000

# Power-law exponents for the feature distribution:
#   - alpha1 controls feature probability decay: p_i ~ i^(-alpha1-1)
#   - alpha2 controls feature magnitude decay: |w_i| ~ i^(-alpha2-1)/2
# These determine the effective dimension and hardness of the learning problem.
ALPHA1 = 1.0
ALPHA2 = 0.3

# Grid of model sizes (N) and dataset sizes (T) to evaluate
NUM_NS = 21  # Number of N values
NUM_TS = 31  # Number of T values
NS = np.logspace(1, 3, NUM_NS)  # N from 10 to 1000
TS = np.logspace(1, 4, NUM_TS)  # T from 10 to 10000

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def compute_cost(N, T):
    """
    Estimate computational cost for a single (N, T) experiment.
    Used to adaptively set the number of trials.
    """
    return N * T * min(N, T)


def generate_sparse_matrix(M, T, ps, mags):
    """
    Generate a TxM sparse data matrix with power-law structured randomness.

    For each feature i (row in the transposed view):
    - Elements are 0 with probability 1 - p[i]
    - +mags[i] with probability p[i]/2
    - -mags[i] with probability p[i]/2

    This creates data where high-index features are exponentially rarer
    and weaker, mimicking realistic data structure.

    Parameters:
        M: Number of features
        T: Number of data points
        ps: Array of probabilities for each feature
        mags: Array of magnitudes for each feature

    Returns:
        TxM numpy array (dense, for compatibility)
    """
    matrix = np.zeros((M, T))
    for i in range(M):
        probs = [ps[i]/2, 1 - ps[i], ps[i]/2]
        choices = [-mags[i], 0, mags[i]]
        matrix[i] = np.random.choice(choices, size=T, p=probs)
    return matrix.T  # Return TxM


def run_single_trial(N, T, ps, mags, M):
    """
    Run a single trial of the random features experiment.

    The experiment:
    1. Generates random sparse data matrix X (TxM)
    2. Projects through random features U (MxN)
    3. Computes the pseudoinverse predictor
    4. Measures expected loss under the power-law feature distribution

    Parameters:
        N: Model size (number of random features)
        T: Dataset size (number of training points)
        ps: Feature probability array
        mags: Feature magnitude array
        M: Total number of features

    Returns:
        float: Expected loss for this trial
    """
    # Precompute feature weights
    factors = ps * mags**2

    # Generate random data matrix (TxM)
    xs = generate_sparse_matrix(M, T, ps, mags)

    # Generate random feature matrix (MxN)
    us = np.random.normal(scale=1/np.sqrt(M), size=(M, N))

    # Project data through random features: phis is TxN
    phis = xs @ us

    # Compute pseudoinverse predictor
    phis_inv = np.linalg.pinv(phis, rcond=1e-9)
    toMult = us @ phis_inv  # MxT
    toMultScaled = toMult * factors[:, np.newaxis]

    # Compute expected loss in three terms (for numerical stability)
    term1 = np.sum(factors)  # Constant term
    term2 = -2 * np.sum(toMultScaled * xs.T)  # Cross term
    term3 = np.sum((xs @ xs.T) * (toMultScaled.T @ toMult))  # Quadratic term

    return term1 + term2 + term3


def process_single_case(args, ps, mags, M):
    """
    Process a single (N, T) grid point with adaptive number of trials.

    The number of trials is chosen to give roughly equal total compute
    across grid points: more trials for cheap (small N, T) cases,
    fewer trials for expensive (large N, T) cases.

    Parameters:
        args: Tuple of (i, j, N, T) where i, j are grid indices
        ps, mags, M: Experiment parameters (passed via partial)

    Returns:
        Tuple of (i, j, N, T, mean_loss, num_trials, timestamp)
    """
    i, j, N, T = args

    # Adaptive number of trials based on computational cost
    cost = compute_cost(N, T)
    num_trials = max(2, int(10**6 / cost))

    # Run trials and average
    total_loss = 0
    for _ in range(num_trials):
        total_loss += run_single_trial(N, T, ps, mags, M)
    mean_loss = total_loss / num_trials

    timestamp = time.ctime()
    return (i, j, N, T, mean_loss, num_trials, timestamp)


# =============================================================================
# MAIN EXPERIMENT LOOP
# =============================================================================

def run_experiment_round(round_num, output_dir):
    """
    Run one complete round of the experiment over the full (N, T) grid.

    Parameters:
        round_num: Index of this round (for output filename)
        output_dir: Directory to save results
    """
    # Setup feature probability and magnitude arrays
    indices = np.arange(M) + 1
    ps = np.power(indices, -ALPHA1 - 1)
    mags = np.power(indices, (-ALPHA2 - 1) / 2)

    # Initialize results array
    results = np.zeros((NUM_NS, NUM_TS))

    # Create list of all tasks
    tasks = []
    for i in range(NUM_NS):
        N_val = int(NS[i])
        for j in range(NUM_TS):
            T_val = int(TS[j])
            tasks.append((i, j, N_val, T_val))

    # Setup multiprocessing
    max_cores = cpu_count()
    num_processes = max(1, max_cores - 1)

    print(f"Round {round_num}: Running {len(tasks)} tasks on {num_processes} cores...")

    # Create partial function with fixed parameters
    process_func = partial(process_single_case, ps=ps, mags=mags, M=M)

    # Process in parallel
    completed = 0
    with Pool(processes=num_processes) as pool:
        for result in pool.imap_unordered(process_func, tasks, chunksize=1):
            i, j, N_val, T_val, mean_loss, num_trials, timestamp = result
            results[i, j] = mean_loss
            completed += 1

            if completed % 50 == 0:
                print(f"  Progress: {completed}/{len(tasks)} tasks complete")

    # Save results
    output_file = os.path.join(output_dir, f"resultsSparseRound{round_num}.npy")
    np.save(output_file, results)
    print(f"Round {round_num} complete. Saved to {output_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run scaling collapse experiment")
    parser.add_argument("--rounds", type=int, default=1,
                        help="Number of independent rounds to run (default: 1)")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Directory to save results (default: results)")
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Log experiment parameters
    log_file = os.path.join(args.output_dir, "experiment_log.txt")
    with open(log_file, "w") as f:
        f.write("Scaling Collapse Experiment\n")
        f.write("=" * 40 + "\n")
        f.write(f"M (feature dim): {M}\n")
        f.write(f"alpha1: {ALPHA1}\n")
        f.write(f"alpha2: {ALPHA2}\n")
        f.write(f"N range: {NS[0]:.0f} to {NS[-1]:.0f} ({NUM_NS} values)\n")
        f.write(f"T range: {TS[0]:.0f} to {TS[-1]:.0f} ({NUM_TS} values)\n")
        f.write(f"Rounds: {args.rounds}\n")
        f.write(f"Start time: {time.ctime()}\n")
        f.write("=" * 40 + "\n\n")

    print("Scaling Collapse Experiment")
    print("=" * 40)
    print(f"Parameters: M={M}, alpha1={ALPHA1}, alpha2={ALPHA2}")
    print(f"Grid: {NUM_NS} x {NUM_TS} = {NUM_NS * NUM_TS} points")
    print(f"Running {args.rounds} round(s)...")
    print()

    # Run experiment rounds
    for round_num in range(args.rounds):
        run_experiment_round(round_num, args.output_dir)

    print()
    print("Experiment complete!")
    print(f"Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
