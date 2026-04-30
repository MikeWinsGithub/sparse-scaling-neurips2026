# Scaling Collapse in Neural Networks

This repository contains code to reproduce experiments demonstrating **scaling collapse** in neural network generalization.

## Overview

When training neural networks, the test loss depends on both:
- **N**: Model size (number of parameters/features)
- **D**: Dataset size (number of training examples)

The key finding is that under power-law data distributions, the loss exhibits **universal scaling collapse**: curves for different model sizes collapse onto a single curve when properly rescaled.

Specifically, plotting:
- x-axis: `D^(1/(1+α₁)) / N`
- y-axis: `Loss × N^(α₁+α₂+1)`

reveals a universal curve with a **critical point** separating:
- **Data-limited regime** (left): More data helps, model is underfitting
- **Model-limited regime** (right): More parameters help, model is underfitting capacity

## Quick Start

```bash
# 1. Run experiment (generates results)
python run_experiment.py --rounds 5

# 2. Generate figures (Jupyter notebook)
jupyter notebook make_figures.ipynb
```

## Files

- `run_experiment.py` - Main experiment script. Computes loss over a grid of (N, D) values.
- `make_figures.ipynb` - Generates figures from experiment results.
- `SparseScaling2.ipynb` - Companion analysis notebook.
- `results/` - Output directory for experiment data (created automatically)
- `figures/` - Output directory for figures (created automatically)

## Requirements

- Python 3.7+
- NumPy
- SciPy
- Matplotlib

Install with:
```bash
pip install numpy scipy matplotlib
```

## Experiment Details

The experiment uses a **random features model** where:
- Features have power-law distributed probabilities: `p_i ~ i^(-α₁-1)`
- Features have power-law distributed magnitudes: `|w_i| ~ i^(-α₂-1)/2`

Default parameters:
- `α₁ = 1.0` (feature probability decay)
- `α₂ = 0.3` (feature magnitude decay)
- `M = 20000` (total feature space dimension)
- `N ∈ [10, 1000]` (21 model sizes, log-spaced)
- `D ∈ [10, 10000]` (31 dataset sizes, log-spaced)

## Output Figures

1. **Scaling Collapse** (`scaling_collapse.png`): Shows universal collapse when axes are properly rescaled. The red dashed line marks the critical point.

2. **Compute Scaling** (`compute_scaling.png`): Shows loss vs compute with theoretical power-law prediction. Compute is measured as `N × D × min(N, D)`.

## Running Multiple Rounds

For cleaner results, run multiple independent rounds and average:

```bash
# Run 10 rounds (takes longer but reduces noise)
python run_experiment.py --rounds 10

# Generate figures from averaged results
jupyter notebook make_figures.ipynb
```

## Citation

If you use this code, please cite the relevant paper on scaling laws and neural network generalization.

## License

MIT License
