# SymDer Lorenz Model - Result Analysis Guide

## Overview

This guide explains how to use the `analyze_lorenz_results.py` script to generate comprehensive analysis of the trained SymDer Lorenz model.

## Quick Start

### 1. Train the Model (if not already done)

```bash
python lorenz_model.py --output ./lorenz_run0/ --visible 0 1
```

This will:
- Generate dataset: `./data/lorenz.npz`
- Train the model for 50,000 steps
- Save trained parameters: `./lorenz_run0/best.pt`

### 2. Run Complete Analysis

```bash
python analyze_lorenz_results.py
```

Or with custom paths:

```bash
python analyze_lorenz_results.py \
    --model ./lorenz_run0/best.pt \
    --dataset ./data/lorenz.npz \
    --output ./result
```

## Generated Results

The script will create a `result/` folder containing:

### File 1: `1_model_parameters.txt`

**Content:**
- ✅ **Encoder Parameters**: All CNN layer weights and biases
- ✅ **Symbolic Model Parameters**:
  - Linear coefficients (3×3 matrix)
  - Quadratic coefficients (3×3×3 tensor)
- ✅ **Function Library**: List of basis functions used
- ✅ **Sparsity Analysis**: Non-zero parameter counts

**Example excerpt:**
```
LINEAR TERMS (Library: [u, v, w]):
Coefficient matrix W:
     u          v          w
du/dt  -9.9823    10.0142     0.0023  (bias: 0.0001)
dv/dt  27.9891    -0.9987    -0.0034  (bias: 0.0012)
dw/dt   0.0012     0.0008    -2.6654  (bias: 0.0000)

Sparsity: 67.3%
```

### File 2: `2_symbolic_equations.txt`

**Content:**
- ✅ **True Lorenz Equations**: Standard form with σ=10, β=8/3, ρ=28
- ✅ **Discovered Equations**: Learned from data
- ✅ **Coefficient Comparison**: Side-by-side comparison with errors

**Example excerpt:**
```
TRUE LORENZ SYSTEM:
du/dt = -10u + 10v
dv/dt = 28u - v - uw
dw/dt = -2.6667w + uv

DISCOVERED EQUATIONS:
du/dt = -9.9823·u + 10.0142·v
dv/dt = +27.9891·u -0.9987·v -0.9956·u·w
dw/dt = -2.6654·w +0.9987·u·v

COEFFICIENT COMPARISON:
Term       True         Discovered   Error        Rel. Error
du/dt: u   -10.0000    -9.9823      +0.0177      0.18%
du/dt: v   +10.0000    +10.0142     +0.0142      0.14%
...
Average Relative Error: 0.35%
```

### File 3: `3_phase_space_comparison.png`

**Content:**
- ✅ **3D Phase Space Plot**: Blue (ground truth) vs Red (identified system)
- ✅ **2D Projections**: u-v, u-w, v-w planes
- High-resolution (300 DPI) for publication

**What to look for:**
- Overlap between blue and red curves indicates good identification
- Lorenz butterfly attractor shape should be preserved

### File 4: `3_reconstruction_errors.png`

**Content:**
- ✅ **Error Time Series**: |u_true - u_recon|, |v_true - v_recon|, |w_true - w_recon|
- ✅ **Mean Error Lines**: Dashed lines showing average error
- Shows how reconstruction quality varies over time

### File 5: `4_runtime_statistics.txt`

**Content:**
- ✅ **Timing Information**: Loading time, analysis time
- ✅ **Dataset Statistics**: Time steps, variables, dt
- ✅ **Model Architecture**: Layer details
- ✅ **Performance Metrics**: MAE, RMSE for each variable
- ✅ **Equation Quality**: Average relative error in coefficients
- ✅ **File List**: Summary of all generated files

**Example excerpt:**
```
TIMING:
Data/Model Loading Time: 2.34 seconds
Total Analysis Time: 8.67 seconds

PERFORMANCE METRICS:
Hidden state (w) reconstruction:
  MAE:  0.123456
  RMSE: 0.234567
  Max Error: 1.234567

EQUATION DISCOVERY QUALITY:
Average Relative Error: 0.35%
```

## Understanding the Results

### What Makes a Good Result?

1. **Low Reconstruction Error**
   - MAE < 1.0 for all variables
   - RMSE < 2.0 for all variables

2. **High Equation Accuracy**
   - Relative error < 5% for key coefficients
   - Correct sparsity pattern (only physically meaningful terms are non-zero)

3. **Visual Match**
   - 3D trajectories overlap
   - Attractor shape preserved

### Common Issues

❌ **High Error in w (hidden state)**
- Solution: Train longer, adjust encoder architecture

❌ **Wrong Coefficients**
- Solution: Check sparsity threshold, train longer

❌ **Trajectories Diverge**
- Solution: Hidden state reconstruction needs improvement

## Advanced Usage

### Analyzing Different Training Runs

```bash
# Compare multiple runs
python analyze_lorenz_results.py --model ./lorenz_run1/best.pt --output ./result_run1
python analyze_lorenz_results.py --model ./lorenz_run2/best.pt --output ./result_run2
```

### Custom Visible Variables

If you trained with different visible variables (e.g., --visible 0 2):

```bash
python lorenz_model.py --visible 0 2 --output ./lorenz_run_02/
python analyze_lorenz_results.py --model ./lorenz_run_02/best.pt --output ./result_02
```

## Technical Details

### Model Architecture

**Encoder (CNN):**
```
Input (9998, 2) [u, v observations]
  ↓
Conv1D(128, kernel=9) + ReLU  →  (9990, 128)
  ↓
Conv1D(128, kernel=1) + ReLU  →  (9990, 128)
  ↓
Conv1D(1, kernel=1)            →  (9990, 1) [w reconstructed]
  ↓
Concatenate with visible      →  (9990, 3) [u, v, w]
```

**Symbolic Model:**
```
z = [u, v, w]  (3D state)

F(z) = Linear(z) + Quadratic(z)
     = W·z + b + Σ(a_ijk · z_i · z_j)

dz/dt = F(z)
```

**Library Functions:**
- Linear: u, v, w (3 terms)
- Quadratic: u², uv, uw, v², vw, w² (6 terms)
- Total: 9 basis functions per equation
- Total parameters: 27 (3 equations × 9 terms)

### SymDer Time Derivatives

The script doesn't re-compute SymDer derivatives (already in model), but you can access them:

```python
from utils import load_pytree

# Load model
data = load_pytree('./lorenz_run0/best.pt')
params = data['params']

# sym_deriv_x from training already contains:
# - du/dt, d²u/dt² (1st and 2nd derivatives of u)
# - dv/dt, d²v/dt² (1st and 2nd derivatives of v)
```

## Troubleshooting

### Import Errors

```bash
# Make sure you're in the symder directory
cd c:\Users\Public\Documents\GitHub\symder

# Install dependencies
pip install jax jaxlib dm-haiku optax numpy scipy scikit-learn matplotlib
```

### File Not Found

```bash
# Train model first
python lorenz_model.py

# Then analyze
python analyze_lorenz_results.py
```

### Empty Plots

Make sure matplotlib backend is installed:
```bash
pip install matplotlib pillow
```

## Citation

If you use this analysis in your research, please cite:

```bibtex
@article{symder2022,
  title={Discovering sparse interpretable dynamics from partial observations},
  journal={Communications Physics},
  year={2022},
  url={https://doi.org/10.1038/s42005-022-00987-z}
}
```

## Contact

For questions or issues:
- GitHub: https://github.com/peterparity/symder
- Paper: https://doi.org/10.1038/s42005-022-00987-z
