"""
SymDer Lorenz Model - Complete Result Analysis
===============================================
This script analyzes the trained Lorenz model and generates comprehensive results.
"""

import os
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import json

import jax
import jax.numpy as jnp
import haiku as hk
from functools import partial

# Import from the codebase
from data.utils import load_dataset
from data.lorenz import generate_dataset
from encoder.utils import concat_visible
from symder.sym_models import SymModel, Quadratic, rescale_z
from symder.symder import get_symder_apply, get_model_apply
from utils import load_pytree


class LorenzResultAnalyzer:
    def __init__(self, model_path='./lorenz_run0/best.pt',
                 dataset_path='./data/lorenz.npz',
                 output_dir='./result'):
        """
        Initialize the analyzer

        Args:
            model_path: Path to trained model parameters
            dataset_path: Path to dataset
            output_dir: Output directory for results
        """
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.output_dir = output_dir

        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # True Lorenz parameters
        self.sigma_true = 10.0
        self.beta_true = 8.0 / 3.0
        self.rho_true = 28.0

        print(f"Results will be saved to: {output_dir}")

    def load_data_and_model(self):
        """Load dataset and trained model"""
        print("\n" + "="*60)
        print("LOADING DATA AND MODEL")
        print("="*60)

        start_time = time.time()

        # Load dataset
        print(f"\nLoading dataset from: {self.dataset_path}")
        self.scaled_data, self.scale, self.gen_kwargs, self.raw_sol = load_dataset(
            self.dataset_path, get_raw_sol=True
        )
        print(f"  Dataset shape: {self.scaled_data.shape}")
        print(f"  Scale shape: {self.scale.shape}")
        print(f"  Raw solution shape: {self.raw_sol.shape}")

        # Load trained model
        print(f"\nLoading trained model from: {self.model_path}")
        saved_data = load_pytree(self.model_path)
        self.best_params = saved_data['params']
        self.sparse_mask = saved_data['sparse_mask']

        self.load_time = time.time() - start_time
        print(f"\nLoading completed in {self.load_time:.2f} seconds")

    def analyze_parameters(self):
        """Analyze and save model parameters"""
        print("\n" + "="*60)
        print("ANALYZING MODEL PARAMETERS")
        print("="*60)

        output_file = os.path.join(self.output_dir, '1_model_parameters.txt')

        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("SYMDER LORENZ MODEL - TRAINED PARAMETERS\n")
            f.write("="*70 + "\n\n")

            # ========== ENCODER PARAMETERS ==========
            f.write("="*70 + "\n")
            f.write("1. ENCODER PARAMETERS (CNN for Hidden State Reconstruction)\n")
            f.write("="*70 + "\n\n")

            encoder_params = self.best_params['encoder']
            total_encoder_params = 0

            for layer_name, layer_params in encoder_params.items():
                f.write(f"\n{layer_name.upper()}:\n")
                f.write("-" * 50 + "\n")

                if 'w' in layer_params:
                    w = layer_params['w']
                    f.write(f"  Weights shape: {w.shape}\n")
                    f.write(f"  Weights stats: min={np.min(w):.4f}, max={np.max(w):.4f}, mean={np.mean(w):.4f}\n")
                    total_encoder_params += w.size

                if 'b' in layer_params:
                    b = layer_params['b']
                    f.write(f"  Bias shape: {b.shape}\n")
                    f.write(f"  Bias stats: min={np.min(b):.4f}, max={np.max(b):.4f}, mean={np.mean(b):.4f}\n")
                    total_encoder_params += b.size

            f.write(f"\nTotal Encoder Parameters: {total_encoder_params:,}\n")

            # ========== SYMBOLIC MODEL PARAMETERS ==========
            f.write("\n\n" + "="*70 + "\n")
            f.write("2. SYMBOLIC MODEL PARAMETERS (Sparse Regression)\n")
            f.write("="*70 + "\n\n")

            sym_params = self.best_params['sym_model']

            # Linear terms
            f.write("LINEAR TERMS (Library: [u, v, w]):\n")
            f.write("-" * 50 + "\n")
            linear_w = sym_params['linear']['w']
            linear_b = sym_params['linear']['b']

            f.write(f"Weight matrix shape: {linear_w.shape}\n")
            f.write(f"Bias vector shape: {linear_b.shape}\n\n")
            f.write("Coefficient matrix W:\n")
            f.write("     u          v          w\n")
            for i, row_name in enumerate(['du/dt', 'dv/dt', 'dw/dt']):
                f.write(f"{row_name:6s}")
                for j in range(3):
                    f.write(f" {linear_w[i,j]:10.6f}")
                f.write(f"  (bias: {linear_b[i]:10.6f})\n")

            # Quadratic terms
            f.write("\n\nQUADRATIC TERMS (Library: [u², uv, uw, v², vw, w²]):\n")
            f.write("-" * 50 + "\n")
            quadratic_w = sym_params['quadratic']['w']
            f.write(f"Tensor shape: {quadratic_w.shape}\n\n")

            # Show non-zero quadratic terms
            threshold = 1e-3
            for i, eq_name in enumerate(['du/dt', 'dv/dt', 'dw/dt']):
                f.write(f"\n{eq_name}:\n")
                nonzero_count = 0
                for j in range(3):
                    for k in range(j, 3):  # Upper triangular
                        coeff = quadratic_w[i, j, k]
                        if abs(coeff) > threshold:
                            var1 = ['u', 'v', 'w'][j]
                            var2 = ['u', 'v', 'w'][k]
                            term = f"{var1}²" if j == k else f"{var1}·{var2}"
                            f.write(f"  {coeff:10.6f} * {term}\n")
                            nonzero_count += 1
                if nonzero_count == 0:
                    f.write("  (all coefficients below threshold)\n")

            # ========== SPARSITY ANALYSIS ==========
            f.write("\n\n" + "="*70 + "\n")
            f.write("3. SPARSITY ANALYSIS\n")
            f.write("="*70 + "\n\n")

            total_linear = linear_w.size + linear_b.size
            nonzero_linear = np.sum(np.abs(linear_w) > threshold) + np.sum(np.abs(linear_b) > threshold)

            total_quad = quadratic_w.size
            nonzero_quad = np.sum(np.abs(quadratic_w) > threshold)

            f.write(f"Linear terms:\n")
            f.write(f"  Total parameters: {total_linear}\n")
            f.write(f"  Non-zero (|x| > {threshold}): {nonzero_linear}\n")
            f.write(f"  Sparsity: {100*(1-nonzero_linear/total_linear):.1f}%\n\n")

            f.write(f"Quadratic terms:\n")
            f.write(f"  Total parameters: {total_quad}\n")
            f.write(f"  Non-zero (|x| > {threshold}): {nonzero_quad}\n")
            f.write(f"  Sparsity: {100*(1-nonzero_quad/total_quad):.1f}%\n\n")

            f.write(f"Overall Symbolic Model:\n")
            f.write(f"  Total parameters: {total_linear + total_quad}\n")
            f.write(f"  Non-zero parameters: {nonzero_linear + nonzero_quad}\n")
            f.write(f"  Sparsity: {100*(1-(nonzero_linear+nonzero_quad)/(total_linear+total_quad)):.1f}%\n")

            # ========== LIBRARY INFORMATION ==========
            f.write("\n\n" + "="*70 + "\n")
            f.write("4. FUNCTION LIBRARY USED\n")
            f.write("="*70 + "\n\n")

            f.write("The symbolic model uses the following function library:\n\n")
            f.write("Linear terms (3 terms):\n")
            f.write("  1. u\n")
            f.write("  2. v\n")
            f.write("  3. w\n\n")

            f.write("Quadratic terms (6 unique terms due to symmetry):\n")
            f.write("  1. u²\n")
            f.write("  2. u·v\n")
            f.write("  3. u·w\n")
            f.write("  4. v²\n")
            f.write("  5. v·w\n")
            f.write("  6. w²\n\n")

            f.write("Total library size: 9 basis functions\n")
            f.write("(Each of 3 equations has access to all 9 basis functions)\n")

        print(f"\nParameters saved to: {output_file}")

        # Store for later use
        self.linear_w = linear_w
        self.linear_b = linear_b
        self.quadratic_w = quadratic_w

    def generate_symbolic_equations(self):
        """Generate and compare symbolic equations"""
        print("\n" + "="*60)
        print("GENERATING SYMBOLIC EQUATIONS")
        print("="*60)

        output_file = os.path.join(self.output_dir, '2_symbolic_equations.txt')

        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("DISCOVERED vs TRUE LORENZ EQUATIONS\n")
            f.write("="*70 + "\n\n")

            # ========== TRUE LORENZ EQUATIONS ==========
            f.write("TRUE LORENZ SYSTEM:\n")
            f.write("-" * 50 + "\n")
            f.write(f"σ = {self.sigma_true}\n")
            f.write(f"β = {self.beta_true:.4f}\n")
            f.write(f"ρ = {self.rho_true}\n\n")

            f.write("du/dt = -σ(u - v) = -10u + 10v\n")
            f.write("dv/dt = ρu - v - uw = 28u - v - uw\n")
            f.write(f"dw/dt = -βw + uv = -{self.beta_true:.4f}w + uv\n\n\n")

            # ========== DISCOVERED EQUATIONS ==========
            f.write("DISCOVERED EQUATIONS (from Symbolic Model):\n")
            f.write("-" * 50 + "\n\n")

            threshold = 1e-3

            for i, eq_name in enumerate(['du/dt', 'dv/dt', 'dw/dt']):
                f.write(f"{eq_name} = ")

                terms = []

                # Bias term
                if abs(self.linear_b[i]) > threshold:
                    terms.append(f"{self.linear_b[i]:.4f}")

                # Linear terms
                for j, var in enumerate(['u', 'v', 'w']):
                    coeff = self.linear_w[i, j]
                    if abs(coeff) > threshold:
                        terms.append(f"{coeff:+.4f}·{var}")

                # Quadratic terms
                for j in range(3):
                    for k in range(j, 3):
                        coeff = self.quadratic_w[i, j, k]
                        if abs(coeff) > threshold:
                            var1 = ['u', 'v', 'w'][j]
                            var2 = ['u', 'v', 'w'][k]
                            term = f"{var1}²" if j == k else f"{var1}·{var2}"
                            terms.append(f"{coeff:+.4f}·{term}")

                if terms:
                    f.write(" ".join(terms))
                else:
                    f.write("0")
                f.write("\n\n")

            # ========== COEFFICIENT COMPARISON ==========
            f.write("\n" + "="*70 + "\n")
            f.write("COEFFICIENT COMPARISON\n")
            f.write("="*70 + "\n\n")

            # Expected coefficients for true Lorenz
            expected = {
                'du/dt': {'u': -10.0, 'v': 10.0, 'w': 0.0},
                'dv/dt': {'u': 28.0, 'v': -1.0, 'w': 0.0, 'uw': -1.0},
                'dw/dt': {'u': 0.0, 'v': 0.0, 'w': -self.beta_true, 'uv': 1.0}
            }

            f.write(f"{'Term':<10} {'True':<12} {'Discovered':<12} {'Error':<12} {'Rel. Error':<12}\n")
            f.write("-" * 70 + "\n")

            # du/dt coefficients
            f.write("\ndu/dt:\n")
            discovered_u = self.linear_w[0, 0]
            discovered_v = self.linear_w[0, 1]

            f.write(f"  {'u':<10} {expected['du/dt']['u']:<12.4f} {discovered_u:<12.4f} "
                   f"{(discovered_u - expected['du/dt']['u']):<12.4f} "
                   f"{abs((discovered_u - expected['du/dt']['u'])/expected['du/dt']['u'])*100:<12.2f}%\n")
            f.write(f"  {'v':<10} {expected['du/dt']['v']:<12.4f} {discovered_v:<12.4f} "
                   f"{(discovered_v - expected['du/dt']['v']):<12.4f} "
                   f"{abs((discovered_v - expected['du/dt']['v'])/expected['du/dt']['v'])*100:<12.2f}%\n")

            # dv/dt coefficients
            f.write("\ndv/dt:\n")
            discovered_u = self.linear_w[1, 0]
            discovered_v = self.linear_w[1, 1]
            discovered_uw = self.quadratic_w[1, 0, 2]  # u*w term

            f.write(f"  {'u':<10} {expected['dv/dt']['u']:<12.4f} {discovered_u:<12.4f} "
                   f"{(discovered_u - expected['dv/dt']['u']):<12.4f} "
                   f"{abs((discovered_u - expected['dv/dt']['u'])/expected['dv/dt']['u'])*100:<12.2f}%\n")
            f.write(f"  {'v':<10} {expected['dv/dt']['v']:<12.4f} {discovered_v:<12.4f} "
                   f"{(discovered_v - expected['dv/dt']['v']):<12.4f} "
                   f"{abs((discovered_v - expected['dv/dt']['v'])/expected['dv/dt']['v'])*100:<12.2f}%\n")
            f.write(f"  {'u·w':<10} {expected['dv/dt']['uw']:<12.4f} {discovered_uw:<12.4f} "
                   f"{(discovered_uw - expected['dv/dt']['uw']):<12.4f} "
                   f"{abs((discovered_uw - expected['dv/dt']['uw'])/expected['dv/dt']['uw'])*100:<12.2f}%\n")

            # dw/dt coefficients
            f.write("\ndw/dt:\n")
            discovered_w = self.linear_w[2, 2]
            discovered_uv = self.quadratic_w[2, 0, 1]  # u*v term

            f.write(f"  {'w':<10} {expected['dw/dt']['w']:<12.4f} {discovered_w:<12.4f} "
                   f"{(discovered_w - expected['dw/dt']['w']):<12.4f} "
                   f"{abs((discovered_w - expected['dw/dt']['w'])/expected['dw/dt']['w'])*100:<12.2f}%\n")
            f.write(f"  {'u·v':<10} {expected['dw/dt']['uv']:<12.4f} {discovered_uv:<12.4f} "
                   f"{(discovered_uv - expected['dw/dt']['uv']):<12.4f} "
                   f"{abs((discovered_uv - expected['dw/dt']['uv'])/expected['dw/dt']['uv'])*100:<12.2f}%\n")

        print(f"\nSymbolic equations saved to: {output_file}")

    def reconstruct_trajectories(self):
        """Reconstruct trajectories using the trained model"""
        print("\n" + "="*60)
        print("RECONSTRUCTING TRAJECTORIES")
        print("="*60)

        # Get model configuration
        num_visible = 2
        num_hidden = 1
        num_der = 2
        # Extract dt from gen_kwargs (might be numpy array)
        dt = self.gen_kwargs.item()['dt'] if hasattr(self.gen_kwargs, 'item') else self.gen_kwargs['dt']

        # Rebuild model
        hidden_size = 128
        pad = 4

        def encoder(x):
            return hk.Sequential([
                hk.Conv1D(hidden_size, kernel_shape=9, padding="VALID"),
                jax.nn.relu,
                hk.Conv1D(hidden_size, kernel_shape=1),
                jax.nn.relu,
                hk.Conv1D(num_hidden, kernel_shape=1),
            ])(x)

        encoder = hk.without_apply_rng(hk.transform(encoder))
        encoder_apply = concat_visible(
            encoder.apply, visible_transform=lambda x: x[:, pad:-pad]
        )

        # Rebuild symbolic model
        n_dims = num_visible + num_hidden
        scale_vec = jnp.concatenate((self.scale[:, 0], jnp.ones(num_hidden)))

        @partial(rescale_z, scale_vec=scale_vec)
        def sym_model(z, t):
            return SymModel(
                1e2 * dt,
                (
                    hk.Linear(n_dims, w_init=jnp.zeros, b_init=jnp.zeros),
                    Quadratic(n_dims, init=jnp.zeros),
                ),
            )(z, t)

        sym_model = hk.without_apply_rng(hk.transform(sym_model))

        symder_apply = get_symder_apply(
            sym_model.apply,
            num_der=num_der,
            transform=lambda z: z[..., :num_visible],
            get_dzdt=False,
        )

        model_apply = get_model_apply(
            encoder_apply,
            symder_apply,
            hidden_transform=lambda z: z[..., -num_hidden:],
            get_dzdt=False,
        )

        # Apply model
        batch = self.scaled_data[None, :, :, 0]  # (1, 9998, 2)
        sym_deriv_x, z_hidden = model_apply(self.best_params, batch)

        # Extract reconstructed state
        self.u_recon = self.scaled_data[pad:-pad, 0, 0] * self.scale[0, 0]
        self.v_recon = self.scaled_data[pad:-pad, 1, 0] * self.scale[1, 0]
        # Use same scale estimation as training (average of observable scales)
        w_scale_estimate = np.mean(self.scale[:, 0])
        self.w_recon = z_hidden[0, :, 0] * w_scale_estimate

        # True state (match length with reconstructed)
        n_recon = len(self.u_recon)
        self.u_true = self.raw_sol[0, pad:pad+n_recon]
        self.v_true = self.raw_sol[1, pad:pad+n_recon]
        self.w_true = self.raw_sol[2, pad:pad+n_recon]

        # Compute errors
        self.error_u = np.abs(self.u_recon - self.u_true)
        self.error_v = np.abs(self.v_recon - self.v_true)
        self.error_w = np.abs(self.w_recon - self.w_true)

        print(f"\nReconstruction errors:")
        print(f"  u: MAE = {np.mean(self.error_u):.4f}, RMSE = {np.sqrt(np.mean(self.error_u**2)):.4f}")
        print(f"  v: MAE = {np.mean(self.error_v):.4f}, RMSE = {np.sqrt(np.mean(self.error_v**2)):.4f}")
        print(f"  w: MAE = {np.mean(self.error_w):.4f}, RMSE = {np.sqrt(np.mean(self.error_w**2)):.4f}")

    def create_3d_visualization(self):
        """Create 3D phase space visualization"""
        print("\n" + "="*60)
        print("CREATING 3D VISUALIZATION")
        print("="*60)

        fig = plt.figure(figsize=(15, 12))

        # Main 3D plot
        ax1 = fig.add_subplot(221, projection='3d')

        # Plot ground truth
        ax1.plot(self.u_true, self.v_true, self.w_true,
                label='Ground Truth', color='blue', alpha=0.6, linewidth=0.8)

        # Plot identified system
        ax1.plot(self.u_recon, self.v_recon, self.w_recon,
                label='Identified System', color='red', alpha=0.6, linewidth=0.8)

        ax1.set_xlabel('u', fontsize=12)
        ax1.set_ylabel('v', fontsize=12)
        ax1.set_zlabel('w', fontsize=12)
        ax1.set_title('3D Phase Space Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # 2D projections
        # u vs v
        ax2 = fig.add_subplot(222)
        ax2.plot(self.u_true, self.v_true, 'b-', label='Ground Truth', alpha=0.6, linewidth=0.8)
        ax2.plot(self.u_recon, self.v_recon, 'r-', label='Identified', alpha=0.6, linewidth=0.8)
        ax2.set_xlabel('u', fontsize=12)
        ax2.set_ylabel('v', fontsize=12)
        ax2.set_title('Projection: u vs v', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # u vs w
        ax3 = fig.add_subplot(223)
        ax3.plot(self.u_true, self.w_true, 'b-', label='Ground Truth', alpha=0.6, linewidth=0.8)
        ax3.plot(self.u_recon, self.w_recon, 'r-', label='Identified', alpha=0.6, linewidth=0.8)
        ax3.set_xlabel('u', fontsize=12)
        ax3.set_ylabel('w', fontsize=12)
        ax3.set_title('Projection: u vs w', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # v vs w
        ax4 = fig.add_subplot(224)
        ax4.plot(self.v_true, self.w_true, 'b-', label='Ground Truth', alpha=0.6, linewidth=0.8)
        ax4.plot(self.v_recon, self.w_recon, 'r-', label='Identified', alpha=0.6, linewidth=0.8)
        ax4.set_xlabel('v', fontsize=12)
        ax4.set_ylabel('w', fontsize=12)
        ax4.set_title('Projection: v vs w', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = os.path.join(self.output_dir, '3_phase_space_comparison.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"\n3D visualization saved to: {output_file}")

        # Create error visualization
        fig2, axes = plt.subplots(3, 1, figsize=(12, 10))

        # Extract gen_kwargs (might be numpy array)
        gen_kwargs = self.gen_kwargs.item() if hasattr(self.gen_kwargs, 'item') else self.gen_kwargs
        time_points = np.arange(len(self.error_u)) * gen_kwargs['dt']

        axes[0].plot(time_points, self.error_u, 'r-', linewidth=0.5)
        axes[0].set_ylabel('|Error in u|', fontsize=11)
        axes[0].set_title('Reconstruction Errors Over Time', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(np.mean(self.error_u), color='k', linestyle='--',
                       label=f'Mean: {np.mean(self.error_u):.4f}')
        axes[0].legend()

        axes[1].plot(time_points, self.error_v, 'g-', linewidth=0.5)
        axes[1].set_ylabel('|Error in v|', fontsize=11)
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(np.mean(self.error_v), color='k', linestyle='--',
                       label=f'Mean: {np.mean(self.error_v):.4f}')
        axes[1].legend()

        axes[2].plot(time_points, self.error_w, 'b-', linewidth=0.5)
        axes[2].set_ylabel('|Error in w|', fontsize=11)
        axes[2].set_xlabel('Time', fontsize=11)
        axes[2].grid(True, alpha=0.3)
        axes[2].axhline(np.mean(self.error_w), color='k', linestyle='--',
                       label=f'Mean: {np.mean(self.error_w):.4f}')
        axes[2].legend()

        plt.tight_layout()

        output_file2 = os.path.join(self.output_dir, '3_reconstruction_errors.png')
        plt.savefig(output_file2, dpi=300, bbox_inches='tight')
        print(f"Error plots saved to: {output_file2}")

    def generate_runtime_statistics(self):
        """Generate runtime and statistics summary"""
        print("\n" + "="*60)
        print("GENERATING RUNTIME STATISTICS")
        print("="*60)

        output_file = os.path.join(self.output_dir, '4_runtime_statistics.txt')

        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("SYMDER LORENZ MODEL - RUNTIME STATISTICS\n")
            f.write("="*70 + "\n\n")

            # System information
            f.write("SYSTEM INFORMATION:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Model Path: {self.model_path}\n")
            f.write(f"Dataset Path: {self.dataset_path}\n")
            f.write(f"Output Directory: {self.output_dir}\n\n")

            # Timing information
            f.write("\nTIMING:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Data/Model Loading Time: {self.load_time:.2f} seconds\n")
            f.write(f"Total Analysis Time: {self.total_time:.2f} seconds\n\n")

            # Dataset statistics
            f.write("\nDATASET STATISTICS:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Time steps: {self.scaled_data.shape[0]}\n")
            f.write(f"Observable variables: {self.scaled_data.shape[1]}\n")
            f.write(f"Derivatives computed: {self.scaled_data.shape[2] - 1}\n")
            # Extract gen_kwargs (might be numpy array)
            gen_kwargs = self.gen_kwargs.item() if hasattr(self.gen_kwargs, 'item') else self.gen_kwargs
            f.write(f"Time step (dt): {gen_kwargs['dt']}\n")
            f.write(f"Total simulation time: {gen_kwargs['tmax']}\n")
            f.write(f"Visible variables: {gen_kwargs.get('visible_vars', [0, 1])}\n\n")

            # Model architecture
            f.write("\nMODEL ARCHITECTURE:\n")
            f.write("-" * 50 + "\n")
            f.write("Encoder: 3-layer CNN\n")
            f.write("  Layer 1: Conv1D(128, kernel=9) + ReLU\n")
            f.write("  Layer 2: Conv1D(128, kernel=1) + ReLU\n")
            f.write("  Layer 3: Conv1D(1, kernel=1)\n")
            f.write("  Output: Reconstructed hidden state w\n\n")
            f.write("Symbolic Model: Linear + Quadratic\n")
            f.write("  Linear terms: 3 variables × 3 equations = 9 parameters\n")
            f.write("  Quadratic terms: 6 unique terms × 3 equations = 18 parameters\n")
            f.write("  Total: 27 symbolic parameters\n\n")

            # Performance metrics
            f.write("\nPERFORMANCE METRICS:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Hidden state (w) reconstruction:\n")
            f.write(f"  MAE:  {np.mean(self.error_w):.6f}\n")
            f.write(f"  RMSE: {np.sqrt(np.mean(self.error_w**2)):.6f}\n")
            f.write(f"  Max Error: {np.max(self.error_w):.6f}\n\n")

            f.write(f"Observable state (u) reconstruction:\n")
            f.write(f"  MAE:  {np.mean(self.error_u):.6f}\n")
            f.write(f"  RMSE: {np.sqrt(np.mean(self.error_u**2)):.6f}\n\n")

            f.write(f"Observable state (v) reconstruction:\n")
            f.write(f"  MAE:  {np.mean(self.error_v):.6f}\n")
            f.write(f"  RMSE: {np.sqrt(np.mean(self.error_v**2)):.6f}\n\n")

            # Equation discovery quality
            f.write("\nEQUATION DISCOVERY QUALITY:\n")
            f.write("-" * 50 + "\n")

            # Check key coefficients
            expected_coefs = [
                ('du/dt: u coeff', self.linear_w[0, 0], -10.0),
                ('du/dt: v coeff', self.linear_w[0, 1], 10.0),
                ('dv/dt: u coeff', self.linear_w[1, 0], 28.0),
                ('dv/dt: v coeff', self.linear_w[1, 1], -1.0),
                ('dv/dt: uw coeff', self.quadratic_w[1, 0, 2], -1.0),
                ('dw/dt: w coeff', self.linear_w[2, 2], -self.beta_true),
                ('dw/dt: uv coeff', self.quadratic_w[2, 0, 1], 1.0),
            ]

            total_rel_error = 0
            for name, discovered, true in expected_coefs:
                rel_error = abs((discovered - true) / true) * 100
                total_rel_error += rel_error
                f.write(f"{name:20s}: True={true:8.4f}, Discovered={discovered:8.4f}, "
                       f"Error={rel_error:6.2f}%\n")

            avg_rel_error = total_rel_error / len(expected_coefs)
            f.write(f"\nAverage Relative Error: {avg_rel_error:.2f}%\n")

            # Files generated
            f.write("\n\nFILES GENERATED:\n")
            f.write("-" * 50 + "\n")
            f.write("1. 1_model_parameters.txt - Detailed parameter analysis\n")
            f.write("2. 2_symbolic_equations.txt - Discovered vs true equations\n")
            f.write("3. 3_phase_space_comparison.png - 3D trajectory visualization\n")
            f.write("4. 3_reconstruction_errors.png - Error plots over time\n")
            f.write("5. 4_runtime_statistics.txt - This file\n")

        print(f"\nRuntime statistics saved to: {output_file}")

    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("\n" + "="*70)
        print("SYMDER LORENZ MODEL - COMPLETE RESULT ANALYSIS")
        print("="*70)

        start_time = time.time()

        # Step 1: Load data and model
        self.load_data_and_model()

        # Step 2: Analyze parameters
        self.analyze_parameters()

        # Step 3: Generate symbolic equations
        self.generate_symbolic_equations()

        # Step 4: Reconstruct trajectories
        self.reconstruct_trajectories()

        # Step 5: Create visualizations
        self.create_3d_visualization()

        # Step 6: Generate statistics
        self.total_time = time.time() - start_time
        self.generate_runtime_statistics()

        print("\n" + "="*70)
        print("ANALYSIS COMPLETE!")
        print("="*70)
        print(f"\nTotal time: {self.total_time:.2f} seconds")
        print(f"All results saved to: {self.output_dir}/")
        print("\nGenerated files:")
        print("  1. 1_model_parameters.txt")
        print("  2. 2_symbolic_equations.txt")
        print("  3. 3_phase_space_comparison.png")
        print("  4. 3_reconstruction_errors.png")
        print("  5. 4_runtime_statistics.txt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Analyze SymDer Lorenz model results')
    parser.add_argument('--model', type=str, default='./lorenz_run0/best.pt',
                       help='Path to trained model (default: ./lorenz_run0/best.pt)')
    parser.add_argument('--dataset', type=str, default='./data/lorenz.npz',
                       help='Path to dataset (default: ./data/lorenz.npz)')
    parser.add_argument('--output', type=str, default='./result',
                       help='Output directory (default: ./result)')

    args = parser.parse_args()

    # Create analyzer and run
    analyzer = LorenzResultAnalyzer(
        model_path=args.model,
        dataset_path=args.dataset,
        output_dir=args.output
    )

    analyzer.run_complete_analysis()
