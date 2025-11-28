"""
One-click script to run complete SymDer Lorenz analysis
"""
import subprocess
import sys
import time
import os

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print('='*60)

    try:
        result = subprocess.run(
            cmd,
            shell=True,
            check=True,
            capture_output=False,
            text=True
        )
        print(f"✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ ERROR: {description} failed!")
        print(f"Error code: {e.returncode}")
        return False

def main():
    print("\n" + "="*70)
    print("SYMDER LORENZ COMPLETE ANALYSIS - ONE-CLICK RUNNER")
    print("="*70)

    start_time = time.time()

    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"\nWorking directory: {script_dir}")

    # Step 1: Check/Install dependencies
    print("\n" + "="*70)
    print("STEP 1: INSTALLING DEPENDENCIES")
    print("="*70)
    print("This may take a few minutes if packages need to be downloaded...")

    if not run_command(
        "pip install jax jaxlib dm-haiku optax numpy scipy scikit-learn matplotlib",
        "Installing Python packages"
    ):
        print("\n✗ Installation failed. Please install manually:")
        print("  pip install jax jaxlib dm-haiku optax numpy scipy scikit-learn matplotlib")
        sys.exit(1)

    # Step 2: Train model
    print("\n" + "="*70)
    print("STEP 2: TRAINING LORENZ MODEL")
    print("="*70)
    print("Training for 50,000 steps... This will take several minutes.")
    print("Progress will be shown every 1000 steps.")

    train_start = time.time()

    if not run_command(
        "python lorenz_model.py --output ./lorenz_run0/ --visible 0 1",
        "Training Lorenz model"
    ):
        print("\n✗ Training failed!")
        sys.exit(1)

    train_time = time.time() - train_start
    print(f"\n✓ Training completed in {train_time/60:.1f} minutes")

    # Step 3: Run analysis
    print("\n" + "="*70)
    print("STEP 3: RUNNING COMPLETE ANALYSIS")
    print("="*70)

    analysis_start = time.time()

    if not run_command(
        "python analyze_lorenz_results.py",
        "Running analysis and generating results"
    ):
        print("\n✗ Analysis failed!")
        sys.exit(1)

    analysis_time = time.time() - analysis_start

    # Summary
    total_time = time.time() - start_time

    print("\n" + "="*70)
    print("✓ ALL STEPS COMPLETED SUCCESSFULLY!")
    print("="*70)

    print(f"\nTiming Summary:")
    print(f"  Training:  {train_time/60:.1f} minutes")
    print(f"  Analysis:  {analysis_time:.1f} seconds")
    print(f"  Total:     {total_time/60:.1f} minutes")

    print(f"\n📁 Results saved in: {os.path.join(script_dir, 'result')}")
    print("\nGenerated files:")
    print("  1. result/1_model_parameters.txt")
    print("  2. result/2_symbolic_equations.txt")
    print("  3. result/3_phase_space_comparison.png")
    print("  4. result/3_reconstruction_errors.png")
    print("  5. result/4_runtime_statistics.txt")

    # Try to open result folder
    result_dir = os.path.join(script_dir, 'result')
    if os.path.exists(result_dir):
        print(f"\n📂 Opening result folder...")
        try:
            if sys.platform == 'win32':
                os.startfile(result_dir)
            elif sys.platform == 'darwin':
                subprocess.run(['open', result_dir])
            else:
                subprocess.run(['xdg-open', result_dir])
        except:
            print(f"   (Please open manually: {result_dir})")

    print("\n" + "="*70)
    print("✓ DONE!")
    print("="*70 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
