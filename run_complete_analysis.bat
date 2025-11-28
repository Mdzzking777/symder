@echo off
echo ========================================
echo SymDer Lorenz Complete Analysis
echo ========================================
echo.

cd /d "%~dp0"

echo Step 1: Installing dependencies...
echo ----------------------------------------
pip install jax jaxlib dm-haiku optax numpy scipy scikit-learn matplotlib
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo Step 2: Training Lorenz model...
echo ----------------------------------------
echo This will take several minutes (50,000 training steps)...
python lorenz_model.py --output ./lorenz_run0/ --visible 0 1
if errorlevel 1 (
    echo ERROR: Training failed
    pause
    exit /b 1
)

echo.
echo Step 3: Running complete analysis...
echo ----------------------------------------
python analyze_lorenz_results.py
if errorlevel 1 (
    echo ERROR: Analysis failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo COMPLETE! Results saved in ./result/
echo ========================================
echo.
echo Generated files:
echo   1. result/1_model_parameters.txt
echo   2. result/2_symbolic_equations.txt
echo   3. result/3_phase_space_comparison.png
echo   4. result/3_reconstruction_errors.png
echo   5. result/4_runtime_statistics.txt
echo.
echo Opening result folder...
explorer result
pause
