# Reproducing Results from the RSCM Manuscript

This document provides step-by-step instructions to reproduce the figures and results presented in:

> **Ko, J., Ng, C.T., Jeong, S., & Ban, J.** (2026). RSCM: A Bayesian Remote Sensing-integrated Crop Model Software Framework for Yield Estimation. *SoftwareX*.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Quick Start (5 minutes)](#quick-start)
3. [Reproducing Main Figures](#reproducing-main-figures)
   - [Figure 2: Rice Growth Simulations](#figure-2-rice-growth-simulations)
   - [Figure 3: Wheat Growth Simulations](#figure-3-wheat-growth-simulations)
   - [Figure 4: Maize Growth Simulations](#figure-4-maize-growth-simulations)
4. [Reproducing Appendix Results](#reproducing-appendix-results)
5. [Expected Outputs](#expected-outputs)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements
- **Operating System:** Linux (Ubuntu 20.04+), macOS (10.15+), or Windows 10/11
- **Python:** 3.8 or higher
- **C Compiler:** GCC ≥7.5 (Linux/macOS) or MinGW-w64 (Windows)
- **RAM:** 4 GB minimum
- **Disk Space:** 500 MB

### Installation

#### Option 1: Local Installation

```bash
# 1. Clone the repository
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM

# 2. Create and activate virtual environment (recommended)
python -m venv rscm_env
source rscm_env/bin/activate  # Linux/macOS
# OR
rscm_env\Scripts\activate     # Windows

# 3. Install Python dependencies
pip install numpy pandas matplotlib jupyter

# 4. Compile the C simulation engine
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2   # Linux/macOS
# OR
gcc -shared -o RSCM_lib.dll -fPIC RSCM_v1.c -lm -O2  # Windows
cd ..

# 5. Verify installation
python -c "import ctypes; ctypes.CDLL('./CodeC/RSCM_lib.so')"
```

#### Option 2: Binder (No Installation Required)

Click the badge to launch a pre-configured environment:

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RS-iCM/RSCM/main)

*Note: Binder may take 2-5 minutes to build the environment on first launch.*

---

## Quick Start

To verify your installation works correctly, reproduce Figure 2a (Rice, No N, 2021):

```bash
cd RSCM
jupyter notebook RUN_Python_Rice_v1.ipynb
```

Run all cells. Expected completion time: **< 5 minutes** on a standard laptop.

**Expected output:**
- Parameter estimates: a=0.098, b=0.00127, c=0.00118, L₀=0.019, rGDD=748
- LAI RMSE: 0.11 m² m⁻²
- Model Efficiency: 0.97
- Simulated yield: 5.58 t ha⁻¹
- Observed yield: 5.90 t ha⁻¹

---

## Reproducing Main Figures

### Figure 2: Rice Growth Simulations

**Location:** `examples/rice/` or root directory

**Notebook:** `RUN_Python_Rice_v1.ipynb`

**Input files required:**
| File | Description | Location |
|------|-------------|----------|
| `LAI_N_basal_rice_2021.OBS` | LAI observations (basal N, 2021) | `Data/` |
| `LAI_N_high_rice_2021.OBS` | LAI observations (high N, 2021) | `Data/` |
| `LAI_N_no_rice_2021.OBS` | LAI observations (no N, 2021) | `Data/` |
| `LAI_N_basal_rice_2022.OBS` | LAI observations (basal N, 2022) | `Data/` |
| `LAI_N_high_rice_2022.OBS` | LAI observations (high N, 2022) | `Data/` |
| `LAI_N_no_rice_2022.OBS` | LAI observations (no N, 2022) | `Data/` |
| `Gwangju_2021.wxd` | Weather data 2021 | `Data/` |
| `Gwangju_2022.wxd` | Weather data 2022 | `Data/` |

**Steps to reproduce all 6 panels (a–f):**

```python
# In Jupyter notebook or Python script:

%run RSCM_v1.py

# Panel (a): No N, 2021
obs_d = np.genfromtxt('Data/LAI_N_no_rice_2021.OBS', dtype='float')
wx_data = np.genfromtxt('Data/Gwangju_2021.wxd', dtype='float')
bayOpt = 1  # Use Bayesian optimization
(paraout, ODOYLAI) = Optim_RSCM_LAI(cpara, fmLAI, start, nrecords, wx_data, 
                                     obs_d, para0, bayOpt, prior_cov, prior_mean_tran)
(cyield, GRAMIProcess) = sim_cG(paraout, ODOYLAI, ET_para, ppara, lpara, cpara, start, wx_data)
plot_cG(GRAMIProcess)

# Repeat for panels (b)-(f) with appropriate input files
```

**Expected outputs for each panel:**

| Panel | Treatment | Year | LAI RMSE | ME | Sim Yield | Obs Yield |
|-------|-----------|------|----------|-----|-----------|-----------|
| (a) | No N | 2021 | 0.11 | 0.97 | 5.58 | 5.90 |
| (b) | Basal N | 2021 | 0.19 | 0.92 | 6.68 | 7.00 |
| (c) | High N | 2021 | 0.11 | 0.98 | 5.80 | 5.90 |
| (d) | No N | 2022 | 0.19 | 0.86 | 4.38 | 4.20 |
| (e) | Basal N | 2022 | 0.11 | 0.97 | 6.15 | 6.60 |
| (f) | High N | 2022 | 0.25 | 0.88 | 6.67 | 7.00 |

---

### Figure 3: Wheat Growth Simulations

**Notebook:** `RUN_Python_Wheat_v1.ipynb`

**Input files required:**
| File | Description |
|------|-------------|
| `LAI_N430_wheat_2020.OBS` | LAI observations (N430, 2020) |
| `LAI_N433_wheat_2020.OBS` | LAI observations (N433, 2020) |
| `LAI_N436_wheat_2020.OBS` | LAI observations (N436, 2020) |
| `LAI_N430_wheat_2021.OBS` | LAI observations (N430, 2021) |
| `LAI_N433_wheat_2021.OBS` | LAI observations (N433, 2021) |
| `LAI_N436_wheat_2021.OBS` | LAI observations (N436, 2021) |
| `Gwangju_2020.wxd` | Weather data 2020 |
| `Gwangju_2021.wxd` | Weather data 2021 |

**Expected outputs:**

| Panel | Treatment | Year | LAI RMSE | ME | Sim Yield | Obs Yield |
|-------|-----------|------|----------|-----|-----------|-----------|
| (a) | N430 | 2020 | 0.28 | 0.67 | 3.68 | 3.69 |
| (b) | N433 | 2020 | 0.17 | 0.83 | 4.13 | 4.11 |
| (c) | N436 | 2020 | 0.12 | 0.97 | 5.16 | 5.17 |
| (d) | N430 | 2021 | 0.41 | 0.91 | 4.43 | 4.42 |
| (e) | N433 | 2021 | 0.47 | 0.90 | 5.87 | 5.92 |
| (f) | N436 | 2021 | 0.46 | 0.93 | 7.61 | 7.63 |

---

### Figure 4: Maize Growth Simulations

**Notebook:** `RUN_Python_Maize_v1.ipynb`

**Input files required:**
| File | Description |
|------|-------------|
| `LAI_Ilmi_maize_2018.OBS` | LAI observations (Ilmi, 2018) |
| `LAI_Kwangpyung_maize_2018.OBS` | LAI observations (Kwangpyung, 2018) |
| `LAI_Kwangpyung_maize_2019.OBS` | LAI observations (Kwangpyung, 2019) |
| `LAI_Daeryuk_maize_2021.OBS` | LAI observations (Daeryuk, 2021) |
| `LAI_Dream_maize_2021.OBS` | LAI observations (Dream, 2021) |
| `LAI_Kangil_maize_2021.OBS` | LAI observations (Kangil, 2021) |
| Weather files for 2018, 2019, 2021 | |

**Expected outputs:**

| Panel | Cultivar | Year | LAI RMSE | ME | Sim Yield | Obs Yield |
|-------|----------|------|----------|-----|-----------|-----------|
| (a) | Ilmi | 2018 | 0.07 | 0.99 | 3.31 | 3.35 |
| (b) | Kwangpyung | 2018 | 0.06 | 0.99 | 3.35 | 3.35 |
| (c) | Kwangpyung | 2019 | 0.21 | 0.88 | 2.85 | 2.90 |
| (d) | Daeryuk | 2021 | 0.17 | 0.89 | 7.84 | 7.83 |
| (e) | Dream | 2021 | 0.08 | 0.98 | 6.65 | 6.64 |
| (f) | Kangil | 2021 | 0.07 | 0.99 | 7.24 | 7.28 |

---

## Reproducing Appendix Results

### Figure C1: Scatter Plots

After running all crop notebooks, the pooled validation data can be visualized:

```python
# Collect all results and create scatter plots
import matplotlib.pyplot as plt

# Load saved results from each crop simulation
# (Results are automatically saved to Output/ directory)

# Create 4-panel scatter plot as shown in Figure C1
# See examples/plot_validation_scatter.py for complete code
```

### Table C1: Performance Summary

The metrics in Table C1 are computed from the validation subset (50% of data not used for calibration):

| Crop | n | Mean Obs (t/ha) | RMSE (t/ha) | Bias (t/ha) | ME | R² |
|------|---|-----------------|-------------|-------------|-----|-----|
| Rice | 6 | 6.18 | 0.16 | −0.03 | 0.91 | 0.93 |
| Wheat | 6 | 5.17 | 0.12 | 0.02 | 0.87 | 0.91 |
| Maize | 6 | 5.76 | 0.12 | 0.08 | 0.97 | 0.98 |
| **Pooled** | **18** | **5.70** | **0.14** | **0.02** | **0.92** | **0.94** |

---

## Expected Outputs

### Output Files Generated

After running the notebooks, the following files are created in `Output/`:

```
Output/
├── sim_cGrowth_Rice_LAI.out      # Rice simulation results
├── sim_cGrowth_Wheat_LAI.out     # Wheat simulation results
├── sim_cGrowth_Maize_LAI.out     # Maize simulation results
├── parameters_rice.csv           # Optimized parameters
├── parameters_wheat.csv
├── parameters_maize.csv
└── figures/
    ├── Fig02_Rice_growth.png
    ├── Fig03_Wheat_growth.png
    ├── Fig04_Maize_growth.png
    └── FigC1_Validation_scatter.png
```

### Verifying Your Results

To check if your results match the manuscript:

```python
# Run verification script
python scripts/verify_results.py

# Expected output:
# ✓ Rice results match (tolerance: 0.01)
# ✓ Wheat results match (tolerance: 0.01)
# ✓ Maize results match (tolerance: 0.01)
# All results verified successfully!
```

---

## Troubleshooting

### Common Issues

**1. "RSCM_lib.so not found" or "cannot load shared library"**
```bash
# Recompile the C library
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
cd ..

# Verify the file exists
ls -la CodeC/RSCM_lib.so
```

**2. "Module not found: numpy/pandas/matplotlib"**
```bash
pip install numpy pandas matplotlib
```

**3. Different results than expected**
- Ensure you're using the correct input files from `Data/`
- Verify `bayOpt = 1` for Bayesian optimization
- Check that crop-specific parameters in `cpara` match Table A1
- Results may differ slightly (±1%) due to floating-point precision across systems

**4. Optimization does not converge**
- Try different initial parameter guesses (`para0`)
- Increase iteration limit in Powell optimization
- Check input data for missing values or outliers

**5. Windows-specific issues**
```bash
# Use .dll instead of .so
gcc -shared -o RSCM_lib.dll -fPIC RSCM_v1.c -lm -O2

# Update Python code to load .dll
# In RSCM_v1.py, change:
# lib = ctypes.CDLL('./CodeC/RSCM_lib.so')
# to:
# lib = ctypes.CDLL('./CodeC/RSCM_lib.dll')
```

### Getting Help

If you encounter issues not covered here:

1. Check [GitHub Issues](https://github.com/RS-iCM/RSCM/issues) for similar problems
2. Open a new issue with:
   - Your operating system and Python version
   - Complete error message
   - Steps to reproduce the problem
3. Contact: jonghan.ko@jnu.ac.kr

---

## Citation

If you use RSCM in your research, please cite:

```bibtex
@article{ko2026rscm,
  title={RSCM: A Bayesian Remote Sensing-integrated Crop Model Software Framework for Yield Estimation},
  author={Ko, Jonghan and Ng, Chi Tim and Jeong, Seungtaek and Ban, Jong-oh},
  journal={SoftwareX},
  year={2026},
  volume={XX},
  pages={XXXXX},
  doi={10.1016/j.softx.2026.XXXXX}
}
```

---

*Last updated: March 2026*
