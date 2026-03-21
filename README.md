# RSCM: Remote Sensing-integrated Crop Model

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RS-iCM/RSCM/main)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**Authors**: Chi Tim Ng¹, Jonghan Ko²*, Seungtaek Jeong², Jong-oh Ban³

¹ Hang Seng University of Hong Kong  
² Chonnam National University (*Corresponding author: jonghan.ko@jnu.ac.kr)  
³ Hallym Polytechnic University

**Repository**: https://github.com/RS-iCM/RSCM  
**Spatial Extension**: https://github.com/RS-iCM/RSCM_Spatial  
**Dataset**: https://huggingface.co/datasets/jonghanko/RSCM_Spatial

---

## Overview

RSCM is an open-source, process-based crop simulation framework that integrates satellite-derived vegetation indices directly into parameter estimation via Bayesian optimization. Designed for agricultural monitoring and yield estimation, RSCM enables dynamic simulation of crop growth, biophysical parameters (e.g., LAI, AGDM), and yield prediction under diverse environmental and management conditions.

### Key Innovations

- **Bayesian Log-Log Assimilation**: Novel statistical framework for integrating remote sensing observations with crop model simulations
- **Lightweight Design**: Minimal input requirements compared to complex process-based models (DSSAT, APSIM, AquaCrop)
- **Multi-Crop Support**: Validated for rice, wheat, and maize across multiple growing seasons
- **Reproducible Science**: Full computational reproducibility via Binder

---

## Features

- Integration of remote sensing-derived vegetation indices (LAI, NDVI, EVI) with crop growth simulations
- GDD-based phenological development tracking
- Yield estimation via biomass partitioning functions
- Parameter optimization using Powell's conjugate direction method
- Bayesian framework with regularization capabilities for improved generalizability
- Modular design for adaptation to various crops and regions

---

## Quick Start

### Option 1: Run in Browser (No Installation)

Click the Binder badge above or use these direct links:

- [Rice Simulation](https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Rice_v1.ipynb)
- [Wheat Simulation](https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Wheat_v1.ipynb)
- [Maize Simulation](https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Maize_v1.ipynb)

### Option 2: Local Installation

```bash
# Clone the repository
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM

# Install Python dependencies
pip install -r requirements.txt

# Compile the C simulation engine
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
cd ..

# Run a notebook
jupyter notebook RUN_Python_Rice_v1.ipynb
```

For detailed installation instructions, see [INSTALLATION.md](INSTALLATION.md).

---

## Requirements

### System Requirements

| Component | Requirement |
|-----------|-------------|
| Python | ≥ 3.8 |
| C Compiler | GCC ≥ 7.5 |
| OS | Linux, macOS, Windows |

### Python Dependencies

- numpy
- pandas
- matplotlib
- scikit-learn
- scipy

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Repository Structure

```
RSCM/
├── CodeC/                      # C simulation engine
│   ├── RSCM_v1.c              # Main simulation code
│   └── powell_min.c           # Powell optimization algorithm
├── Data/                       # Input data files
│   ├── *.OBS                  # Observed LAI data
│   └── *.wxd                  # Weather data
├── Output/                     # Simulation outputs
├── binder/                     # Binder configuration
│   ├── environment.yml
│   ├── apt.txt
│   └── postBuild
├── RSCM_v1.py                 # Python interface
├── RUN_Python_Rice_v1.ipynb   # Rice simulation notebook
├── RUN_Python_Wheat_v1.ipynb  # Wheat simulation notebook
├── RUN_Python_Maize_v1.ipynb  # Maize simulation notebook
├── requirements.txt
├── INSTALLATION.md
├── REPRODUCE_RESULTS.md
└── README.md
```

---

## Usage Example

```python
import ctypes
import numpy as np

# Load the compiled C library
lib = ctypes.CDLL('./CodeC/RSCM_lib.so')

# Define input parameters
weather_file = "Data/Gwangju_2021.wxd"
lai_obs_file = "Data/LAI_Rice_2021.OBS"

# Run simulation (see notebooks for complete examples)
# ...
```

For complete usage examples, see the Jupyter notebooks.

---

## Reproducing Results

To reproduce the results from the manuscript:

```bash
# Verify installation
python scripts/verify_installation.py

# Run simulations and compare with expected values
python scripts/verify_results.py
```

See [REPRODUCE_RESULTS.md](REPRODUCE_RESULTS.md) for detailed instructions.

---

## Validation

RSCM has been validated against field measurements for:

| Crop | Location | Years | Performance |
|------|----------|-------|-------------|
| Rice | Gwangju, South Korea | 2021-2022 | ME: 0.86-0.98 |
| Wheat | Iksan, South Korea | 2020-2021 | ME: 0.67-0.97 |
| Maize | Suwon, South Korea | 2018-2021 | ME: 0.88-0.99 |

---

## Citation

If you use RSCM in your research, please cite:

```bibtex
@article{ng2026rscm,
  title={RSCM: A Bayesian Remote Sensing-integrated Crop Model Software Framework for Yield Estimation},
  author={Ng, Chi Tim and Ko, Jonghan and Jeong, Seungtaek and Ban, Jong-oh},
  journal={SoftwareX},
  year={2026},
  publisher={Elsevier}
}
```

---

## Related Projects

- **RSCM_Spatial**: Regional-scale application of RSCM for spatial yield mapping  
  Repository: https://github.com/RS-iCM/RSCM_Spatial  
  Dataset: https://huggingface.co/datasets/jonghanko/RSCM_Spatial

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an Issue.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## Support

- **Issues**: https://github.com/RS-iCM/RSCM/issues
- **Email**: jonghan.ko@jnu.ac.kr

---

## Acknowledgments

This work was supported by [funding information if applicable].

---

*Last updated: March 2026*
