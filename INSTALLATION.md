# RSCM Installation Guide

Complete installation instructions for the Remote Sensing-integrated Crop Model (RSCM) framework.

---

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Quick Installation](#quick-installation)
3. [Detailed Installation by Platform](#detailed-installation-by-platform)
   - [Linux (Ubuntu/Debian)](#linux-ubuntudebian)
   - [Linux (CentOS/RHEL/Fedora)](#linux-centosrhelfedora)
   - [macOS](#macos)
   - [Windows](#windows)
4. [Verifying Installation](#verifying-installation)
5. [Optional: Binder (No Installation)](#optional-binder-no-installation)
6. [Troubleshooting](#troubleshooting)
7. [Uninstallation](#uninstallation)

---

## System Requirements

### Minimum Requirements

| Component | Requirement |
|-----------|-------------|
| Operating System | Linux (Ubuntu 18.04+), macOS (10.15+), Windows 10/11 |
| Python | 3.8 or higher |
| C Compiler | GCC 7.5+ (Linux/macOS) or MinGW-w64 (Windows) |
| RAM | 4 GB |
| Disk Space | 500 MB |

### Python Dependencies

| Package | Minimum Version | Purpose |
|---------|-----------------|---------|
| numpy | 1.21+ | Numerical operations |
| pandas | 1.3+ | Data handling |
| matplotlib | 3.4+ | Visualization |
| jupyter | 1.0+ | Interactive notebooks (optional) |

---

## Quick Installation

For experienced users, here's the condensed installation:

```bash
# Clone and enter directory
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM

# Install Python dependencies
pip install numpy pandas matplotlib jupyter

# Compile C library
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
cd ..

# Test installation
python -c "import ctypes; lib=ctypes.CDLL('./CodeC/RSCM_lib.so'); print('✓ Installation successful!')"
```

---

## Detailed Installation by Platform

### Linux (Ubuntu/Debian)

#### Step 1: Install system dependencies

```bash
# Update package list
sudo apt update

# Install Python 3 and pip
sudo apt install -y python3 python3-pip python3-venv

# Install GCC compiler
sudo apt install -y build-essential

# Verify installations
python3 --version   # Should show 3.8+
gcc --version       # Should show 7.5+
```

#### Step 2: Clone the repository

```bash
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM
```

#### Step 3: Create virtual environment (recommended)

```bash
python3 -m venv rscm_env
source rscm_env/bin/activate

# Your prompt should now show (rscm_env)
```

#### Step 4: Install Python dependencies

```bash
pip install --upgrade pip
pip install numpy pandas matplotlib jupyter
```

#### Step 5: Compile the C simulation engine

```bash
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
cd ..
```

#### Step 6: Verify installation

```bash
python -c "import ctypes; lib=ctypes.CDLL('./CodeC/RSCM_lib.so'); print('✓ C library loaded successfully!')"
python -c "import numpy, pandas, matplotlib; print('✓ Python packages installed successfully!')"
```

---

### Linux (CentOS/RHEL/Fedora)

#### Step 1: Install system dependencies

```bash
# For CentOS/RHEL 8+
sudo dnf install -y python3 python3-pip gcc make

# For older CentOS/RHEL 7
sudo yum install -y python3 python3-pip gcc make

# For Fedora
sudo dnf install -y python3 python3-pip gcc make
```

#### Steps 2-6: Same as Ubuntu

Follow Steps 2-6 from the Ubuntu instructions above.

---

### macOS

#### Step 1: Install Xcode Command Line Tools

```bash
xcode-select --install
```

Click "Install" in the dialog that appears.

#### Step 2: Install Python (if needed)

macOS comes with Python, but we recommend using Homebrew for a newer version:

```bash
# Install Homebrew (if not already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python
brew install python

# Verify
python3 --version
```

#### Step 3: Clone the repository

```bash
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM
```

#### Step 4: Create virtual environment

```bash
python3 -m venv rscm_env
source rscm_env/bin/activate
```

#### Step 5: Install Python dependencies

```bash
pip install --upgrade pip
pip install numpy pandas matplotlib jupyter
```

#### Step 6: Compile the C simulation engine

```bash
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
cd ..
```

**Note for Apple Silicon (M1/M2/M3):** The above command should work. If you encounter issues, try:

```bash
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2 -arch arm64
```

#### Step 7: Verify installation

```bash
python -c "import ctypes; lib=ctypes.CDLL('./CodeC/RSCM_lib.so'); print('✓ Installation successful!')"
```

---

### Windows

#### Step 1: Install Python

1. Download Python from [python.org](https://www.python.org/downloads/)
2. Run the installer
3. **Important:** Check "Add Python to PATH" during installation
4. Click "Install Now"

Verify in Command Prompt:
```cmd
python --version
```

#### Step 2: Install MinGW-w64 (GCC for Windows)

**Option A: Using MSYS2 (Recommended)**

1. Download MSYS2 from [msys2.org](https://www.msys2.org/)
2. Run the installer
3. Open "MSYS2 MINGW64" from Start Menu
4. Install GCC:
   ```bash
   pacman -S mingw-w64-x86_64-gcc
   ```
5. Add to PATH: `C:\msys64\mingw64\bin`

**Option B: Standalone MinGW-w64**

1. Download from [winlibs.com](https://winlibs.com/) or [sourceforge](https://sourceforge.net/projects/mingw-w64/)
2. Extract to `C:\mingw64`
3. Add `C:\mingw64\bin` to your system PATH

Verify in Command Prompt:
```cmd
gcc --version
```

#### Step 3: Clone the repository

```cmd
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM
```

Or download and extract the ZIP file from GitHub.

#### Step 4: Create virtual environment

```cmd
python -m venv rscm_env
rscm_env\Scripts\activate
```

#### Step 5: Install Python dependencies

```cmd
pip install --upgrade pip
pip install numpy pandas matplotlib jupyter
```

#### Step 6: Compile the C simulation engine

```cmd
cd CodeC
gcc -shared -o RSCM_lib.dll -fPIC RSCM_v1.c -lm -O2
cd ..
```

**Note:** On Windows, the library is `RSCM_lib.dll` (not `.so`).

#### Step 7: Update Python code for Windows

Edit `RSCM_v1.py` to load the correct library:

```python
import platform

if platform.system() == 'Windows':
    lib = ctypes.CDLL('./CodeC/RSCM_lib.dll')
else:
    lib = ctypes.CDLL('./CodeC/RSCM_lib.so')
```

#### Step 8: Verify installation

```cmd
python -c "import ctypes; lib=ctypes.CDLL('./CodeC/RSCM_lib.dll'); print('Installation successful!')"
```

---

## Verifying Installation

Run the complete verification script:

```bash
python scripts/verify_installation.py
```

Expected output:

```
RSCM Installation Verification
==============================
[✓] Python version: 3.10.12
[✓] numpy version: 1.24.3
[✓] pandas version: 2.0.2
[✓] matplotlib version: 3.7.1
[✓] C library loaded successfully
[✓] Test simulation completed

All checks passed! RSCM is ready to use.
```

### Manual Verification

You can also verify by running a quick example:

```bash
# Start Jupyter
jupyter notebook

# Open RUN_Python_Rice_v1.ipynb
# Run all cells
# You should see LAI and AGDM plots generated
```

---

## Optional: Binder (No Installation)

If you don't want to install anything locally, use Binder:

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RS-iCM/RSCM/main)

**Pros:**
- No installation required
- Works in any web browser
- Pre-configured environment

**Cons:**
- Requires internet connection
- Session expires after inactivity
- May take 2-5 minutes to start

---

## Troubleshooting

### Issue 1: "gcc: command not found"

**Linux:**
```bash
sudo apt install build-essential    # Ubuntu/Debian
sudo dnf install gcc                # Fedora/CentOS
```

**macOS:**
```bash
xcode-select --install
```

**Windows:**
Ensure MinGW-w64 bin directory is in your PATH.

---

### Issue 2: "Python not found" or wrong version

**Check your Python version:**
```bash
python --version
python3 --version
```

Use `python3` instead of `python` if needed, or create an alias:
```bash
alias python=python3
```

---

### Issue 3: "No module named numpy/pandas/matplotlib"

```bash
# Ensure you're in the virtual environment
source rscm_env/bin/activate    # Linux/macOS
rscm_env\Scripts\activate       # Windows

# Reinstall packages
pip install numpy pandas matplotlib
```

---

### Issue 4: "cannot open shared object file" or "DLL not found"

The C library wasn't compiled or is in the wrong location.

```bash
# Check if file exists
ls -la CodeC/RSCM_lib.so     # Linux/macOS
dir CodeC\RSCM_lib.dll       # Windows

# Recompile if missing
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
```

---

### Issue 5: "undefined symbol" or linking errors

This usually means the C code didn't compile correctly.

```bash
# Clean and recompile
cd CodeC
rm -f *.so *.dll *.o
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2 -Wall
```

If you see warnings, they may indicate issues in the source code.

---

### Issue 6: Permission denied

```bash
# Make sure you have write permissions
chmod +x CodeC/RSCM_lib.so

# Or run with appropriate permissions
sudo chown -R $USER:$USER RSCM/
```

---

### Issue 7: Apple Silicon (M1/M2/M3) compatibility

If you encounter architecture issues:

```bash
# Check your architecture
uname -m    # Should show arm64

# Compile for ARM
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2 -arch arm64
```

---

### Issue 8: Jupyter notebook kernel issues

```bash
# Install ipykernel in your virtual environment
pip install ipykernel

# Register the kernel
python -m ipykernel install --user --name=rscm_env --display-name="RSCM Environment"

# Restart Jupyter and select "RSCM Environment" kernel
```

---

## Uninstallation

### Remove RSCM

```bash
# Deactivate virtual environment
deactivate

# Remove the directory
rm -rf RSCM
rm -rf rscm_env
```

### Remove Python packages (if installed globally)

```bash
pip uninstall numpy pandas matplotlib jupyter
```

---

## Getting Help

If you encounter issues not covered here:

1. **Search existing issues:** [GitHub Issues](https://github.com/RS-iCM/RSCM/issues)

2. **Open a new issue** with:
   - Operating system and version
   - Python version (`python --version`)
   - GCC version (`gcc --version`)
   - Complete error message
   - Steps to reproduce

3. **Contact:** jonghan.ko@jnu.ac.kr

---

*Last updated: March 2026*
