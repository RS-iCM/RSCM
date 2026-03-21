# Binder Setup Instructions for RSCM

## What is Binder?

**Binder** (mybinder.org) is a free service that creates executable environments from Git repositories. Users can launch your repository as an interactive Jupyter environment with a single click—no installation required.

---

## Files to Add to Your GitHub Repository

Add these files to a `binder/` folder in your repository root:

```
RSCM/
├── binder/
│   ├── environment.yml    # Conda environment specification
│   ├── apt.txt            # System packages (gcc)
│   └── postBuild          # Script to compile C code
├── CodeC/
│   ├── RSCM_v1.c          # Main simulation code
│   └── powell_min.c       # Powell optimization (included by RSCM_v1.c)
├── Data/
├── Output/
├── RSCM_v1.py
├── RUN_Python_Rice_v1.ipynb
├── RUN_Python_Wheat_v1.ipynb
├── RUN_Python_Maize_v1.ipynb
└── README.md
```

---

## Step-by-Step Setup

### Step 1: Create the `binder/` Folder

In your GitHub repository, create a new folder called `binder/`.

### Step 2: Add Configuration Files

Upload the following files to the `binder/` folder:

#### File 1: `binder/environment.yml`

```yaml
name: rscm
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.9
  - numpy>=1.22
  - pandas>=1.5
  - matplotlib>=3.5
  - scikit-learn>=1.1
  - scipy>=1.8
  - jupyter>=1.0
  - jupyterlab>=3.0
  - gcc_linux-64
  - gxx_linux-64
  - make
  - pip
  - pip:
    - nbconvert>=6.0
```

#### File 2: `binder/apt.txt`

```
gcc
build-essential
libc-dev
```

#### File 3: `binder/postBuild`

```bash
#!/bin/bash
# ==============================================================================
# RSCM: Remote Sensing-integrated Crop Model
# Binder postBuild Script
# ==============================================================================
# IMPORTANT: Compile ONLY RSCM_v1.c (not both files!)
# RSCM_v1.c already #includes powell_min.c internally.
# Compiling both causes "multiple definition" linker errors.
# ==============================================================================

set -e

echo "=============================================="
echo "RSCM Binder Setup"
echo "=============================================="

cd CodeC

echo "Compiling RSCM C simulation engine..."

# CORRECT: Compile only RSCM_v1.c (it #includes powell_min.c)
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2

if [ -f "RSCM_lib.so" ]; then
    echo "✓ C library compiled successfully: RSCM_lib.so"
    ls -la RSCM_lib.so
else
    echo "✗ Compilation failed"
    exit 1
fi

cd ..

echo ""
echo "=============================================="
echo "Setup complete! You can now run the notebooks:"
echo "  - RUN_Python_Rice_v1.ipynb"
echo "  - RUN_Python_Wheat_v1.ipynb"
echo "  - RUN_Python_Maize_v1.ipynb"
echo "=============================================="
```

> **⚠️ CRITICAL:** The `postBuild` script must compile **only `RSCM_v1.c`**, not both C files. The file `RSCM_v1.c` already contains `#include "powell_min.c"`, so compiling both files causes "multiple definition" linker errors.

**Important:** Make sure `postBuild` is executable. Run locally:
```bash
git update-index --chmod=+x binder/postBuild
git commit -m "Make postBuild executable"
git push
```

### Step 3: Update Your README with Binder Badge

Add this badge to your `README.md`:

```markdown
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RS-iCM/RSCM/main)
```

This creates a clickable button:

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RS-iCM/RSCM/main)

---

## Step 4: Generate Your Binder Link

### Option A: Use mybinder.org Web Interface

1. Go to **https://mybinder.org**
2. Enter your repository information:
   - **GitHub repository URL**: `https://github.com/RS-iCM/RSCM`
   - **Branch**: `main`
   - **Path to notebook** (optional): `RUN_Python_Rice_v1.ipynb`
3. Click **"launch"**
4. Copy the generated URL and badge

### Option B: Construct the URL Directly

Your Binder URL will be:
```
https://mybinder.org/v2/gh/RS-iCM/RSCM/main
```

To open a specific notebook automatically:
```
https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Rice_v1.ipynb
```

---

## Step 5: Test Your Binder

1. Click your Binder link
2. Wait for the environment to build (first time takes 5-10 minutes)
3. Once JupyterLab opens, run one of the notebooks
4. Verify the simulation executes correctly

---

## Binder Links for Your Manuscript

### Main Link (Opens JupyterLab):
```
https://mybinder.org/v2/gh/RS-iCM/RSCM/main
```

### Direct to Rice Notebook:
```
https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Rice_v1.ipynb
```

### Direct to Wheat Notebook:
```
https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Wheat_v1.ipynb
```

### Direct to Maize Notebook:
```
https://mybinder.org/v2/gh/RS-iCM/RSCM/main?labpath=RUN_Python_Maize_v1.ipynb
```

---

## Update Your SoftwareX Manuscript Metadata

For the C3 field, you can use the Binder link:

```
Nr | Code metadata description           | Metadata
---|-------------------------------------|------------------------------------------
C3 | Permanent link to reproducible      | https://mybinder.org/v2/gh/RS-iCM/RSCM/main
   | capsule                             |
```

**Note:** While Binder links work well, they are not as permanent as DOIs. For maximum permanence, consider also archiving on Zenodo (see ZENODO_SETUP_INSTRUCTIONS.md).

---

## Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| `multiple definition of` errors | Compiling both C files | Compile ONLY `RSCM_v1.c` (see postBuild above) |
| `Powell_min.c: No such file or directory` | Case sensitivity | Ensure filename matches exactly (`powell_min.c` not `Powell_min.c`) |
| Build fails | `postBuild` not executable | Run `git update-index --chmod=+x binder/postBuild` |
| C compilation error | Missing gcc | Verify `apt.txt` includes `gcc` and `build-essential` |
| Missing packages | Syntax error in yml | Check `environment.yml` YAML syntax |
| Build takes forever | First build | First build is slow; subsequent launches use cached image |
| Notebook doesn't run | Absolute paths | Ensure paths in notebook are relative, not absolute |

### Common Build Error: Multiple Definition

If you see errors like:
```
multiple definition of `fitness_direction'
multiple definition of `bracket'
multiple definition of `golden_section_search'
```

This means the `postBuild` script is compiling both `RSCM_v1.c` AND `powell_min.c`. 

**Fix:** Change the gcc command to compile ONLY `RSCM_v1.c`:
```bash
# WRONG (causes multiple definition errors):
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c powell_min.c -lm -O2

# CORRECT:
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
```

---

## Comparison: Binder vs Code Ocean vs Zenodo

| Feature | Binder | Code Ocean | Zenodo |
|---------|--------|------------|--------|
| Cost | Free | Free for academics | Free |
| DOI | No | Yes | Yes |
| Interactive execution | Yes | Yes | No |
| Permanence | Depends on GitHub | Archived | CERN guarantee |
| Setup complexity | Low | Medium | Low |
| Account required | No | Yes | Yes (GitHub) |

### Recommended Combination:

For SoftwareX submission, use **both**:
1. **Zenodo** for permanent DOI (C3 metadata)
2. **Binder** for interactive demonstration (mention in README)

---

## Complete File Checklist

Before testing Binder, ensure your repository has:

- [ ] `binder/environment.yml` - Conda environment
- [ ] `binder/apt.txt` - System packages
- [ ] `binder/postBuild` - C compilation script (must be executable)
- [ ] `postBuild` compiles ONLY `RSCM_v1.c` (not both C files!)
- [ ] All notebook files at repository root
- [ ] `CodeC/` folder with C source files
- [ ] `Data/` folder with example data
- [ ] README.md with Binder badge

---

## Quick Commands to Set Up

```bash
# Clone your repository
git clone https://github.com/RS-iCM/RSCM.git
cd RSCM

# Create binder folder
mkdir -p binder

# Create environment.yml
cat > binder/environment.yml << 'EOF'
name: rscm
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.9
  - numpy>=1.22
  - pandas>=1.5
  - matplotlib>=3.5
  - scikit-learn>=1.1
  - scipy>=1.8
  - jupyter>=1.0
  - jupyterlab>=3.0
  - gcc_linux-64
  - make
EOF

# Create apt.txt
cat > binder/apt.txt << 'EOF'
gcc
build-essential
EOF

# Create postBuild (CORRECT version - compile only RSCM_v1.c)
cat > binder/postBuild << 'EOF'
#!/bin/bash
set -e
echo "Compiling RSCM..."
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2
echo "Done!"
EOF

# Make postBuild executable
chmod +x binder/postBuild
git add binder/
git commit -m "Add Binder configuration files"
git push origin main
```

---

## Support

- **Binder Documentation**: https://mybinder.readthedocs.io
- **Binder Examples**: https://github.com/binder-examples
- **RSCM Issues**: https://github.com/RS-iCM/RSCM/issues

---

*Last updated: March 2026*
