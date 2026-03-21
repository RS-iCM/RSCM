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
│   ├── postBuild          # Script to compile C code
│   └── start              # Startup script (optional)
├── CodeC/
├── Data/
├── Output/
├── RSCM_v1.py
├── RUN_Python_Rice_v1.ipynb
├── RUN_Python_Wheat_v1.ipynb
├── RUN_Python_Maize_v1.ipynb
├── requirements.txt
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
set -e

echo "Compiling RSCM C simulation engine..."
cd CodeC
gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c Powell_min.c -lm -O2
echo "✓ Compilation complete"
cd ..
```

**Important:** Make sure `postBuild` is executable. In GitHub, you can set this by running locally:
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

**Note:** While Binder links work well, they are not as permanent as DOIs. For maximum permanence, consider also archiving on Zenodo (see below).

---

## Optional: Archive on Zenodo for a DOI

For a permanent DOI, you can link your GitHub to Zenodo:

1. Go to **https://zenodo.org** and sign in with GitHub
2. Enable Zenodo integration for your RSCM repository
3. Create a GitHub release (e.g., v1.0)
4. Zenodo automatically archives and assigns a DOI

Then your C3 can include both:
```
C3 | Permanent link to reproducible      | Zenodo: https://doi.org/10.5281/zenodo.XXXXXXX
   | capsule                             | Binder: https://mybinder.org/v2/gh/RS-iCM/RSCM/main
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Build fails | Check `postBuild` is executable |
| C compilation error | Verify `apt.txt` includes `gcc` and `build-essential` |
| Missing packages | Check `environment.yml` syntax |
| Build takes forever | First build is slow; subsequent launches use cached image |
| Notebook doesn't run | Ensure paths in notebook are relative, not absolute |

---

## Comparison: Binder vs Code Ocean

| Feature | Binder | Code Ocean |
|---------|--------|------------|
| Cost | Free | Free for academics |
| DOI | No (use Zenodo) | Yes |
| Permanence | Depends on GitHub | Archived |
| Setup | Add files to repo | Web interface |
| Build time | 5-10 min first time | Similar |
| Account required | No | Yes |

---

## Complete File Checklist

Before testing Binder, ensure your repository has:

- [ ] `binder/environment.yml` - Conda environment
- [ ] `binder/apt.txt` - System packages
- [ ] `binder/postBuild` - C compilation script (must be executable)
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

# Copy configuration files (assuming you downloaded them)
cp environment.yml binder/
cp apt.txt binder/
cp postBuild binder/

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

*Last updated: February 2026*
