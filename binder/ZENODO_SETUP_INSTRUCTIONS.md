# Zenodo Setup Instructions for RSCM

## What is Zenodo?

**Zenodo** is a general-purpose open-access repository developed by CERN. It provides:
- **Permanent DOIs** for your software
- **Long-term archiving** (guaranteed for the lifetime of CERN)
- **Integration with GitHub** for automatic archiving of releases
- **Free** for all researchers

This is the **recommended option** for SoftwareX as it provides a permanent, citable DOI.

---

## Step-by-Step Setup

### Step 1: Create a Zenodo Account

1. Go to **https://zenodo.org**
2. Click **"Sign Up"**
3. Choose **"Sign up with GitHub"** (recommended for automatic integration)
4. Authorize Zenodo to access your GitHub account

---

### Step 2: Enable GitHub Integration

1. In Zenodo, click your username (top right) → **"GitHub"**
2. You'll see a list of your repositories
3. Find **"RS-iCM/RSCM"** and toggle the switch to **ON**
4. This enables automatic archiving when you create releases

---

### Step 3: Create a GitHub Release

Go to your GitHub repository and create a release:

1. Go to **https://github.com/RS-iCM/RSCM**
2. Click **"Releases"** (right sidebar)
3. Click **"Create a new release"**
4. Fill in the details:
   - **Tag version**: `v1.0.0`
   - **Release title**: `RSCM v1.0.0 - Initial Release`
   - **Description**:
   
```markdown
## RSCM v1.0.0 - Remote Sensing-integrated Crop Model

### Description
RSCM is an open-source, process-based crop simulation framework that integrates 
satellite-derived vegetation indices directly into parameter estimation via 
Bayesian Log-Log assimilation.

### Features
- Integration of remote sensing-derived vegetation indices with crop growth simulations
- Support for GDD-based phenological development tracking
- Yield estimation via partitioning functions
- Parameter optimization with the Powell method
- Validated for rice, wheat, and maize

### Requirements
- Python ≥ 3.8
- GCC ≥ 7.5
- NumPy, Pandas, Matplotlib, SciPy, scikit-learn

### Citation
Ng, C.T., Ko, J., Jeong, S., Ban, J. (2026). RSCM: A Bayesian Remote Sensing-integrated 
Crop Model Software Framework for Yield Estimation. SoftwareX.
```

5. Click **"Publish release"**

---

### Step 4: Zenodo Automatically Archives

After you publish the release:

1. Zenodo automatically detects the new release
2. It creates an archived copy of your repository
3. A **DOI is assigned** (usually within minutes)

---

### Step 5: Get Your DOI

1. Go to **https://zenodo.org**
2. Click your username → **"My uploads"** or **"GitHub"**
3. Find your RSCM release
4. Copy the DOI (format: `10.5281/zenodo.XXXXXXX`)

Your DOI link will be:
```
https://doi.org/10.5281/zenodo.XXXXXXX
```

---

### Step 6: Add Zenodo Badge to README

Add this badge to your repository's README.md:

```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
```

Replace `XXXXXXX` with your actual Zenodo record number.

---

## Update Your SoftwareX Manuscript

### Metadata Table (C3):

```
Nr | Code metadata description           | Metadata
---|-------------------------------------|------------------------------------------
C3 | Permanent link to reproducible      | https://doi.org/10.5281/zenodo.XXXXXXX
   | capsule                             |
```

### Add to References:

Add a reference for your archived software:

```
[XX] C.T. Ng, J. Ko, S. Jeong, J. Ban, RSCM: Remote Sensing-integrated Crop Model 
     (Version 1.0.0), Zenodo (2026), https://doi.org/10.5281/zenodo.XXXXXXX.
```

---

## Creating a .zenodo.json Metadata File (Recommended)

Add this file to your repository root to control how Zenodo displays your software:

### File: `.zenodo.json`

```json
{
    "title": "RSCM: Remote Sensing-integrated Crop Model",
    "description": "An open-source, process-based crop simulation framework that integrates satellite-derived vegetation indices directly into parameter estimation via Bayesian Log-Log assimilation for yield estimation.",
    "creators": [
        {
            "name": "Ng, Chi Tim",
            "affiliation": "Hang Seng University of Hong Kong",
            "orcid": "0000-0000-0000-0000"
        },
        {
            "name": "Ko, Jonghan",
            "affiliation": "Chonnam National University",
            "orcid": "0000-0000-0000-0000"
        },
        {
            "name": "Jeong, Seungtaek",
            "affiliation": "Chonnam National University"
        },
        {
            "name": "Ban, Jong-oh",
            "affiliation": "Hallym Polytechnic University"
        }
    ],
    "keywords": [
        "crop modeling",
        "remote sensing",
        "Bayesian optimization",
        "vegetation indices",
        "yield estimation",
        "LAI estimation",
        "precision agriculture"
    ],
    "license": "MIT",
    "upload_type": "software",
    "access_right": "open",
    "related_identifiers": [
        {
            "identifier": "https://github.com/RS-iCM/RSCM",
            "relation": "isSupplementTo",
            "scheme": "url"
        },
        {
            "identifier": "https://github.com/RS-iCM/RSCM_Spatial",
            "relation": "isSupplementTo",
            "scheme": "url"
        }
    ]
}
```

**Note:** Replace the ORCID placeholders with actual ORCID IDs if available.

---

## Creating a CITATION.cff File (Recommended)

GitHub now supports `CITATION.cff` files for citation information:

### File: `CITATION.cff`

```yaml
cff-version: 1.2.0
message: "If you use this software, please cite it as below."
title: "RSCM: Remote Sensing-integrated Crop Model"
version: 1.0.0
date-released: 2026-03-01
url: "https://github.com/RS-iCM/RSCM"
repository-code: "https://github.com/RS-iCM/RSCM"
license: MIT
type: software
authors:
  - family-names: "Ng"
    given-names: "Chi Tim"
    affiliation: "Hang Seng University of Hong Kong"
  - family-names: "Ko"
    given-names: "Jonghan"
    affiliation: "Chonnam National University"
    email: "jonghan.ko@jnu.ac.kr"
  - family-names: "Jeong"
    given-names: "Seungtaek"
    affiliation: "Chonnam National University"
  - family-names: "Ban"
    given-names: "Jong-oh"
    affiliation: "Hallym Polytechnic University"
keywords:
  - crop modeling
  - remote sensing
  - Bayesian optimization
  - yield estimation
abstract: >-
  RSCM is an open-source, process-based crop simulation framework 
  that integrates satellite-derived vegetation indices directly into 
  parameter estimation via Bayesian Log-Log assimilation for yield estimation.
```

---

## Versioning Your Software

When you make updates to RSCM, create new releases following semantic versioning:

| Version | When to Use |
|---------|-------------|
| v1.0.0 | Initial stable release |
| v1.0.1 | Bug fixes only |
| v1.1.0 | New features, backward compatible |
| v2.0.0 | Breaking changes |

Each new release will automatically get a new DOI from Zenodo. Zenodo also provides a "concept DOI" that always points to the latest version.

---

## Comparison of Archiving Options

| Feature | Zenodo | Binder | Code Ocean |
|---------|--------|--------|------------|
| Permanent DOI | ✅ Yes | ❌ No | ✅ Yes |
| Free | ✅ Yes | ✅ Yes | ✅ (academic) |
| Interactive execution | ❌ No | ✅ Yes | ✅ Yes |
| Long-term preservation | ✅ CERN guarantee | ⚠️ Depends | ✅ Yes |
| Setup complexity | Low | Medium | Medium |
| GitHub integration | ✅ Automatic | ✅ Direct link | ❌ Manual |

### Recommended Combination:

**For SoftwareX submission**, use **both**:
1. **Zenodo** for permanent DOI (C3 metadata)
2. **Binder** for interactive demonstration (mention in README)

Example README badges:
```markdown
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/RS-iCM/RSCM/main)
```

---

## Complete Checklist

- [ ] Zenodo account created (linked to GitHub)
- [ ] Repository enabled in Zenodo GitHub settings
- [ ] `.zenodo.json` added to repository root
- [ ] `CITATION.cff` added to repository root
- [ ] GitHub release created (v1.0.0)
- [ ] DOI received from Zenodo
- [ ] Badge added to README
- [ ] DOI added to manuscript C3 field
- [ ] Software reference added to manuscript references

---

## HuggingFace Dataset (Optional)

For the spatial dataset (RSCM_Spatial), you've already set up a HuggingFace repository:

**URL:** https://huggingface.co/datasets/jonghanko/RSCM_Spatial

You can cite this in your manuscript as an additional data repository.

---

## Support

- **Zenodo Documentation**: https://help.zenodo.org
- **Zenodo FAQ**: https://help.zenodo.org/faq/
- **GitHub-Zenodo Integration Guide**: https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content
- **CITATION.cff Format**: https://citation-file-format.github.io/

---

*Last updated: March 2026*
