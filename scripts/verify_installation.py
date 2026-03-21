#!/usr/bin/env python3
"""
RSCM Installation Verification Script
======================================

Quick check to verify that RSCM is installed correctly.

Usage:
    python scripts/verify_installation.py

Author: RSCM Development Team
License: MIT
"""

import sys
import os

def check_python_version():
    """Check Python version."""
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 8:
        print(f"[✓] Python version: {version_str}")
        return True
    else:
        print(f"[✗] Python version: {version_str} (requires 3.8+)")
        return False


def check_package(package_name):
    """Check if a Python package is installed."""
    try:
        module = __import__(package_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"[✓] {package_name} version: {version}")
        return True
    except ImportError:
        print(f"[✗] {package_name}: Not installed")
        print(f"    Fix: pip install {package_name}")
        return False


def check_c_library():
    """Check if the C library is compiled and loadable."""
    import ctypes
    
    # Try different possible locations
    lib_paths = [
        './CodeC/RSCM_lib.so',
        './CodeC/RSCM_lib.dll',
        'CodeC/RSCM_lib.so',
        'CodeC/RSCM_lib.dll',
        '../CodeC/RSCM_lib.so',
        '../CodeC/RSCM_lib.dll',
    ]
    
    for lib_path in lib_paths:
        if os.path.exists(lib_path):
            try:
                lib = ctypes.CDLL(lib_path)
                print(f"[✓] C library loaded: {lib_path}")
                return True
            except OSError as e:
                print(f"[✗] C library found but failed to load: {lib_path}")
                print(f"    Error: {e}")
                return False
    
    print("[✗] C library not found")
    print("    Fix: cd CodeC && gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2")
    return False


def check_data_files():
    """Check if example data files exist."""
    data_dir = 'Data'
    
    if not os.path.exists(data_dir):
        # Try parent directory
        data_dir = '../Data'
    
    if not os.path.exists(data_dir):
        print("[⚠] Data directory not found")
        print("    Example data files may be missing")
        return True  # Non-critical
    
    # Check for at least one data file
    files = os.listdir(data_dir)
    data_files = [f for f in files if f.endswith(('.OBS', '.wxd', '.csv', '.txt'))]
    
    if data_files:
        print(f"[✓] Data files found: {len(data_files)} files in {data_dir}/")
        return True
    else:
        print("[⚠] No data files found in Data/ directory")
        return True  # Non-critical


def run_simple_test():
    """Run a simple test to verify basic functionality."""
    try:
        import numpy as np
        
        # Simple test array operations
        test_array = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mean_val = np.mean(test_array)
        
        if abs(mean_val - 3.0) < 0.001:
            print("[✓] NumPy functionality test passed")
            return True
        else:
            print("[✗] NumPy functionality test failed")
            return False
            
    except Exception as e:
        print(f"[✗] Simple test failed: {e}")
        return False


def main():
    """Main verification routine."""
    print("=" * 50)
    print("RSCM Installation Verification")
    print("=" * 50)
    print()
    
    # Change to repository root if needed
    if os.path.basename(os.getcwd()) == 'scripts':
        os.chdir('..')
    
    all_passed = True
    
    # Check Python version
    if not check_python_version():
        all_passed = False
    
    # Check required packages
    required_packages = ['numpy', 'pandas', 'matplotlib']
    for pkg in required_packages:
        if not check_package(pkg):
            all_passed = False
    
    # Check optional packages
    print()
    print("Optional packages:")
    check_package('jupyter')
    
    print()
    
    # Check C library
    if not check_c_library():
        all_passed = False
    
    # Check data files
    check_data_files()
    
    # Run simple test
    print()
    if not run_simple_test():
        all_passed = False
    
    # Summary
    print()
    print("=" * 50)
    
    if all_passed:
        print("All checks passed! RSCM is ready to use.")
        print()
        print("Next steps:")
        print("  1. Launch Jupyter: jupyter notebook")
        print("  2. Open: RUN_Python_Rice_v1.ipynb")
        print("  3. Run all cells to test the full workflow")
        print()
        sys.exit(0)
    else:
        print("Some checks failed. Please fix the issues above.")
        print()
        print("For help, see: INSTALLATION.md")
        print("Or open an issue: https://github.com/RS-iCM/RSCM/issues")
        print()
        sys.exit(1)


if __name__ == '__main__':
    main()
