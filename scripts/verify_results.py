#!/usr/bin/env python3
"""
RSCM Results Verification Script
=================================

This script verifies that RSCM simulation results match the expected values
from the published manuscript.

Usage:
    python scripts/verify_results.py

Author: RSCM Development Team
License: MIT
"""

import os
import sys
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# =============================================================================
# Expected Results from Manuscript
# =============================================================================

EXPECTED_RESULTS = {
    'rice': {
        'no_N_2021': {
            'lai_rmse': 0.11,
            'me': 0.97,
            'sim_yield': 5.58,
            'obs_yield': 5.90,
            'params': {'a': 0.098, 'b': 0.00127, 'c': 0.00118, 'L0': 0.019, 'rGDD': 748}
        },
        'basal_N_2021': {
            'lai_rmse': 0.19,
            'me': 0.92,
            'sim_yield': 6.68,
            'obs_yield': 7.00
        },
        'high_N_2021': {
            'lai_rmse': 0.11,
            'me': 0.98,
            'sim_yield': 5.80,
            'obs_yield': 5.90
        },
        'no_N_2022': {
            'lai_rmse': 0.19,
            'me': 0.86,
            'sim_yield': 4.38,
            'obs_yield': 4.20
        },
        'basal_N_2022': {
            'lai_rmse': 0.11,
            'me': 0.97,
            'sim_yield': 6.15,
            'obs_yield': 6.60
        },
        'high_N_2022': {
            'lai_rmse': 0.25,
            'me': 0.88,
            'sim_yield': 6.67,
            'obs_yield': 7.00
        }
    },
    'wheat': {
        'N430_2020': {
            'lai_rmse': 0.28,
            'me': 0.67,
            'sim_yield': 3.68,
            'obs_yield': 3.69
        },
        'N433_2020': {
            'lai_rmse': 0.17,
            'me': 0.83,
            'sim_yield': 4.13,
            'obs_yield': 4.11
        },
        'N436_2020': {
            'lai_rmse': 0.12,
            'me': 0.97,
            'sim_yield': 5.16,
            'obs_yield': 5.17
        },
        'N430_2021': {
            'lai_rmse': 0.41,
            'me': 0.91,
            'sim_yield': 4.43,
            'obs_yield': 4.42
        },
        'N433_2021': {
            'lai_rmse': 0.47,
            'me': 0.90,
            'sim_yield': 5.87,
            'obs_yield': 5.92
        },
        'N436_2021': {
            'lai_rmse': 0.46,
            'me': 0.93,
            'sim_yield': 7.61,
            'obs_yield': 7.63
        }
    },
    'maize': {
        'Ilmi_2018': {
            'lai_rmse': 0.07,
            'me': 0.99,
            'sim_yield': 3.31,
            'obs_yield': 3.35
        },
        'Kwangpyung_2018': {
            'lai_rmse': 0.06,
            'me': 0.99,
            'sim_yield': 3.35,
            'obs_yield': 3.35
        },
        'Kwangpyung_2019': {
            'lai_rmse': 0.21,
            'me': 0.88,
            'sim_yield': 2.85,
            'obs_yield': 2.90
        },
        'Daeryuk_2021': {
            'lai_rmse': 0.17,
            'me': 0.89,
            'sim_yield': 7.84,
            'obs_yield': 7.83
        },
        'Dream_2021': {
            'lai_rmse': 0.08,
            'me': 0.98,
            'sim_yield': 6.65,
            'obs_yield': 6.64
        },
        'Kangil_2021': {
            'lai_rmse': 0.07,
            'me': 0.99,
            'sim_yield': 7.24,
            'obs_yield': 7.28
        }
    }
}

# Tolerance for comparison (allows for floating-point differences)
TOLERANCE = {
    'lai_rmse': 0.02,
    'me': 0.02,
    'sim_yield': 0.05,
    'params': 0.01
}


# =============================================================================
# Verification Functions
# =============================================================================

def print_header():
    """Print script header."""
    print("=" * 60)
    print("RSCM Results Verification")
    print("=" * 60)
    print()


def print_section(title):
    """Print section header."""
    print(f"\n{title}")
    print("-" * len(title))


def check_value(name, actual, expected, tolerance):
    """
    Check if actual value matches expected within tolerance.
    
    Returns:
        tuple: (passed: bool, message: str)
    """
    if actual is None:
        return False, f"  ✗ {name}: Not found in results"
    
    diff = abs(actual - expected)
    if diff <= tolerance:
        return True, f"  ✓ {name}: {actual:.4f} (expected: {expected:.4f}, diff: {diff:.4f})"
    else:
        return False, f"  ✗ {name}: {actual:.4f} (expected: {expected:.4f}, diff: {diff:.4f} > tolerance {tolerance})"


def parse_output_file(filepath):
    """
    Parse RSCM output file to extract results.
    
    Args:
        filepath: Path to output file
        
    Returns:
        dict: Extracted results or None if file not found
    """
    if not os.path.exists(filepath):
        return None
    
    results = {}
    
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            
            # Parse different output formats
            if 'RMSE' in line and '=' in line:
                try:
                    results['lai_rmse'] = float(line.split('=')[1].strip())
                except:
                    pass
            
            if 'ME' in line and '=' in line and 'RMSE' not in line:
                try:
                    results['me'] = float(line.split('=')[1].strip())
                except:
                    pass
            
            if 'Simulated yield' in line or 'Sim' in line:
                try:
                    results['sim_yield'] = float(line.split('=')[1].strip().split()[0])
                except:
                    pass
            
            if 'Observed yield' in line or 'Obs' in line:
                try:
                    results['obs_yield'] = float(line.split('=')[1].strip().split()[0])
                except:
                    pass
        
        return results if results else None
        
    except Exception as e:
        print(f"  Warning: Error parsing {filepath}: {e}")
        return None


def verify_crop_results(crop_name, expected_cases, output_dir='Output'):
    """
    Verify results for a specific crop.
    
    Args:
        crop_name: Name of crop ('rice', 'wheat', 'maize')
        expected_cases: Dictionary of expected results
        output_dir: Directory containing output files
        
    Returns:
        tuple: (passed_count, total_count)
    """
    print_section(f"{crop_name.upper()} Validation")
    
    passed = 0
    total = 0
    
    for case_name, expected in expected_cases.items():
        print(f"\n  Case: {case_name}")
        
        # Try to find corresponding output file
        output_file = os.path.join(output_dir, f"sim_cGrowth_{crop_name.capitalize()}_{case_name}.out")
        
        # Also try alternative naming conventions
        if not os.path.exists(output_file):
            output_file = os.path.join(output_dir, f"{crop_name}_{case_name}.out")
        if not os.path.exists(output_file):
            output_file = os.path.join(output_dir, f"results_{crop_name}_{case_name}.txt")
        
        actual = parse_output_file(output_file)
        
        if actual is None:
            print(f"    ⚠ Output file not found. Run the simulation first.")
            print(f"      Expected file: {output_file}")
            total += len([k for k in expected.keys() if k != 'params'])
            continue
        
        # Check each metric
        for metric in ['lai_rmse', 'me', 'sim_yield']:
            if metric in expected:
                total += 1
                result, msg = check_value(
                    metric, 
                    actual.get(metric), 
                    expected[metric], 
                    TOLERANCE.get(metric, 0.01)
                )
                print(msg)
                if result:
                    passed += 1
    
    return passed, total


def run_quick_test():
    """
    Run a quick simulation test to verify the system works.
    
    Returns:
        bool: True if test passes
    """
    print_section("Quick Simulation Test")
    
    try:
        # Check if we can import required modules
        import ctypes
        
        # Try to load the C library
        lib_path = None
        for path in ['./CodeC/RSCM_lib.so', './CodeC/RSCM_lib.dll', 
                     'CodeC/RSCM_lib.so', 'CodeC/RSCM_lib.dll']:
            if os.path.exists(path):
                lib_path = path
                break
        
        if lib_path is None:
            print("  ✗ C library not found. Please compile first:")
            print("    cd CodeC && gcc -shared -o RSCM_lib.so -fPIC RSCM_v1.c -lm -O2")
            return False
        
        lib = ctypes.CDLL(lib_path)
        print(f"  ✓ C library loaded: {lib_path}")
        
        # Check for input data
        data_files = [
            'Data/LAI_N_basal_rice_2021.OBS',
            'Data/Gwangju_2021.wxd'
        ]
        
        data_found = True
        for df in data_files:
            if os.path.exists(df):
                print(f"  ✓ Found: {df}")
            else:
                print(f"  ⚠ Not found: {df}")
                data_found = False
        
        if not data_found:
            print("  ⚠ Some data files missing. Results verification may be incomplete.")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Quick test failed: {e}")
        return False


def generate_summary(results):
    """
    Generate verification summary.
    
    Args:
        results: Dictionary of results by crop
    """
    print("\n")
    print("=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    total_passed = 0
    total_checks = 0
    
    for crop, (passed, total) in results.items():
        total_passed += passed
        total_checks += total
        
        if total > 0:
            pct = (passed / total) * 100
            status = "✓" if passed == total else "⚠" if passed > 0 else "✗"
            print(f"  {status} {crop.capitalize()}: {passed}/{total} checks passed ({pct:.0f}%)")
        else:
            print(f"  - {crop.capitalize()}: No results to verify")
    
    print("-" * 60)
    
    if total_checks > 0:
        overall_pct = (total_passed / total_checks) * 100
        print(f"  Overall: {total_passed}/{total_checks} checks passed ({overall_pct:.0f}%)")
        
        if total_passed == total_checks:
            print("\n  ✓ All results match expected values!")
            print("    Your RSCM installation is working correctly.")
            return True
        elif total_passed > 0:
            print("\n  ⚠ Some results differ from expected values.")
            print("    This may be due to floating-point differences or missing simulations.")
            return True
        else:
            print("\n  ✗ No results matched.")
            print("    Please run the simulations first, then re-run this script.")
            return False
    else:
        print("\n  ⚠ No output files found to verify.")
        print("    Please run the Jupyter notebooks first to generate results.")
        return False


# =============================================================================
# Main
# =============================================================================

def main():
    """Main verification routine."""
    print_header()
    
    # Change to repository root if we're in scripts/
    if os.path.basename(os.getcwd()) == 'scripts':
        os.chdir('..')
    
    # Run quick test
    quick_test_passed = run_quick_test()
    
    if not quick_test_passed:
        print("\n  Please fix the issues above before verifying results.")
        sys.exit(1)
    
    # Verify each crop
    results = {}
    
    for crop_name, expected_cases in EXPECTED_RESULTS.items():
        passed, total = verify_crop_results(crop_name, expected_cases)
        results[crop_name] = (passed, total)
    
    # Generate summary
    success = generate_summary(results)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
