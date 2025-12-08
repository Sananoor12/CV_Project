"""
Comprehensive Execution Script for All Modules
Generates all visualizations and outputs for every phase in every module
"""
import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).parent))

from src.config_ua_detrac import Config
from run_module1_comprehensive import main as run_module1
from run_module2_complete import main as run_module2
from run_module3_complete import main as run_module3

def main():
    """Run all modules comprehensively"""
    print("=" * 100)
    print("COMPREHENSIVE COMPUTER VISION PIPELINE")
    print("All Modules with Complete Visualizations")
    print("=" * 100)
    
    Config.create_directories()
    
    # Run Module 1
    print("\n" + "=" * 100)
    print("RUNNING MODULE 1: CLASSICAL IMAGE PROCESSING")
    print("=" * 100)
    run_module1()
    
    # Run Module 2
    print("\n" + "=" * 100)
    print("RUNNING MODULE 2: CLASSICAL FEATURE-BASED VISION")
    print("=" * 100)
    run_module2()
    
    # Run Module 3
    print("\n" + "=" * 100)
    print("RUNNING MODULE 3: DEEP LEARNING AND INTELLIGENT VISION")
    print("=" * 100)
    run_module3()
    
    print("\n" + "=" * 100)
    print("ALL MODULES COMPLETE")
    print("=" * 100)
    print("\nAll outputs saved to:")
    print(f"  Module 1: {Config.REPORTS_DIR / 'module1_comprehensive'}")
    print(f"  Module 2: {Config.REPORTS_DIR / 'module2_complete'}")
    print(f"  Module 3: {Config.REPORTS_DIR / 'module3_complete'}")
    print("=" * 100)

if __name__ == "__main__":
    main()
