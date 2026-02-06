#!/usr/bin/env python3
import sys
import os

# Ensure the current directory is in sys.path so we can import src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.main import run_analysis

def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_gait.py <data_dir> [--kalman] [--plot]")
        # Default for testing/dev if no args provided, or just exit
        # sys.exit(1)
        # For compatibility with original script default behavior:
        base_dir = r"c:\Users\29668\Documents\VoxLoction\refer\20260204_214640"
    else:
        base_dir = sys.argv[1]

    base_dir = os.path.abspath(base_dir)
    enable_kalman = "--kalman" in sys.argv
    do_plot = "--plot" in sys.argv
    
    if not os.path.exists(base_dir) and len(sys.argv) < 2:
        print(f"Default directory not found: {base_dir}")
        print("Please provide a valid data directory.")
        sys.exit(1)

    run_analysis(base_dir, enable_kalman=enable_kalman, do_plot=do_plot)

if __name__ == "__main__":
    main()
