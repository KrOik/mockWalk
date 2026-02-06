import os
import sys
import json
import numpy as np
from src.config import MIN_FREQ_HZ, MAX_FREQ_HZ, ENABLE_KALMAN
from src.io.loader import load_data
from src.utils.time_utils import to_seconds, sampling_stats, overlap_range_ns, crop_data_to_ns
from src.core.signal import axis_amplitude, robust_mad
from src.core.frequency import estimate_start_frequency, pick_frequency_candidate, optimize_frequency_global
from src.core.peaks import detect_peaks, peaks_sec_to_ns, peaks_ns_to_local_sec, grid_peaks, grid_peaks_with_start
from src.core.fourier import (
    fit_axis_linear_discrete, fit_axis_gyro_discrete, fit_axis_gravity_discrete,
    coeffs_to_flat_list, pulses_to_flat_list, synth_mock_axis
)
from src.viz.plotter import plot_results

def run_analysis(base_dir, prefer_feature=False, enable_kalman=False, do_plot=False):
    # Set global config if needed (though cleaner to pass as args, here we might need to patch config or just use args)
    # In this refactoring, we passed ENABLE_KALMAN via config, but it's a constant in src.config.
    # If we want to change it dynamically, we should have made it a variable or passed it.
    # For now, let's assume config.py holds the default, and we might need to reload or set it if we really want to change it.
    # But since config.py is imported by other modules, changing it here won't affect them unless we modify the module attribute.
    import src.config
    src.config.ENABLE_KALMAN = enable_kalman

    print(f"Loading data from {base_dir}...")
    linear_data = load_data(os.path.join(base_dir, "linear.csv"))
    gyro_data = load_data(os.path.join(base_dir, "gyro.csv"))
    gravity_data = load_data(os.path.join(base_dir, "gravity.csv"))

    if linear_data is None:
        print("Error: Linear data is required.")
        return

    # Check amplitudes
    amp_x = axis_amplitude(linear_data["x"])
    amp_y = axis_amplitude(linear_data["y"])
    amp_z = axis_amplitude(linear_data["z"])
    max_amp = max(amp_x, amp_y, amp_z)
    print(f"Amplitudes: X={amp_x:.3f}, Y={amp_y:.3f}, Z={amp_z:.3f}, Max={max_amp:.3f}")
    
    if max_amp < 0.3:
        print("Motion amplitude too low, skipping.")
        return

    # Frequency estimation
    f_start = estimate_start_frequency(linear_data, gyro_data)
    print(f"Estimated start frequency: {f_start:.3f} Hz")
    
    if f_start < MIN_FREQ_HZ or f_start > MAX_FREQ_HZ:
        print(f"Frequency out of range ({MIN_FREQ_HZ}-{MAX_FREQ_HZ} Hz).")
        return

    # Refine frequency
    f_cand, scores = pick_frequency_candidate(linear_data, gyro_data, f_start)
    print(f"Refined frequency candidate: {f_cand:.3f} Hz")

    # Optimization
    common_start, common_end = overlap_range_ns(linear_data, gyro_data, gravity_data)
    if common_start > 0 and common_end > common_start:
        lin_crop = crop_data_to_ns(linear_data, common_start, common_end)
        gyro_crop = crop_data_to_ns(gyro_data, common_start, common_end) if gyro_data is not None else None
        grav_crop = crop_data_to_ns(gravity_data, common_start, common_end) if gravity_data is not None else None
    else:
        lin_crop = linear_data
        gyro_crop = gyro_data
        grav_crop = gravity_data

    opt_datasets = []
    t_lin = to_seconds(lin_crop["t"])
    fs_lin = sampling_stats(lin_crop["t"])["fs"]
    # Using Z axis for optimization primarily as it usually has strongest gait signal
    opt_datasets.append((t_lin, lin_crop["z"], fs_lin))
    
    f_opt = optimize_frequency_global(opt_datasets, f_cand)
    print(f"Optimized frequency: {f_opt:.3f} Hz")

    # Peak detection for phase warping
    peaks_ns = np.array([], dtype=np.int64)
    # Try detecting on Linear Z
    # Need to detrend/center for peak detection? detect_peaks handles basic centering
    peaks_idx = detect_peaks(t_lin, lin_crop["z"], fs_lin, 0.6 / f_opt)
    if len(peaks_idx) < 3:
        # Fallback to grid
        print("Not enough peaks detected, using grid.")
        peaks_sec = grid_peaks(t_lin, lin_crop["z"], 1.0/f_opt)
    else:
        peaks_sec = t_lin[peaks_idx]
        
    # Convert peaks to ns for consistent reference
    peaks_ns = peaks_sec_to_ns(lin_crop["t"], peaks_sec)
    
    # Analysis results container
    gait_params = {
        "frequency": float(f_opt),
        "duration": float(t_lin[-1] - t_lin[0]),
        "noiseSigma": 0.1,
        "humanize": True,
        "humanizeIntensity": 1.0,
        "fourierAccel": [[], [], []],
        "pulseAccel": [[], [], []],
        "freqMulAccel": [1.0, 1.0, 1.0],
        "dcAccel": [0.0, 0.0, 0.0],
        "fourierGyro": [[], [], []],
        "pulseGyro": [[], [], []],
        "freqMulGyro": [1.0, 1.0, 1.0],
        "dcGyro": [0.0, 0.0, 0.0],
        "fourierGravity": [[], [], []],
        "pulseGravity": [[], [], []],
        "freqMulGravity": [1.0, 1.0, 1.0],
        "gravity": [0.0, 0.0, 0.0],
        "noiseSigmaAccel": 0.0,
        "noiseSigmaGyro": 0.0,
        "noiseSigmaGravity": 0.0,
        "scoreAccel": [0.0, 0.0, 0.0],
        "scoreGyro": [0.0, 0.0, 0.0],
        "scoreGravity": [0.0, 0.0, 0.0]
    }

    # Fit Linear
    print("Fitting Linear...")
    # Recalculate peaks in local time for full dataset if needed, or use cropped
    # Using cropped data for fitting is better for consistency
    t_lin_fit = t_lin
    peaks_sec_fit = peaks_ns_to_local_sec(lin_crop["t"][0], peaks_ns)
    
    for i, axis in enumerate(["x", "y", "z"]):
        coeffs, pulses, meta = fit_axis_linear_discrete(
            t_lin_fit, lin_crop[axis], f_opt, fs_lin, 16, peaks_sec_fit, axis
        )
        gait_params["fourierAccel"][i] = coeffs_to_flat_list(coeffs)
        gait_params["pulseAccel"][i] = pulses_to_flat_list(pulses)
        gait_params["freqMulAccel"][i] = float(meta.get("freqMul", 1.0))
        gait_params["dcAccel"][i] = float(meta.get("dc", 0.0))
        gait_params["scoreAccel"][i] = float(meta.get("score_full_combo", 0.0))
        print(f"  Linear {axis.upper()}: score={meta.get('score_full_combo', 0.0):.1f}")

    lin_mads = []
    for i, axis in enumerate(["x", "y", "z"]):
        recon = synth_mock_axis(
            t_lin_fit,
            f_opt,
            gait_params["freqMulAccel"][i],
            gait_params["fourierAccel"][i],
            gait_params["pulseAccel"][i],
        ) + gait_params["dcAccel"][i]
        lin_mads.append(float(robust_mad(lin_crop[axis] - recon)))
    gait_params["noiseSigmaAccel"] = float(np.median(lin_mads)) if len(lin_mads) else 0.0

    # Fit Gyro
    if gyro_crop:
        print("Fitting Gyro...")
        t_gyro_fit = to_seconds(gyro_crop["t"])
        fs_gyro = sampling_stats(gyro_crop["t"])["fs"]
        # Align peaks to gyro time
        # peaks_ns are absolute. 
        # gyro local time 0 is gyro_crop["t"][0]
        peaks_sec_gyro = peaks_ns_to_local_sec(gyro_crop["t"][0], peaks_ns)
        
        for i, axis in enumerate(["x", "y", "z"]):
            coeffs, pulses, meta = fit_axis_gyro_discrete(
                t_gyro_fit, gyro_crop[axis], f_opt, fs_gyro, 16, peaks_sec_gyro, axis
            )
            gait_params["fourierGyro"][i] = coeffs_to_flat_list(coeffs)
            gait_params["pulseGyro"][i] = pulses_to_flat_list(pulses)
            gait_params["freqMulGyro"][i] = float(meta.get("freqMul", 1.0))
            gait_params["dcGyro"][i] = float(meta.get("dc", 0.0))
            gait_params["scoreGyro"][i] = float(meta.get("score_full_combo", 0.0))
            print(f"  Gyro {axis.upper()}: score={meta.get('score_full_combo', 0.0):.1f}")

        gyro_mads = []
        for i, axis in enumerate(["x", "y", "z"]):
            recon = synth_mock_axis(
                t_gyro_fit,
                f_opt,
                gait_params["freqMulGyro"][i],
                gait_params["fourierGyro"][i],
                gait_params["pulseGyro"][i],
            ) + gait_params["dcGyro"][i]
            gyro_mads.append(float(robust_mad(gyro_crop[axis] - recon)))
        gait_params["noiseSigmaGyro"] = float(np.median(gyro_mads)) if len(gyro_mads) else 0.0

    # Fit Gravity
    if grav_crop:
        print("Fitting Gravity...")
        t_grav_fit = to_seconds(grav_crop["t"])
        fs_grav = sampling_stats(grav_crop["t"])["fs"]
        
        for i, axis in enumerate(["x", "y", "z"]):
            coeffs, pulses, meta = fit_axis_gravity_discrete(
                t_grav_fit, grav_crop[axis], f_opt, fs_grav, 8
            )
            gait_params["fourierGravity"][i] = coeffs_to_flat_list(coeffs)
            gait_params["pulseGravity"][i] = pulses_to_flat_list(pulses)
            gait_params["freqMulGravity"][i] = float(meta.get("freqMul", 1.0))
            gait_params["gravity"][i] = float(meta.get("dc", 0.0))
            gait_params["scoreGravity"][i] = float(meta.get("score_full_combo", 0.0))
            print(f"  Gravity {axis.upper()}: score={meta.get('score_full_combo', 0.0):.1f}")

        grav_mads = []
        for i, axis in enumerate(["x", "y", "z"]):
            recon = synth_mock_axis(
                t_grav_fit,
                f_opt,
                gait_params["freqMulGravity"][i],
                gait_params["fourierGravity"][i],
                gait_params["pulseGravity"][i],
            ) + gait_params["gravity"][i]
            grav_mads.append(float(robust_mad(grav_crop[axis] - recon)))
        gait_params["noiseSigmaGravity"] = float(np.median(grav_mads)) if len(grav_mads) else 0.0

    sigmas = [
        float(gait_params.get("noiseSigmaAccel", 0.0)),
        float(gait_params.get("noiseSigmaGyro", 0.0)),
        float(gait_params.get("noiseSigmaGravity", 0.0)),
    ]
    sigmas = [s for s in sigmas if s > 0]
    if sigmas:
        gait_params["noiseSigma"] = float(np.median(sigmas))

    # Save results
    out_file = os.path.join(base_dir, "gait_analysis.json")
    with open(out_file, "w") as f:
        json.dump(gait_params, f, indent=2)
    print(f"Results saved to {out_file}")

    if do_plot:
        plot_results(lin_crop, gyro_crop, grav_crop, gait_params, out_path=os.path.join(base_dir, "fit.png"))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.main <data_dir> [--kalman] [--plot]")
        sys.exit(1)
        
    base_dir = sys.argv[1]
    enable_kalman = "--kalman" in sys.argv
    do_plot = "--plot" in sys.argv
    
    run_analysis(base_dir, enable_kalman=enable_kalman, do_plot=do_plot)
