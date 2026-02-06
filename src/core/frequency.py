import numpy as np
from src.config import MIN_FREQ_HZ, MAX_FREQ_HZ, EPS
from src.utils.time_utils import to_seconds, sampling_stats, overlap_range_ns, crop_data_to_ns
from src.core.signal import robust_center, detrend_linear
from src.core.fourier_utils import clamp_harmonics, build_design_matrix

def fft_peak_frequency(t_sec: np.ndarray, y: np.ndarray, fs: float, min_freq: float, max_freq: float) -> float:
    n = len(y)
    if n < 16 or fs <= 0:
        return 0.0
    y0 = y - np.mean(y)
    w = np.hanning(n)
    yf = np.fft.rfft(y0 * w)
    p = np.abs(yf) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= min_freq) & (freqs <= max_freq)
    if not np.any(band):
        return 0.0
    idx = int(np.argmax(p[band]))
    return float(freqs[band][idx])

def autocorr_peak_frequency(y: np.ndarray, fs: float, min_freq: float, max_freq: float) -> float:
    n = len(y)
    if n < 16 or fs <= 0:
        return 0.0
    y0 = y - np.mean(y)
    ac = np.correlate(y0, y0, mode="full")[n - 1 :]
    min_lag = int(fs / max_freq)
    max_lag = int(fs / min_freq)
    max_lag = min(max_lag, n - 1)
    if min_lag >= max_lag:
        return 0.0
    seg = ac[min_lag : max_lag + 1]
    best = int(np.argmax(seg)) + min_lag
    return float(fs / best) if best > 0 else 0.0

def estimate_start_frequency(linear_data: dict, gyro_data: dict | None) -> float:
    lin_mag = np.sqrt(linear_data["x"] ** 2 + linear_data["y"] ** 2 + linear_data["z"] ** 2)
    lin_stats = sampling_stats(linear_data["t"])
    lin_fs = lin_stats["fs"]
    lin_t = to_seconds(linear_data["t"])
    f_fft_lin = fft_peak_frequency(lin_t, lin_mag, lin_fs, MIN_FREQ_HZ, MAX_FREQ_HZ)
    f_ac_lin = autocorr_peak_frequency(lin_mag, lin_fs, MIN_FREQ_HZ, MAX_FREQ_HZ)

    candidates = [f for f in [f_fft_lin, f_ac_lin] if f > 0]

    if gyro_data is not None and len(gyro_data["t"]) >= 16:
        gyro_stats = sampling_stats(gyro_data["t"])
        gyro_fs = gyro_stats["fs"]
        gyro_t = to_seconds(gyro_data["t"])
        for axis in ["x", "y", "z"]:
            y, _ = robust_center(gyro_data[axis])
            f_fft = fft_peak_frequency(gyro_t, y, gyro_fs, MIN_FREQ_HZ, MAX_FREQ_HZ)
            if f_fft > 0:
                candidates.append(f_fft)

    if not candidates:
        return 0.0
    return float(np.median(np.array(candidates)))

def frequency_fit_error(datasets, freq: float, harmonics: int = 8) -> float:
    total = 0.0
    for t_sec, y, fs in datasets:
        sig_std = float(np.std(y))
        if sig_std <= EPS:
            sig_std = 1.0
        h = clamp_harmonics(freq, fs, harmonics)
        A = build_design_matrix(t_sec, freq, h)
        x, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        recon = A @ x
        total += float(np.sum((y - recon) ** 2) / (sig_std**2))
    return total

def pick_frequency_candidate(linear_data: dict, gyro_data: dict | None, start_freq: float) -> tuple[float, dict]:
    common_start, common_end = overlap_range_ns(linear_data, gyro_data, None)
    if common_start > 0 and common_end > common_start:
        lin_crop = crop_data_to_ns(linear_data, common_start, common_end)
        gyro_crop = crop_data_to_ns(gyro_data, common_start, common_end) if gyro_data is not None else None
    else:
        lin_crop = linear_data
        gyro_crop = gyro_data

    datasets = []
    t_lin = to_seconds(lin_crop["t"])
    fs_lin = sampling_stats(lin_crop["t"])["fs"]
    for axis in ["x", "y", "z"]:
        y, _ = robust_center(lin_crop[axis])
        y = detrend_linear(t_lin, y)
        datasets.append((t_lin, y, fs_lin))

    if gyro_crop is not None and len(gyro_crop["t"]) > 0:
        t_gyro = to_seconds(gyro_crop["t"])
        fs_gyro = sampling_stats(gyro_crop["t"])["fs"]
        for axis in ["x", "y", "z"]:
            y, _ = robust_center(gyro_crop[axis])
            y = detrend_linear(t_gyro, y)
            datasets.append((t_gyro, y, fs_gyro))

    cand = set()
    for f in [start_freq]:
        for g in [f, f / 2.0, f * 2.0]:
            if MIN_FREQ_HZ <= g <= MAX_FREQ_HZ:
                cand.add(float(g))
    cand = sorted(cand)
    if not cand:
        return start_freq, {}

    scores = {}
    best_f = cand[0]
    best_err = float("inf")
    for f in cand:
        err = frequency_fit_error(datasets, f, harmonics=8)
        scores[f] = err
        if err < best_err - 1e-9 or (abs(err - best_err) <= 1e-9 and f < best_f):
            best_err = err
            best_f = f
    return best_f, scores

def select_optimal_harmonics(t_sec, y, freq, fs, max_harmonics=24):
    best_aic = float('inf')
    best_h = 1
    n = len(t_sec)
    
    for h in range(1, max_harmonics + 1):
        h = clamp_harmonics(freq, fs, h)
        if h <= 0:
            continue
        A = build_design_matrix(t_sec, freq, h)
        x, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        recon = A @ x
        rss = float(np.sum((y - recon) ** 2))
        
        if rss <= EPS:
            aic = -float('inf')
        else:
            k_params = 2 * h
            aic = n * np.log(rss / n) + 2 * k_params
            
        if aic < best_aic:
            best_aic = aic
            best_h = h
            
    return best_h

def optimize_frequency_global(datasets, start_freq, harmonics=10):
    best_freq = start_freq
    best_total_error = float('inf')
    
    search_range = np.linspace(max(0.1, start_freq - 0.4), start_freq + 0.4, 80)
    
    for f in search_range:
        total_error = 0
        for t, signal, fs in datasets:
            sig_std = np.std(signal)
            if sig_std == 0:
                sig_std = 1
            h = clamp_harmonics(f, fs, harmonics)
            A = build_design_matrix(t, f, h)
            x, _, _, _ = np.linalg.lstsq(A, signal, rcond=None)
            recon = A @ x
            error = float(np.sum((signal - recon) ** 2) / (sig_std**2))
            total_error += error
            
        if total_error < best_total_error:
            best_total_error = total_error
            best_freq = f
            
    center = best_freq
    search_range_fine = np.linspace(center - 0.05, center + 0.05, 100)
    
    for f in search_range_fine:
        total_error = 0
        for t, signal, fs in datasets:
            sig_std = np.std(signal)
            if sig_std == 0:
                sig_std = 1
            h = clamp_harmonics(f, fs, harmonics)
            A = build_design_matrix(t, f, h)
            x, _, _, _ = np.linalg.lstsq(A, signal, rcond=None)
            recon = A @ x
            error = float(np.sum((signal - recon) ** 2) / (sig_std**2))
            total_error += error
            
        if total_error < best_total_error:
            best_total_error = total_error
            best_freq = f
            
    return best_freq
