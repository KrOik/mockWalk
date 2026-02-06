import numpy as np
from src.config import EPS

def detrend_linear(t_sec: np.ndarray, y: np.ndarray) -> np.ndarray:
    if len(y) < 3:
        return y
    coef = np.polyfit(t_sec, y, 1)
    trend = coef[0] * t_sec + coef[1]
    return y - trend

def robust_center(y: np.ndarray) -> tuple[np.ndarray, float]:
    c = float(np.mean(y)) if len(y) else 0.0
    return y - c, c

def robust_mad(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return 1.4826 * mad

def moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) == 0:
        return y
    window = int(max(1, window))
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(y, kernel, mode="same")

def smooth_circular(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) == 0:
        return y
    w = int(max(1, window))
    pad = int(w // 2)
    if pad <= 0:
        return y
    ypad = np.concatenate([y[-pad:], y, y[:pad]]).astype(np.float64, copy=False)
    kernel = np.ones(w, dtype=np.float64) / float(w)
    sm = np.convolve(ypad, kernel, mode="same")
    return sm[pad : pad + len(y)]

def lowpass_ma(y: np.ndarray, fs: float, cutoff_hz: float) -> np.ndarray:
    if fs <= 0 or cutoff_hz <= 0:
        return y
    window = int(max(1, round(0.5 * fs / cutoff_hz)))
    return moving_average(y, window=window)

def remove_drift_ma(y: np.ndarray, fs: float, freq: float, max_cutoff_hz: float = 0.35) -> np.ndarray:
    if len(y) < 8 or fs <= 0:
        return y
    base = max(0.10, 0.20 * float(freq))
    cutoff = float(min(max_cutoff_hz, base, 0.25 * fs))
    if cutoff <= 0:
        return y
    return y - lowpass_ma(y, fs, cutoff)

def highpass_ma(y: np.ndarray, fs: float, cutoff_hz: float) -> np.ndarray:
    return y - lowpass_ma(y, fs, cutoff_hz)

def axis_amplitude(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    lo = float(np.percentile(y, 5))
    hi = float(np.percentile(y, 95))
    return 0.5 * (hi - lo)

def calculate_score(original: np.ndarray, reconstructed: np.ndarray) -> float:
    diff = np.abs(original - reconstructed)
    total_error = np.sum(diff)
    total_mag = np.sum(np.abs(original))
    
    if total_mag == 0:
        return 0.0 if total_error == 0 else -float('inf')
        
    return (1.0 - total_error / total_mag) * 100.0

def calculate_score_lowpass(original: np.ndarray, reconstructed: np.ndarray, fs: float, cutoff_hz: float = 8.0) -> float:
    return calculate_score(lowpass_ma(original, fs, cutoff_hz), lowpass_ma(reconstructed, fs, cutoff_hz))

def calculate_score_highpass(original: np.ndarray, reconstructed: np.ndarray, fs: float, cutoff_hz: float = 8.0) -> float:
    return calculate_score(highpass_ma(original, fs, cutoff_hz), highpass_ma(reconstructed, fs, cutoff_hz))
