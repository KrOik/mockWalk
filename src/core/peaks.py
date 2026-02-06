import numpy as np
import math
from src.config import EPS
from src.core.signal import robust_mad
from src.utils.time_utils import to_seconds

def detect_peaks(t_sec: np.ndarray, y: np.ndarray, fs: float, min_distance_sec: float) -> np.ndarray:
    n = len(y)
    if n < 3:
        return np.array([], dtype=int)
    y0 = y - float(np.median(y))
    scale = robust_mad(y0)
    thr = float(np.median(y)) + 0.8 * scale
    cand = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > thr))[0] + 1
    if len(cand) == 0:
        return np.array([], dtype=int)
    min_dist = int(max(1, round(min_distance_sec * fs)))
    order = cand[np.argsort(y[cand])[::-1]]
    selected = []
    occupied = np.zeros(n, dtype=bool)
    for idx in order:
        lo = max(0, idx - min_dist)
        hi = min(n, idx + min_dist + 1)
        if occupied[lo:hi].any():
            continue
        selected.append(idx)
        occupied[lo:hi] = True
    selected = np.array(sorted(selected), dtype=int)
    return selected

def grid_peaks(t_sec: np.ndarray, y: np.ndarray, period: float) -> np.ndarray:
    if period <= 0 or len(t_sec) == 0:
        return np.array([], dtype=np.float64)
    start = float(t_sec[0])
    end = float(t_sec[-1])
    peaks = []
    while start + period <= end + 1e-9:
        mask = (t_sec >= start) & (t_sec < start + period)
        if np.any(mask):
            idxs = np.where(mask)[0]
            pick = int(idxs[int(np.argmax(y[mask]))])
            peaks.append(float(t_sec[pick]))
        start += period
    return np.array(peaks, dtype=np.float64)

def grid_peaks_with_start(t_sec: np.ndarray, y: np.ndarray, period: float, start_sec: float) -> np.ndarray:
    if period <= 0 or len(t_sec) == 0:
        return np.array([], dtype=np.float64)
    start = float(start_sec)
    end = float(t_sec[-1])
    peaks = []
    while start + period <= end + 1e-9:
        mask = (t_sec >= start) & (t_sec < start + period)
        if np.any(mask):
            idxs = np.where(mask)[0]
            pick = int(idxs[int(np.argmax(y[mask]))])
            peaks.append(float(t_sec[pick]))
        start += period
    return np.array(peaks, dtype=np.float64)

def peaks_sec_to_ns(t_ns: np.ndarray, peaks_sec: np.ndarray) -> np.ndarray:
    if len(t_ns) == 0 or len(peaks_sec) == 0:
        return np.array([], dtype=np.int64)
    t_sec = to_seconds(t_ns)
    out = np.empty(len(peaks_sec), dtype=np.int64)
    for i, p in enumerate(peaks_sec):
        j = int(np.searchsorted(t_sec, p))
        if j <= 0:
            idx = 0
        elif j >= len(t_sec):
            idx = len(t_sec) - 1
        else:
            idx = j if abs(t_sec[j] - p) <= abs(t_sec[j - 1] - p) else (j - 1)
        out[i] = int(t_ns[idx])
    return np.unique(out)

def peaks_ns_to_local_sec(sensor_t0_ns: int, peaks_ns: np.ndarray) -> np.ndarray:
    if len(peaks_ns) == 0:
        return np.array([], dtype=np.float64)
    return (peaks_ns.astype(np.float64) - float(sensor_t0_ns)) / 1e9

def phase_from_peaks(t_sec: np.ndarray, peaks_sec: np.ndarray) -> np.ndarray:
    if len(peaks_sec) < 2:
        return np.full_like(t_sec, np.nan, dtype=np.float64)
    idx = np.searchsorted(peaks_sec, t_sec, side="right") - 1
    valid = (idx >= 0) & (idx < len(peaks_sec) - 1)
    phi = np.full_like(t_sec, np.nan, dtype=np.float64)
    i = idx[valid]
    t0 = peaks_sec[i]
    t1 = peaks_sec[i + 1]
    denom = (t1 - t0) + EPS
    u = (t_sec[valid] - t0) / denom
    phi[valid] = (2.0 * math.pi) * u
    return phi

def phase_offset_from_peaks(peaks_sec: np.ndarray, freq: float) -> float:
    if len(peaks_sec) == 0 or freq <= 0:
        return 0.0
    omega = 2.0 * math.pi * freq
    a = (-omega * peaks_sec) % (2.0 * math.pi)
    s = float(np.mean(np.sin(a)))
    c = float(np.mean(np.cos(a)))
    if abs(s) <= EPS and abs(c) <= EPS:
        return 0.0
    return float(math.atan2(s, c))
