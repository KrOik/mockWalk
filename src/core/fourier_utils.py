import math
import numpy as np

def clamp_harmonics(freq: float, fs: float, harmonics: int) -> int:
    if freq <= 0 or fs <= 0:
        return 1
    nyquist = fs / 2.0
    max_h = int(nyquist / freq) - 1
    return int(max(1, min(harmonics, max_h)))

def build_design_matrix(t_sec: np.ndarray, freq: float, harmonics: int) -> np.ndarray:
    n = len(t_sec)
    omega = 2.0 * math.pi * freq
    A = np.empty((n, 2 * harmonics), dtype=np.float64)
    for k in range(1, harmonics + 1):
        angle = k * omega * t_sec
        A[:, 2 * (k - 1)] = np.cos(angle)
        A[:, 2 * (k - 1) + 1] = np.sin(angle)
    return A

def solve_ridge(A: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        x, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        return x
    ata = A.T @ A
    rhs = A.T @ y
    reg = alpha * np.eye(ata.shape[0], dtype=ata.dtype)
    try:
        return np.linalg.solve(ata + reg, rhs)
    except Exception:
        x, _, _, _ = np.linalg.lstsq(ata + reg, rhs, rcond=None)
        return x
