import math
import numpy as np
from src.config import EPS

def wrap_phase_arr(x: np.ndarray) -> np.ndarray:
    return (x + math.pi) % (2.0 * math.pi) - math.pi

def circular_mean_angle(angles: np.ndarray) -> float:
    if len(angles) == 0:
        return 0.0
    s = float(np.mean(np.sin(angles)))
    c = float(np.mean(np.cos(angles)))
    if abs(s) <= EPS and abs(c) <= EPS:
        return 0.0
    return float(math.atan2(s, c))

def wrap_angle_np(x: np.ndarray) -> np.ndarray:
    return (x + math.pi) % (2.0 * math.pi) - math.pi

def wrap_angle(x: float) -> float:
    return float((x + math.pi) % (2.0 * math.pi) - math.pi)
