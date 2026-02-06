import numpy as np

def kalman_1d(y: np.ndarray, q: float, r: float) -> np.ndarray:
    if len(y) == 0:
        return y
    qv = float(q)
    rv = float(r)
    if qv <= 0 or rv <= 0:
        return y
    x = float(y[0])
    p = rv
    out = np.empty_like(y, dtype=np.float64)
    for i in range(len(y)):
        z = float(y[i])
        p = p + qv
        k = p / (p + rv)
        x = x + k * (z - x)
        p = (1.0 - k) * p
        out[i] = x
    return out
