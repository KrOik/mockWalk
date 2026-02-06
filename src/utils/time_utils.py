import numpy as np

def to_seconds(t_ns: np.ndarray) -> np.ndarray:
    if len(t_ns) == 0:
        return np.array([], dtype=np.float64)
    t0 = t_ns[0]
    return (t_ns - t0) / 1e9

def sampling_stats(t_ns: np.ndarray) -> dict:
    t_sec = to_seconds(t_ns)
    if len(t_sec) < 3:
        return {"fs": 0.0, "dt_median": 0.0, "dt_std": 0.0, "duration": 0.0}
    dt = np.diff(t_sec)
    dt_median = float(np.median(dt))
    fs = float(1.0 / dt_median) if dt_median > 0 else 0.0
    return {
        "fs": fs,
        "dt_median": dt_median,
        "dt_std": float(np.std(dt)),
        "duration": float(t_sec[-1] - t_sec[0]),
    }

def overlap_range_ns(*datasets) -> tuple[int, int]:
    starts = [int(d["t"][0]) for d in datasets if d is not None and len(d["t"]) > 0]
    ends = [int(d["t"][-1]) for d in datasets if d is not None and len(d["t"]) > 0]
    if not starts or not ends:
        return 0, 0
    return max(starts), min(ends)

def crop_data_to_ns(data: dict, start_ns: int, end_ns: int) -> dict:
    t = data["t"]
    mask = (t >= start_ns) & (t <= end_ns)
    if not np.any(mask):
        return {"t": np.array([], dtype=t.dtype), "x": np.array([]), "y": np.array([]), "z": np.array([])}
    return {"t": t[mask], "x": data["x"][mask], "y": data["y"][mask], "z": data["z"][mask]}

def time_split_indices(n: int, train_ratio: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    n_train = int(max(8, min(n - 8, round(n * train_ratio))))
    idx_train = np.arange(0, n_train, dtype=int)
    idx_test = np.arange(n_train, n, dtype=int)
    return idx_train, idx_test
