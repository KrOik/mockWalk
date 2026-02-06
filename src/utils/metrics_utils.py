import numpy as np

EPS = 1e-12


def rmse_norm(real: np.ndarray, pred: np.ndarray) -> float:
    if len(real) == 0 or len(pred) == 0:
        return float("nan")
    e = real - pred
    rmse = float(np.sqrt(np.mean(e * e)))
    denom = float(np.std(real)) + EPS
    return rmse / denom


def corr(real: np.ndarray, pred: np.ndarray) -> float:
    if len(real) < 3 or len(pred) < 3:
        return float("nan")
    a = real - float(np.mean(real))
    b = pred - float(np.mean(pred))
    da = float(np.sqrt(np.sum(a * a)))
    db = float(np.sqrt(np.sum(b * b)))
    if da <= EPS or db <= EPS:
        return float("nan")
    return float(np.sum(a * b) / (da * db))


def summarize_xyz_metrics(real_xyz: np.ndarray, pred_xyz: np.ndarray) -> dict:
    rmse = []
    cc = []
    for i in range(3):
        rmse.append(rmse_norm(real_xyz[:, i], pred_xyz[:, i]))
        cc.append(corr(real_xyz[:, i], pred_xyz[:, i]))
    return {
        "rmse_norm_mean": float(np.nanmean(rmse)) if len(rmse) else float("nan"),
        "corr_mean": float(np.nanmean(cc)) if len(cc) else float("nan"),
        "rmse_norm_xyz": [float(x) for x in rmse],
        "corr_xyz": [float(x) for x in cc],
    }

