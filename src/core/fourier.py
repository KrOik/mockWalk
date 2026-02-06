import math
import numpy as np
from src.config import EPS, ENABLE_KALMAN
from src.utils.math_utils import wrap_phase_arr, wrap_angle_np, wrap_angle
from src.utils.time_utils import time_split_indices
from src.core.signal import (
    robust_center, robust_mad, detrend_linear, remove_drift_ma, 
    calculate_score, calculate_score_lowpass, calculate_score_highpass, 
    lowpass_ma, highpass_ma, smooth_circular
)
from src.core.kalman import kalman_1d
from src.core.fourier_utils import clamp_harmonics, build_design_matrix, solve_ridge
from src.core.frequency import select_optimal_harmonics
from src.core.peaks import phase_from_peaks, phase_offset_from_peaks

def fit_fourier(
    t_sec: np.ndarray,
    y: np.ndarray,
    freq: float,
    harmonics: int,
    fs: float,
    alpha: float,
    robust: bool,
    max_iter: int = 10,
) -> tuple[np.ndarray, list[dict], float, float]:
    harmonics = clamp_harmonics(freq, fs, harmonics)
    A = build_design_matrix(t_sec, freq, harmonics)
    cond = float(np.linalg.cond(A)) if A.size else 0.0

    if not robust:
        x = solve_ridge(A, y, alpha)
    else:
        x = solve_ridge(A, y, alpha)
        for _ in range(max_iter):
            r = y - (A @ x)
            scale = robust_mad(r)
            if scale <= EPS:
                break
            delta = 1.345 * scale
            abs_r = np.abs(r) + EPS
            w = np.where(abs_r <= delta, 1.0, delta / abs_r)
            Aw = A * np.sqrt(w)[:, None]
            yw = y * np.sqrt(w)
            x_new = solve_ridge(Aw, yw, alpha)
            if np.linalg.norm(x_new - x) / (np.linalg.norm(x) + EPS) < 1e-4:
                x = x_new
                break
            x = x_new

    recon = A @ x
    coeffs = []
    for k in range(1, harmonics + 1):
        c_cos = float(x[2 * (k - 1)])
        c_sin = float(x[2 * (k - 1) + 1])
        mag = math.sqrt(c_cos * c_cos + c_sin * c_sin)
        phase = math.atan2(c_cos, c_sin)
        coeffs.append({"k": k, "mag": mag, "phase": phase})
    return recon, coeffs, cond, float(np.mean(np.abs(y)))

def build_gaussian_pulse_matrix(t_sec: np.ndarray, freq: float, mus: list[float], sigma_phi: float) -> np.ndarray:
    if len(t_sec) == 0 or freq <= 0 or len(mus) == 0 or sigma_phi <= 0:
        return np.zeros((len(t_sec), 0), dtype=np.float64)
    phase = (2.0 * math.pi * freq) * t_sec
    G = np.empty((len(t_sec), len(mus)), dtype=np.float64)
    for j, mu in enumerate(mus):
        d = wrap_phase_arr(phase - float(mu))
        G[:, j] = np.exp(-0.5 * (d / float(sigma_phi)) ** 2)
    return G

def fit_fourier_with_pulses(
    t_sec: np.ndarray,
    y: np.ndarray,
    freq: float,
    harmonics: int,
    fs: float,
    alpha: float,
    robust: bool,
    pulse_mus: list[float],
    pulse_sigma_phi: float,
    max_iter: int = 10,
) -> tuple[np.ndarray, list[dict], list[dict], float]:
    harmonics = clamp_harmonics(freq, fs, harmonics)
    A = build_design_matrix(t_sec, freq, harmonics)
    G = build_gaussian_pulse_matrix(t_sec, freq, pulse_mus, pulse_sigma_phi)
    X = np.concatenate([A, G], axis=1) if G.shape[1] else A
    cond = float(np.linalg.cond(X)) if X.size else 0.0

    if not robust:
        w = np.ones(len(y), dtype=np.float64)
        x = solve_ridge(X, y, alpha)
    else:
        w = np.ones(len(y), dtype=np.float64)
        x = solve_ridge(X, y, alpha)
        for _ in range(max_iter):
            r = y - (X @ x)
            scale = robust_mad(r)
            if scale <= EPS:
                break
            delta = 1.345 * scale
            abs_r = np.abs(r) + EPS
            w = np.where(abs_r <= delta, 1.0, delta / abs_r)
            Xw = X * np.sqrt(w)[:, None]
            yw = y * np.sqrt(w)
            x_new = solve_ridge(Xw, yw, alpha)
            if np.linalg.norm(x_new - x) / (np.linalg.norm(x) + EPS) < 1e-4:
                x = x_new
                break
            x = x_new

    recon = X @ x
    coeffs = []
    for k in range(1, harmonics + 1):
        c_cos = float(x[2 * (k - 1)])
        c_sin = float(x[2 * (k - 1) + 1])
        mag = math.sqrt(c_cos * c_cos + c_sin * c_sin)
        phase = math.atan2(c_cos, c_sin)
        coeffs.append({"k": k, "mag": mag, "phase": phase})

    pulses = []
    base = 2 * harmonics
    for j, mu in enumerate(pulse_mus):
        amp = float(x[base + j]) if base + j < len(x) else 0.0
        pulses.append({"mu": float(mu), "sigmaPhi": float(pulse_sigma_phi), "amp": amp})

    return recon, coeffs, pulses, cond

def coeffs_to_flat_list(coeffs: list[dict]) -> list[float]:
    out = []
    for c in coeffs:
        out.append(float(c["mag"]))
        out.append(float(c["phase"]))
    return out

def pulses_to_flat_list(pulses: list[dict]) -> list[float]:
    out = []
    for p in pulses:
        out.append(float(p["mu"]))
        out.append(float(p["sigmaPhi"]))
        out.append(float(p["amp"]))
    return out

def fit_axis_with_search(
    t_sec: np.ndarray,
    y_raw: np.ndarray,
    freq: float,
    fs: float,
    max_harmonics: int,
    is_gravity: bool,
    enable_detrend: bool,
) -> tuple[list[dict], dict]:
    t_use = t_sec
    y0 = y_raw.astype(np.float64, copy=False)

    if is_gravity:
        y_centered, dc = robust_center(y0)
    else:
        y_centered, dc = robust_center(y0)

    if enable_detrend:
        y_centered = detrend_linear(t_use, y_centered)
    if (not is_gravity) and enable_detrend:
        y_centered = remove_drift_ma(y_centered, fs, freq)
    if ENABLE_KALMAN and (not is_gravity):
        s = robust_mad(y_centered)
        if s > 0:
            r = s * s
            y_centered = kalman_1d(y_centered, q=0.01 * r, r=r)

    idx_train, idx_test = time_split_indices(len(y_centered))
    t_train = t_use[idx_train]
    y_train = y_centered[idx_train]
    t_test = t_use[idx_test]
    y_test = y_centered[idx_test]

    best_h = select_optimal_harmonics(t_train, y_train, freq, fs, max_harmonics=max_harmonics)
    best_h = clamp_harmonics(freq, fs, best_h)

    candidates = [
        {"alpha": 0.0, "robust": False},
        {"alpha": 0.001, "robust": False},
        {"alpha": 0.01, "robust": False},
        {"alpha": 0.05, "robust": False},
        {"alpha": 0.01, "robust": True},
    ]

    best = None
    for c in candidates:
        recon_tr, _, cond_tr, _ = fit_fourier(t_train, y_train, freq, best_h, fs, c["alpha"], c["robust"])
        score_tr = calculate_score(y_train, recon_tr)

        A_te = build_design_matrix(t_test, freq, best_h)
        A_tr = build_design_matrix(t_train, freq, best_h)
        x_tr = solve_ridge(A_tr, y_train, c["alpha"])
        recon_te = A_te @ x_tr if len(t_test) else np.array([], dtype=np.float64)
        score_te = calculate_score(y_test, recon_te) if len(t_test) else score_tr

        cand = {
            "harmonics": best_h,
            "alpha": float(c["alpha"]),
            "robust": bool(c["robust"]),
            "score_train": float(score_tr),
            "score_test": float(score_te),
            "cond": float(cond_tr),
            "dc": float(dc),
        }
        if best is None or cand["score_test"] > best["score_test"] + 1e-6:
            best = cand

    recon_full, coeffs, cond_full, mean_abs = fit_fourier(t_use, y_centered, freq, best["harmonics"], fs, best["alpha"], best["robust"])
    score_full = calculate_score(y_centered, recon_full)
    cutoff_lp = float(min(8.0, 0.25 * fs))
    score_full_lp = calculate_score_lowpass(y_centered, recon_full, fs, cutoff_hz=cutoff_lp)
    best.update(
        {
            "score_full": float(score_full),
            "score_full_lp": float(score_full_lp),
            "cond_full": float(cond_full),
            "mean_abs": float(mean_abs),
        }
    )
    return coeffs, best

def propose_pulse_mus_from_template(phi_grid: np.ndarray, template: np.ndarray, count: int = 2) -> list[float]:
    if len(phi_grid) == 0 or len(template) == 0:
        return []
    y = np.abs(template.astype(np.float64, copy=False))
    order = np.argsort(y)[::-1]
    mus = []
    min_sep = 0.7
    for idx in order:
        mu = float(phi_grid[int(idx)])
        ok = True
        for prev in mus:
            d = float(wrap_phase_arr(np.array([mu - prev]))[0])
            if abs(d) < min_sep:
                ok = False
                break
        if not ok:
            continue
        mus.append(mu)
        if len(mus) >= count:
            break
    mus.sort()
    return mus

def candidate_pulse_mu_sets(phi_grid: np.ndarray, template: np.ndarray) -> list[list[float]]:
    two_pi = 2.0 * math.pi
    base = [
        [0.0],
        [math.pi],
        [0.0, math.pi],
    ]
    tpl2 = propose_pulse_mus_from_template(phi_grid, template, count=2)
    tpl3 = propose_pulse_mus_from_template(phi_grid, template, count=3)
    if tpl2:
        base.append(tpl2)
    if tpl3:
        base.append(tpl3)
        base.append([tpl3[0]])
        if len(tpl3) >= 2:
            base.append([tpl3[1]])
    uniq = {}
    out = []
    for s in base:
        if not s:
            continue
        norm = []
        for mu in s:
            v = float(mu % two_pi)
            norm.append(round(v, 4))
        norm = sorted(set(norm))
        key = tuple(norm)
        if key in uniq:
            continue
        uniq[key] = True
        out.append([float(v) for v in norm])
    return out

def solve_fourier_pulses(
    t_sec: np.ndarray,
    y: np.ndarray,
    freq: float,
    harmonics: int,
    fs: float,
    alpha: float,
    robust: bool,
    pulse_mus: list[float],
    pulse_sigma_phi: float,
    max_iter: int = 10,
) -> tuple[np.ndarray, float]:
    harmonics = clamp_harmonics(freq, fs, harmonics)
    A = build_design_matrix(t_sec, freq, harmonics)
    G = build_gaussian_pulse_matrix(t_sec, freq, pulse_mus, pulse_sigma_phi)
    X = np.concatenate([A, G], axis=1) if G.shape[1] else A
    cond = float(np.linalg.cond(X)) if X.size else 0.0

    if not robust:
        x = solve_ridge(X, y, alpha)
        return x, cond

    x = solve_ridge(X, y, alpha)
    for _ in range(max_iter):
        r = y - (X @ x)
        scale = robust_mad(r)
        if scale <= EPS:
            break
        delta = 1.345 * scale
        abs_r = np.abs(r) + EPS
        w = np.where(abs_r <= delta, 1.0, delta / abs_r)
        Xw = X * np.sqrt(w)[:, None]
        yw = y * np.sqrt(w)
        x_new = solve_ridge(Xw, yw, alpha)
        if np.linalg.norm(x_new - x) / (np.linalg.norm(x) + EPS) < 1e-4:
            x = x_new
            break
        x = x_new
    return x, cond

def reconstruct_fourier_pulses(
    t_sec: np.ndarray,
    freq: float,
    harmonics: int,
    pulse_mus: list[float],
    pulse_sigma_phi: float,
    x: np.ndarray,
) -> tuple[np.ndarray, list[dict], list[dict]]:
    A = build_design_matrix(t_sec, freq, harmonics)
    G = build_gaussian_pulse_matrix(t_sec, freq, pulse_mus, pulse_sigma_phi)
    X = np.concatenate([A, G], axis=1) if G.shape[1] else A
    recon = X @ x

    coeffs = []
    for k in range(1, harmonics + 1):
        c_cos = float(x[2 * (k - 1)])
        c_sin = float(x[2 * (k - 1) + 1])
        mag = math.sqrt(c_cos * c_cos + c_sin * c_sin)
        phase = math.atan2(c_cos, c_sin)
        coeffs.append({"k": k, "mag": mag, "phase": phase})

    pulses = []
    base = 2 * harmonics
    for j, mu in enumerate(pulse_mus):
        amp = float(x[base + j]) if base + j < len(x) else 0.0
        pulses.append({"mu": float(mu), "sigmaPhi": float(pulse_sigma_phi), "amp": amp})

    return recon, coeffs, pulses

def build_phase_template(phi: np.ndarray, y: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(phi)
    if not np.any(mask):
        return np.zeros(bins, dtype=np.float64), np.zeros(bins, dtype=int)
    phi0 = phi[mask] % (2.0 * math.pi)
    y0 = y[mask].astype(np.float64, copy=False)
    med = float(np.median(y0))
    mad = robust_mad(y0)
    if mad > 0:
        y0 = np.clip(y0, med - 4.0 * mad, med + 4.0 * mad)
    idx = np.floor(phi0 / (2.0 * math.pi) * bins).astype(int)
    idx = np.clip(idx, 0, bins - 1)
    sums = np.zeros(bins, dtype=np.float64)
    cnt = np.zeros(bins, dtype=int)
    np.add.at(sums, idx, y0)
    np.add.at(cnt, idx, 1)
    template = np.zeros(bins, dtype=np.float64)
    nonzero = cnt > 0
    template[nonzero] = sums[nonzero] / cnt[nonzero]
    if not np.all(nonzero):
        x = np.arange(bins, dtype=np.float64)
        known = x[nonzero]
        vals = template[nonzero]
        if len(known) >= 2:
            template = np.interp(x, known, vals)
        elif len(known) == 1:
            template[:] = vals[0]
    return template, cnt

def build_design_matrix_phase(phi: np.ndarray, harmonics: int) -> np.ndarray:
    n = len(phi)
    A = np.empty((n, 2 * harmonics), dtype=np.float64)
    for k in range(1, harmonics + 1):
        angle = k * phi
        A[:, 2 * (k - 1)] = np.cos(angle)
        A[:, 2 * (k - 1) + 1] = np.sin(angle)
    return A

def fit_fourier_phase(phi: np.ndarray, y: np.ndarray, harmonics: int, alpha: float, robust: bool) -> tuple[np.ndarray, list[dict]]:
    if harmonics <= 0:
        return np.zeros_like(y), []
    A = build_design_matrix_phase(phi, harmonics)
    if not robust:
        x = solve_ridge(A, y, alpha)
    else:
        x = solve_ridge(A, y, alpha)
        for _ in range(10):
            r = y - (A @ x)
            scale = robust_mad(r)
            if scale <= EPS:
                break
            delta = 1.345 * scale
            abs_r = np.abs(r) + EPS
            w = np.where(abs_r <= delta, 1.0, delta / abs_r)
            Aw = A * np.sqrt(w)[:, None]
            yw = y * np.sqrt(w)
            x_new = solve_ridge(Aw, yw, alpha)
            if np.linalg.norm(x_new - x) / (np.linalg.norm(x) + EPS) < 1e-4:
                x = x_new
                break
            x = x_new

    recon = A @ x
    coeffs = []
    for k in range(1, harmonics + 1):
        c_cos = float(x[2 * (k - 1)])
        c_sin = float(x[2 * (k - 1) + 1])
        mag = math.sqrt(c_cos * c_cos + c_sin * c_sin)
        phase = math.atan2(c_cos, c_sin)
        coeffs.append({"k": k, "mag": mag, "phase": phase})
    return recon, coeffs

def select_optimal_harmonics_phase(phi: np.ndarray, y: np.ndarray, max_harmonics: int) -> int:
    best_aic = float("inf")
    best_h = 1
    n = len(phi)
    if n < 16:
        return 1
    for h in range(1, max_harmonics + 1):
        A = build_design_matrix_phase(phi, h)
        x, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        recon = A @ x
        rss = float(np.sum((y - recon) ** 2))
        if rss <= EPS:
            aic = -float("inf")
        else:
            k_params = 2 * h
            aic = n * np.log(rss / n) + 2 * k_params
        if aic < best_aic:
            best_aic = aic
            best_h = h
    return best_h

def synth_from_coeffs(phi: np.ndarray, coeffs: list[dict]) -> np.ndarray:
    out = np.zeros_like(phi, dtype=np.float64)
    for c in coeffs:
        k = int(c["k"])
        out += float(c["mag"]) * np.sin(k * phi + float(c["phase"]))
    return out

def synth_from_pulses_phase(phi: np.ndarray, pulses: list[dict]) -> np.ndarray:
    if len(pulses) == 0:
        return np.zeros_like(phi, dtype=np.float64)
    out = np.zeros_like(phi, dtype=np.float64)
    for p in pulses:
        mu = float(p.get("mu", 0.0))
        sigma = float(p.get("sigmaPhi", 0.0))
        amp = float(p.get("amp", 0.0))
        if sigma <= 0:
            continue
        d = (phi - mu + math.pi) % (2.0 * math.pi) - math.pi
        out += amp * np.exp(-0.5 * (d / sigma) ** 2)
    return out

def score_step_warp(
    t_sec: np.ndarray,
    y: np.ndarray,
    peaks_sec: np.ndarray,
    coeffs: list[dict],
    pulses: list[dict],
    freq_mul: float,
) -> dict:
    phi_warp = phase_from_peaks(t_sec, peaks_sec)
    mask = np.isfinite(phi_warp)
    if not np.any(mask):
        return {"score_full_combo": -float("inf")}

    mul = float(freq_mul)
    phi_m = ((phi_warp[mask] * mul) % (2.0 * math.pi)).astype(np.float64, copy=False)
    y_m = y[mask].astype(np.float64, copy=False)
    t_m = t_sec[mask].astype(np.float64, copy=False)
    seg = np.searchsorted(peaks_sec, t_m, side="right") - 1
    seg = np.clip(seg, 0, max(0, len(peaks_sec) - 2))

    delta_steps = (2.0 * math.pi) * (np.arange(17, dtype=np.float64) / 17.0) - math.pi
    delta_steps = delta_steps * (1.0 / 6.0)
    g = np.zeros(max(1, len(peaks_sec) - 1), dtype=np.float64)
    b = np.zeros_like(g, dtype=np.float64)
    d_step = np.zeros_like(g, dtype=np.float64)
    recon = np.zeros_like(y_m, dtype=np.float64)
    b_lim = 6.0 * robust_mad(y_m)

    for j in range(len(g)):
        mj = seg == j
        if not np.any(mj):
            continue
        phi_j = phi_m[mj]
        y_j = y_m[mj]
        best_s = -float("inf")
        best_gj = 0.0
        best_bj = 0.0
        best_dj = 0.0
        best_recon_j = None
        for dj in delta_steps:
            phi_use = (phi_j + float(dj)) % (2.0 * math.pi)
            s = synth_from_coeffs(phi_use, coeffs) + synth_from_pulses_phase(phi_use, pulses)
            A = np.column_stack([s, np.ones_like(s)])
            x, _, _, _ = np.linalg.lstsq(A, y_j, rcond=None)
            gj = float(x[0])
            bj = float(x[1])
            if gj > 3.0:
                gj = 3.0
            elif gj < -3.0:
                gj = -3.0
            if b_lim > 0:
                if bj > b_lim:
                    bj = b_lim
                elif bj < -b_lim:
                    bj = -b_lim
            recon_j = gj * s + bj
            sc = calculate_score(y_j, recon_j)
            if sc > best_s + 1e-9:
                best_s = sc
                best_gj = gj
                best_bj = bj
                best_dj = float(dj)
                best_recon_j = recon_j
        g[j] = float(best_gj)
        b[j] = float(best_bj)
        d_step[j] = float(best_dj)
        if best_recon_j is not None:
            recon[mj] = best_recon_j

    score = calculate_score(y_m, recon)
    return {
        "score_full": float(score),
        "score_full_lp": float(score),
        "score_full_hp": 0.0,
        "score_full_combo": float(score),
        "stepGains": [float(v) for v in g.tolist()],
        "stepBias": [float(v) for v in b.tolist()],
        "stepDeltas": [float(v) for v in d_step.tolist()],
        "stepDeltaMaxAbs": float(np.max(np.abs(d_step))) if len(d_step) else 0.0,
    }

def fit_axis_template(
    t_sec: np.ndarray,
    y_raw: np.ndarray,
    peaks_sec: np.ndarray,
    freq: float,
    fs: float,
    max_harmonics: int,
    enable_detrend: bool,
) -> tuple[list[dict], dict]:
    y0, dc = robust_center(y_raw.astype(np.float64, copy=False))
    if enable_detrend:
        y0 = detrend_linear(t_sec, y0)
        y0 = remove_drift_ma(y0, fs, freq)
    if ENABLE_KALMAN:
        s = robust_mad(y0)
        if s > 0:
            r = s * s
            y0 = kalman_1d(y0, q=0.01 * r, r=r)
    phi_warp = phase_from_peaks(t_sec, peaks_sec)
    template, cnt = build_phase_template(phi_warp, y0, bins=512)
    template = smooth_circular(template, window=7)
    phi_grid = (2.0 * math.pi) * (np.arange(len(template), dtype=np.float64) / float(len(template)))
    best_h = select_optimal_harmonics_phase(phi_grid, template, max_harmonics=int(min(max_harmonics, 24)))
    phi0 = phase_offset_from_peaks(peaks_sec, freq)
    candidates = [
        {"alpha": 0.0, "robust": False},
        {"alpha": 0.001, "robust": False},
        {"alpha": 0.01, "robust": False},
        {"alpha": 0.05, "robust": False},
        {"alpha": 0.01, "robust": True},
    ]
    best = None
    best_coeffs = []
    for c in candidates:
        recon_tmp, coeffs = fit_fourier_phase(phi_grid, template, best_h, c["alpha"], c["robust"])
        score_phase = calculate_score(template, recon_tmp)

        phi_const = (2.0 * math.pi * freq) * t_sec + phi0
        recon_time = synth_from_coeffs(phi_const, coeffs)
        score_time = calculate_score(y0, recon_time)

        mask = np.isfinite(phi_warp)
        score_warp = 0.0
        score_warp_gain = 0.0
        if np.any(mask):
            phi_m = phi_warp[mask]
            base = synth_from_coeffs(phi_m, coeffs)
            score_warp = calculate_score(y0[mask], base)
            t_m = t_sec[mask]
            seg = np.searchsorted(peaks_sec, t_m, side="right") - 1
            seg = np.clip(seg, 0, max(0, len(peaks_sec) - 2))
            g = np.zeros(max(1, len(peaks_sec) - 1), dtype=np.float64)
            for j in range(len(g)):
                mj = seg == j
                if not np.any(mj):
                    continue
                s = base[mj]
                denom = float(np.dot(s, s)) + 1e-6
                num = float(np.dot(s, y0[mask][mj]))
                gj = num / denom
                if gj > 3.0:
                    gj = 3.0
                elif gj < -3.0:
                    gj = -3.0
                g[j] = gj
            recon_gain = base * g[seg]
            score_warp_gain = calculate_score(y0[mask], recon_gain)

        cand = {
            "harmonics": int(best_h),
            "alpha": float(c["alpha"]),
            "robust": bool(c["robust"]),
            "score_phase": float(score_phase),
            "score_time": float(score_time),
            "score_warp": float(score_warp),
            "score_warp_gain": float(score_warp_gain),
            "dc": float(dc),
            "template_coverage": float(np.mean(cnt > 0)) if len(cnt) else 0.0,
            "phi0": float(phi0),
        }
        if best is None or cand["score_time"] > best["score_time"] + 1e-6:
            best = cand
            best_coeffs = coeffs
    adjusted = []
    for c in best_coeffs:
        adjusted.append(
            {"k": int(c["k"]), "mag": float(c["mag"]), "phase": wrap_angle(float(c["phase"]) + int(c["k"]) * phi0)}
        )
    return adjusted, best

def fit_axis_warp_phase(
    t_sec: np.ndarray,
    y_raw: np.ndarray,
    peaks_sec: np.ndarray,
    freq: float,
    fs: float,
    max_harmonics: int,
    enable_detrend: bool,
    freq_mul: float,
) -> tuple[list[dict], dict]:
    y0, dc = robust_center(y_raw.astype(np.float64, copy=False))
    if enable_detrend:
        y0 = detrend_linear(t_sec, y0)
        y0 = remove_drift_ma(y0, fs, freq)

    phi_warp = phase_from_peaks(t_sec, peaks_sec)
    mask = np.isfinite(phi_warp)
    if not np.any(mask):
        return [], {"dc": float(dc), "score_full": -float("inf"), "score_full_combo": -float("inf")}

    template, cnt = build_phase_template(phi_warp, y0, bins=512)
    template = smooth_circular(template, window=7)
    phi_grid = (2.0 * math.pi) * (np.arange(len(template), dtype=np.float64) / float(len(template)))
    best_h = select_optimal_harmonics_phase(phi_grid, template, max_harmonics=int(min(max_harmonics, 24)))

    mul = float(freq_mul)
    phi_m = ((phi_warp[mask] * mul) % (2.0 * math.pi)).astype(np.float64, copy=False)
    y_m = y0[mask].astype(np.float64, copy=False)
    t_m = t_sec[mask].astype(np.float64, copy=False)
    seg = np.searchsorted(peaks_sec, t_m, side="right") - 1
    seg = np.clip(seg, 0, max(0, len(peaks_sec) - 2))

    deltas = (2.0 * math.pi) * (np.arange(24, dtype=np.float64) / 24.0)
    candidates = [
        {"alpha": 0.0, "robust": False},
        {"alpha": 0.001, "robust": False},
        {"alpha": 0.01, "robust": False},
        {"alpha": 0.05, "robust": False},
        {"alpha": 0.01, "robust": True},
    ]

    best = None
    best_coeffs: list[dict] = []
    best_gain = None
    best_delta = 0.0
    for delta in deltas:
        phi_s = (phi_m + float(delta)) % (2.0 * math.pi)
        for c in candidates:
            base, coeffs = fit_fourier_phase(phi_s, y_m, best_h, c["alpha"], c["robust"])
            score_warp = calculate_score(y_m, base)

            g = np.zeros(max(1, len(peaks_sec) - 1), dtype=np.float64)
            d_step = np.zeros_like(g, dtype=np.float64)
            recon_gain = np.zeros_like(y_m, dtype=np.float64)
            delta_steps = (2.0 * math.pi) * (np.arange(17, dtype=np.float64) / 17.0) - math.pi
            delta_steps = delta_steps * (1.0 / 6.0)
            for j in range(len(g)):
                mj = seg == j
                if not np.any(mj):
                    continue
                phi_j = phi_s[mj]
                y_j = y_m[mj]
                best_s = -float("inf")
                best_gj = 0.0
                best_dj = 0.0
                best_recon_j = None
                for dj in delta_steps:
                    base_j = synth_from_coeffs((phi_j + float(dj)) % (2.0 * math.pi), coeffs)
                    denom = float(np.dot(base_j, base_j)) + 1e-6
                    num = float(np.dot(base_j, y_j))
                    gj = num / denom
                    if gj > 3.0:
                        gj = 3.0
                    elif gj < -3.0:
                        gj = -3.0
                    recon_j = base_j * gj
                    sc = calculate_score(y_j, recon_j)
                    if sc > best_s + 1e-9:
                        best_s = sc
                        best_gj = gj
                        best_dj = float(dj)
                        best_recon_j = recon_j
                g[j] = float(best_gj)
                d_step[j] = float(best_dj)
                if best_recon_j is not None:
                    recon_gain[mj] = best_recon_j
            score_warp_gain = calculate_score(y_m, recon_gain)

            cand = {
                "model": "warp_phase",
                "harmonics": int(best_h),
                "alpha": float(c["alpha"]),
                "robust": bool(c["robust"]),
                "dc": float(dc),
                "template_coverage": float(np.mean(cnt > 0)) if len(cnt) else 0.0,
                "score_warp": float(score_warp),
                "score_warp_gain": float(score_warp_gain),
                "score_full": float(score_warp_gain),
                "score_full_lp": float(score_warp_gain),
                "score_full_hp": 0.0,
                "score_full_combo": float(score_warp_gain),
                "stepDeltaMaxAbs": float(np.max(np.abs(d_step))) if len(d_step) else 0.0,
            }
            if best is None or cand["score_full_combo"] > best["score_full_combo"] + 1e-6:
                best = cand
                best_coeffs = coeffs
                best_gain = g
                best_delta = float(delta)
                best["stepDeltas"] = [float(v) for v in d_step.tolist()]

    if best is None:
        return [], {"model": "warp_phase", "dc": float(dc), "score_full": -float("inf"), "score_full_combo": -float("inf")}
    if best_gain is not None:
        best["segmentGains"] = [float(v) for v in best_gain.tolist()]
    best["delta"] = float(best_delta)
    return best_coeffs, best

def fit_axis_linear_discrete(
    t_sec: np.ndarray,
    y_raw: np.ndarray,
    freq: float,
    fs: float,
    max_harmonics: int,
    peaks_sec: np.ndarray,
    axis_name: str,
) -> tuple[list[dict], list[dict], dict]:
    y0, dc = robust_center(y_raw.astype(np.float64, copy=False))
    y0 = detrend_linear(t_sec, y0)
    y0 = remove_drift_ma(y0, fs, freq)
    if ENABLE_KALMAN:
        s = robust_mad(y0)
        if s > 0:
            r = s * s
            y0 = kalman_1d(y0, q=0.01 * r, r=r)
    cutoff_lp = float(min(8.0, 0.25 * fs))
    hf = highpass_ma(y0, fs, cutoff_hz=cutoff_lp)
    hf_ratio = float(np.percentile(np.abs(hf), 99) / (np.percentile(np.abs(y0), 90) + EPS))
    try_pulse = axis_name.upper() == "Z" or hf_ratio >= 0.18

    phi_warp = phase_from_peaks(t_sec, peaks_sec)
    template, _ = build_phase_template(phi_warp, y0, bins=512)
    phi_grid = (2.0 * math.pi) * (np.arange(len(template), dtype=np.float64) / float(len(template)))
    mu_sets = candidate_pulse_mu_sets(phi_grid, template) if try_pulse else []
    idx_train, idx_test = time_split_indices(len(y0))
    t_train, y_train = t_sec[idx_train], y0[idx_train]
    t_test, y_test = t_sec[idx_test], y0[idx_test]
    mul_candidates = [1.0, 0.5, 2.0]
    best_global = None
    best_coeffs: list[dict] = []
    best_pulses: list[dict] = []

    for mul in mul_candidates:
        freq_use = float(freq * mul)
        coeffs_time, meta_time = fit_axis_with_search(
            t_sec,
            y_raw,
            freq_use,
            fs,
            max_harmonics,
            is_gravity=False,
            enable_detrend=True,
        )
        phi_full = (2.0 * math.pi * freq_use) * t_sec
        recon_base = synth_from_coeffs(phi_full, coeffs_time)
        base_full = calculate_score(y0, recon_base)
        base_full_lp = calculate_score_lowpass(y0, recon_base, fs, cutoff_hz=cutoff_lp)
        base_full_hp = calculate_score_highpass(y0, recon_base, fs, cutoff_hz=cutoff_lp)
        base_combined = float(base_full_lp + 0.35 * base_full_hp)
        best = {
            "model": "fourier",
            "freqMul": float(mul),
            **meta_time,
            "dc": float(dc),
            "score_full": float(base_full),
            "score_full_lp": float(base_full_lp),
            "score_full_hp": float(base_full_hp),
            "score_full_combo": float(base_combined),
        }

        best_local = best
        coeffs_local = coeffs_time
        pulses_local: list[dict] = []

        if len(peaks_sec) >= 2 and mu_sets:
            h1 = clamp_harmonics(freq_use, fs, int(min(meta_time["harmonics"], 16)))
            h2 = clamp_harmonics(freq_use, fs, int(min(meta_time["harmonics"], 12)))
            harm_candidates = sorted(set([int(h1), int(h2)]))
            candidates = [
                {"alpha": 0.0, "robust": False, "sigma": 0.20},
                {"alpha": 0.01, "robust": False, "sigma": 0.30},
                {"alpha": 0.05, "robust": False, "sigma": 0.40},
                {"alpha": 0.01, "robust": True, "sigma": 0.30},
                {"alpha": 0.05, "robust": True, "sigma": 0.50},
                {"alpha": 0.10, "robust": True, "sigma": 0.70},
            ]

            best_p = None
            for pulse_mus in mu_sets:
                for harmonics in harm_candidates:
                    harmonics_use = clamp_harmonics(freq_use, fs, int(harmonics))
                    for c in candidates:
                        x_tr, _ = solve_fourier_pulses(
                            t_train,
                            y_train,
                            freq_use,
                            harmonics_use,
                            fs,
                            c["alpha"],
                            c["robust"],
                            pulse_mus,
                            c["sigma"],
                        )
                        recon_te, _, _ = reconstruct_fourier_pulses(
                            t_test, freq_use, harmonics_use, pulse_mus, c["sigma"], x_tr
                        )
                        score_te_lp = (
                            calculate_score_lowpass(y_test, recon_te, fs, cutoff_hz=cutoff_lp) if len(t_test) else -float("inf")
                        )
                        score_te_hp = (
                            calculate_score_highpass(y_test, recon_te, fs, cutoff_hz=cutoff_lp) if len(t_test) else -float("inf")
                        )
                        score_te_combo = float(score_te_lp + 0.35 * score_te_hp)
                        cand = {
                            "model": "fourier+pulse",
                            "freqMul": float(mul),
                            "harmonics": int(harmonics_use),
                            "alpha": float(c["alpha"]),
                            "robust": bool(c["robust"]),
                            "pulseSigmaPhi": float(c["sigma"]),
                            "pulseCount": int(len(pulse_mus)),
                            "pulseMus": [float(m) for m in pulse_mus],
                            "dc": float(dc),
                            "score_test_lp": float(score_te_lp),
                            "score_test_hp": float(score_te_hp),
                            "score_test_combo": float(score_te_combo),
                        }
                        if best_p is None or cand["score_test_combo"] > best_p["score_test_combo"] + 1e-6:
                            best_p = cand

            if best_p is not None:
                harmonics_use = clamp_harmonics(freq_use, fs, int(best_p["harmonics"]))
                x_full, cond_full = solve_fourier_pulses(
                    t_sec,
                    y0,
                    freq_use,
                    harmonics_use,
                    fs,
                    best_p["alpha"],
                    best_p["robust"],
                    best_p["pulseMus"],
                    best_p["pulseSigmaPhi"],
                )
                recon_full, coeffs_full, pulses_full = reconstruct_fourier_pulses(
                    t_sec,
                    freq_use,
                    harmonics_use,
                    best_p["pulseMus"],
                    best_p["pulseSigmaPhi"],
                    x_full,
                )
                score_full = calculate_score(y0, recon_full)
                score_full_lp = calculate_score_lowpass(y0, recon_full, fs, cutoff_hz=cutoff_lp)
                score_full_hp = calculate_score_highpass(y0, recon_full, fs, cutoff_hz=cutoff_lp)
                score_full_combo = float(score_full_lp + 0.35 * score_full_hp)
                best_p.update(
                    {
                        "score_full": float(score_full),
                        "score_full_lp": float(score_full_lp),
                        "score_full_hp": float(score_full_hp),
                        "score_full_combo": float(score_full_combo),
                        "cond_full": float(cond_full),
                    }
                )

                if best_p["score_full_combo"] >= best["score_full_combo"] + 0.2:
                    best_local = best_p
                    coeffs_local = coeffs_full
                    pulses_local = pulses_full

        if best_global is None or best_local.get("score_full_combo", -float("inf")) > best_global.get("score_full_combo", -float("inf")) + 1e-6:
            best_global = best_local
            best_coeffs = coeffs_local
            best_pulses = pulses_local

    if len(peaks_sec) >= 2:
        mul_best = float(best_global.get("freqMul", 1.0)) if best_global is not None else 1.0
        coeffs_warp, meta_warp = fit_axis_warp_phase(
            t_sec,
            y_raw,
            peaks_sec,
            freq,
            fs,
            max_harmonics,
            enable_detrend=True,
            freq_mul=mul_best,
        )
        if meta_warp.get("score_full_combo", -float("inf")) > (best_global.get("score_full_combo", -float("inf")) if best_global is not None else -float("inf")) + 0.2:
            best_global = {**meta_warp, "freqMul": mul_best}
            best_coeffs = coeffs_warp
            best_pulses = []
        elif best_global is not None and best_global.get("model", "").startswith("fourier"):
            step_meta = score_step_warp(t_sec, y0, peaks_sec, best_coeffs, best_pulses, mul_best)
            if step_meta.get("score_full_combo", -float("inf")) > best_global.get("score_full_combo", -float("inf")) + 0.2:
                best_global = {**best_global, **step_meta, "model": "fourier+stepwarp"}

    return best_coeffs, best_pulses, best_global

def fit_axis_gyro_discrete(
    t_sec: np.ndarray,
    y_raw: np.ndarray,
    freq: float,
    fs: float,
    max_harmonics: int,
    peaks_sec: np.ndarray,
    axis_name: str,
) -> tuple[list[dict], list[dict], dict]:
    y0, dc = robust_center(y_raw.astype(np.float64, copy=False))
    y0 = detrend_linear(t_sec, y0)
    y0 = remove_drift_ma(y0, fs, freq)
    if ENABLE_KALMAN:
        s = robust_mad(y0)
        if s > 0:
            r = s * s
            y0 = kalman_1d(y0, q=0.01 * r, r=r)
    cutoff_lp = float(min(10.0, 0.25 * fs))

    if len(peaks_sec) < 2:
        coeffs_time, meta_time = fit_axis_with_search(
            t_sec,
            y_raw,
            freq,
            fs,
            max_harmonics,
            is_gravity=False,
            enable_detrend=True,
        )
        return coeffs_time, [], {"model": "fourier", "freqMul": 1.0, **meta_time}

    hf = highpass_ma(y0, fs, cutoff_hz=cutoff_lp)
    hf_ratio = float(np.percentile(np.abs(hf), 99) / (np.percentile(np.abs(y0), 90) + EPS))
    try_pulse = axis_name.upper() == "Y" or hf_ratio >= 0.14

    phi_warp = phase_from_peaks(t_sec, peaks_sec)
    template, _ = build_phase_template(phi_warp, y0, bins=512)
    phi_grid = (2.0 * math.pi) * (np.arange(len(template), dtype=np.float64) / float(len(template)))
    mu_sets = candidate_pulse_mu_sets(phi_grid, template) if try_pulse else []

    idx_train, idx_test = time_split_indices(len(y0))
    t_train, y_train = t_sec[idx_train], y0[idx_train]
    t_test, y_test = t_sec[idx_test], y0[idx_test]

    mul_candidates = [1.0, 0.5, 2.0]
    if axis_name.upper() == "Y":
        mul_candidates = [0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 1.0, 1.25, 1.5, 2.0]

    best_global = None
    best_coeffs: list[dict] = []
    best_pulses: list[dict] = []

    for mul in mul_candidates:
        freq_use = float(freq * mul)
        coeffs_time, meta_time = fit_axis_with_search(
            t_sec,
            y_raw,
            freq_use,
            fs,
            max_harmonics,
            is_gravity=False,
            enable_detrend=True,
        )
        best = {"model": "fourier", "freqMul": float(mul), **meta_time}

        phi_full = (2.0 * math.pi * freq_use) * t_sec
        recon_base = synth_from_coeffs(phi_full, coeffs_time)
        base_full_lp = calculate_score_lowpass(y0, recon_base, fs, cutoff_hz=cutoff_lp)
        base_full_hp = calculate_score_highpass(y0, recon_base, fs, cutoff_hz=cutoff_lp)
        base_full_full = calculate_score(y0, recon_base)
        base_combined = float(base_full_lp + 0.25 * base_full_hp + 0.15 * base_full_full)
        best["score_full_lp"] = float(base_full_lp)
        best["score_full"] = float(base_full_full)
        best["score_full_hp"] = float(base_full_hp)
        best["score_full_full"] = float(base_full_full)
        best["score_full_combo"] = float(base_combined)

        best_local = best
        coeffs_local = coeffs_time
        pulses_local: list[dict] = []

        if mu_sets:
            h1 = clamp_harmonics(freq_use, fs, int(min(meta_time["harmonics"], 18)))
            h2 = clamp_harmonics(freq_use, fs, int(min(meta_time["harmonics"], 14)))
            harm_candidates = sorted(set([int(h1), int(h2)]))
            candidates = [
                {"alpha": 0.0, "robust": False, "sigma": 0.20},
                {"alpha": 0.01, "robust": False, "sigma": 0.30},
                {"alpha": 0.05, "robust": False, "sigma": 0.40},
                {"alpha": 0.01, "robust": True, "sigma": 0.30},
                {"alpha": 0.05, "robust": True, "sigma": 0.50},
                {"alpha": 0.10, "robust": True, "sigma": 0.70},
            ]

            best_p = None
            for pulse_mus in mu_sets:
                for harmonics in harm_candidates:
                    harmonics_use = clamp_harmonics(freq_use, fs, int(harmonics))
                    for c in candidates:
                        x_tr, _ = solve_fourier_pulses(
                            t_train,
                            y_train,
                            freq_use,
                            harmonics_use,
                            fs,
                            c["alpha"],
                            c["robust"],
                            pulse_mus,
                            c["sigma"],
                        )
                        recon_te, _, _ = reconstruct_fourier_pulses(
                            t_test, freq_use, harmonics_use, pulse_mus, c["sigma"], x_tr
                        )
                        score_te_full = calculate_score(y_test, recon_te) if len(t_test) else -float("inf")
                        score_te_lp = (
                            calculate_score_lowpass(y_test, recon_te, fs, cutoff_hz=cutoff_lp)
                            if len(t_test)
                            else -float("inf")
                        )
                        score_te_hp = (
                            calculate_score_highpass(y_test, recon_te, fs, cutoff_hz=cutoff_lp)
                            if len(t_test)
                            else -float("inf")
                        )
                        score_te_combo = float(score_te_lp + 0.25 * score_te_hp + 0.15 * score_te_full)
                        cand = {
                            "model": "fourier+pulse",
                            "freqMul": float(mul),
                            "harmonics": int(harmonics_use),
                            "alpha": float(c["alpha"]),
                            "robust": bool(c["robust"]),
                            "pulseSigmaPhi": float(c["sigma"]),
                            "pulseCount": int(len(pulse_mus)),
                            "pulseMus": [float(m) for m in pulse_mus],
                            "dc": float(dc),
                            "score_test_full": float(score_te_full),
                            "score_test_lp": float(score_te_lp),
                            "score_test_hp": float(score_te_hp),
                            "score_test_combo": float(score_te_combo),
                        }
                        if best_p is None or cand["score_test_combo"] > best_p["score_test_combo"] + 1e-6:
                            best_p = cand

            if best_p is not None:
                harmonics_use = clamp_harmonics(freq_use, fs, int(best_p["harmonics"]))
                x_full, cond_full = solve_fourier_pulses(
                    t_sec,
                    y0,
                    freq_use,
                    harmonics_use,
                    fs,
                    best_p["alpha"],
                    best_p["robust"],
                    best_p["pulseMus"],
                    best_p["pulseSigmaPhi"],
                )
                recon_full, coeffs_full, pulses_full = reconstruct_fourier_pulses(
                    t_sec,
                    freq_use,
                    harmonics_use,
                    best_p["pulseMus"],
                    best_p["pulseSigmaPhi"],
                    x_full,
                )
                score_full = calculate_score(y0, recon_full)
                score_full_lp = calculate_score_lowpass(y0, recon_full, fs, cutoff_hz=cutoff_lp)
                score_full_hp = calculate_score_highpass(y0, recon_full, fs, cutoff_hz=cutoff_lp)
                score_full_combo = float(score_full_lp + 0.25 * score_full_hp + 0.15 * score_full)
                best_p.update(
                    {
                        "score_full": float(score_full),
                        "score_full_lp": float(score_full_lp),
                        "score_full_hp": float(score_full_hp),
                        "score_full_full": float(score_full),
                        "score_full_combo": float(score_full_combo),
                        "cond_full": float(cond_full),
                    }
                )

                need = 0.05 if axis_name.upper() == "Y" else 0.2
                if best_p["score_full_combo"] >= best["score_full_combo"] + need:
                    best_local = best_p
                    coeffs_local = coeffs_full
                    pulses_local = pulses_full

        if best_global is None or best_local.get("score_full_combo", -float("inf")) > best_global.get("score_full_combo", -float("inf")) + 1e-6:
            best_global = best_local
            best_coeffs = coeffs_local
            best_pulses = pulses_local

    mul_best = float(best_global.get("freqMul", 1.0)) if best_global is not None else 1.0
    coeffs_warp, meta_warp = fit_axis_warp_phase(
        t_sec,
        y_raw,
        peaks_sec,
        freq,
        fs,
        max_harmonics,
        enable_detrend=True,
        freq_mul=mul_best,
    )
    if meta_warp.get("score_full_combo", -float("inf")) > (best_global.get("score_full_combo", -float("inf")) if best_global is not None else -float("inf")) + 0.2:
        best_global = {**meta_warp, "freqMul": mul_best}
        best_coeffs = coeffs_warp
        best_pulses = []
    elif best_global is not None and best_global.get("model", "").startswith("fourier"):
        step_meta = score_step_warp(t_sec, y0, peaks_sec, best_coeffs, best_pulses, mul_best)
        if step_meta.get("score_full_combo", -float("inf")) > best_global.get("score_full_combo", -float("inf")) + 0.2:
            best_global = {**best_global, **step_meta, "model": "fourier+stepwarp"}

    return best_coeffs, best_pulses, best_global

def fit_axis_gravity_discrete(
    t_sec: np.ndarray,
    y_raw: np.ndarray,
    freq: float,
    fs: float,
    max_harmonics: int,
) -> tuple[list[dict], list[dict], dict]:
    mul_candidates = [1.0, 0.5, 2.0]
    best_global = None
    best_coeffs: list[dict] = []
    for mul in mul_candidates:
        freq_use = float(freq * mul)
        coeffs_time, meta_time = fit_axis_with_search(
            t_sec,
            y_raw,
            freq_use,
            fs,
            max_harmonics,
            is_gravity=True,
            enable_detrend=True,
        )
        best = {"model": "fourier", "freqMul": float(mul), **meta_time}
        best["score_full_hp"] = 0.0
        best["score_full_combo"] = float(best.get("score_full_lp", 0.0))
        if best_global is None or best["score_full_combo"] > best_global.get("score_full_combo", -float("inf")) + 1e-6:
            best_global = best
            best_coeffs = coeffs_time
    return best_coeffs, [], best_global

def synth_mock_axis(
    t_sec: np.ndarray,
    freq_hz: float,
    freq_mul: float,
    flat_coeffs: list[float] | np.ndarray,
    flat_pulses: list[float] | np.ndarray,
) -> np.ndarray:
    omega = (2.0 * math.pi) * float(freq_hz)
    axis_phase = (omega * t_sec) * float(freq_mul)
    out = np.zeros_like(t_sec, dtype=np.float64)
    if flat_coeffs is not None and len(flat_coeffs) >= 2:
        n = int(len(flat_coeffs) // 2)
        for k in range(1, n + 1):
            mag = float(flat_coeffs[2 * (k - 1)])
            ph = float(flat_coeffs[2 * (k - 1) + 1])
            out += mag * np.sin(k * axis_phase + ph)
    if flat_pulses is not None and len(flat_pulses) >= 3:
        m = int(len(flat_pulses) // 3)
        for j in range(m):
            mu = float(flat_pulses[3 * j])
            sigma = float(flat_pulses[3 * j + 1])
            amp = float(flat_pulses[3 * j + 2])
            if sigma <= 0:
                continue
            d = wrap_angle_np(axis_phase - mu)
            out += amp * np.exp(-0.5 * (d / sigma) ** 2)
    return out

def synth_mock_signals(
    t_sec: np.ndarray,
    gait_params: dict,
    sensor: str,
) -> np.ndarray:
    freq = float(gait_params.get("frequency", 0.0))
    if sensor == "Linear":
        fourier = gait_params.get("fourierAccel", [[], [], []])
        pulses = gait_params.get("pulseAccel", [[], [], []])
        freq_mul = gait_params.get("freqMulAccel", [1.0, 1.0, 1.0])
        dc = gait_params.get("dcAccel", [0.0, 0.0, 0.0])
    elif sensor == "Gyro":
        fourier = gait_params.get("fourierGyro", [[], [], []])
        pulses = gait_params.get("pulseGyro", [[], [], []])
        freq_mul = gait_params.get("freqMulGyro", [1.0, 1.0, 1.0])
        dc = gait_params.get("dcGyro", [0.0, 0.0, 0.0])
    else:
        fourier = gait_params.get("fourierGravity", [[], [], []])
        pulses = gait_params.get("pulseGravity", [[], [], []])
        freq_mul = gait_params.get("freqMulGravity", [1.0, 1.0, 1.0])
        dc = gait_params.get("gravity", [0.0, -9.81, 0.0])

    out = np.zeros((len(t_sec), 3), dtype=np.float64)
    for i in range(3):
        coeffs_i = fourier[i] if i < len(fourier) else []
        pulses_i = pulses[i] if i < len(pulses) else []
        mul_i = float(freq_mul[i]) if i < len(freq_mul) else 1.0
        out[:, i] = synth_mock_axis(t_sec, freq, mul_i, coeffs_i, pulses_i) + float(dc[i])
    return out
