import os
import numpy as np
import matplotlib.pyplot as plt

from src.core.simulator import GaitModelParams


def plot_simulation_comparison(
    t_lin: np.ndarray,
    linear_real: dict,
    t_gyro: np.ndarray,
    gyro_real: dict | None,
    t_grav: np.ndarray,
    gravity_real: dict | None,
    sim_linear: np.ndarray,
    sim_gyro: np.ndarray | None,
    sim_gravity: np.ndarray | None,
    out_path: str,
    params: GaitModelParams,
    metrics: dict,
):
    fig, axes = plt.subplots(3, 3, figsize=(18, 12), sharex="col")

    for i, axis in enumerate(["x", "y", "z"]):
        ax = axes[0, i]
        ax.plot(t_lin, linear_real[axis], label="Real", alpha=0.5, color="gray", linewidth=1)
        ax.plot(t_lin, sim_linear[:, i], label="Simulated", color="#d62728", alpha=0.8, linewidth=1)
        ax.set_title(f"Linear Accel {axis.upper()}")
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()

    if gyro_real is not None and sim_gyro is not None and len(t_gyro):
        for i, axis in enumerate(["x", "y", "z"]):
            ax = axes[1, i]
            ax.plot(t_gyro, gyro_real[axis], label="Real", alpha=0.5, color="gray", linewidth=1)
            ax.plot(t_gyro, sim_gyro[:, i], label="Simulated", color="#1f77b4", alpha=0.8, linewidth=1)
            ax.set_title(f"Gyro {axis.upper()}")
            ax.grid(True, alpha=0.3)
    else:
        for i in range(3):
            axes[1, i].text(0.5, 0.5, "No Real Gyro Data", ha="center")

    if gravity_real is not None and sim_gravity is not None and len(t_grav):
        for i, axis in enumerate(["x", "y", "z"]):
            ax = axes[2, i]
            ax.plot(t_grav, gravity_real[axis], label="Real", alpha=0.5, color="gray", linewidth=1)
            ax.plot(t_grav, sim_gravity[:, i], label="Simulated", color="#2ca02c", alpha=0.8, linewidth=1)
            ax.set_title(f"Gravity {axis.upper()}")
            ax.grid(True, alpha=0.3)
            real_mean = float(np.mean(gravity_real[axis]))
            sim_mean = float(np.mean(sim_gravity[:, i]))
            ax.text(
                0.05,
                0.9,
                f"μ_real={real_mean:.2f}\nμ_sim={sim_mean:.2f}",
                transform=ax.transAxes,
                fontsize=8,
                bbox=dict(facecolor="white", alpha=0.7),
            )
    else:
        for i in range(3):
            axes[2, i].text(0.5, 0.5, "No Real Gravity Data", ha="center")

    fig.suptitle(
        f"humanize={params.humanize}, intensity={params.humanizeIntensity:.2f}, noiseSigma={params.noiseSigma:.4f}\n"
        f"linear rmse_norm={metrics['linear']['rmse_norm_mean']:.3f}, corr={metrics['linear']['corr_mean']:.3f}"
        + (f" | gyro rmse_norm={metrics['gyro']['rmse_norm_mean']:.3f}, corr={metrics['gyro']['corr_mean']:.3f}" if "gyro" in metrics else "")
        + (f" | gravity rmse_norm={metrics['gravity']['rmse_norm_mean']:.3f}, corr={metrics['gravity']['corr_mean']:.3f}" if "gravity" in metrics else ""),
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary_test_metrics(all_metrics: list[tuple[str, dict]], out_path: str):
    if not all_metrics:
        return
    names = [n for n, _ in all_metrics]
    x = np.arange(len(names), dtype=np.float64)

    def _series(sensor: str, key: str) -> np.ndarray:
        vals = []
        for _, m in all_metrics:
            if sensor in m:
                v = float(m[sensor].get(key, float("nan")))
            else:
                v = float("nan")
            vals.append(v)
        return np.array(vals, dtype=np.float64)

    rmse_lin = _series("linear", "rmse_norm_mean")
    corr_lin = _series("linear", "corr_mean")
    rmse_gyr = _series("gyro", "rmse_norm_mean")
    corr_gyr = _series("gyro", "corr_mean")
    rmse_grv = _series("gravity", "rmse_norm_mean")
    corr_grv = _series("gravity", "corr_mean")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax0, ax1 = axes[0], axes[1]

    ax0.plot(x, rmse_lin, marker="o", label="Linear")
    if np.any(np.isfinite(rmse_gyr)):
        ax0.plot(x, rmse_gyr, marker="o", label="Gyro")
    if np.any(np.isfinite(rmse_grv)):
        ax0.plot(x, rmse_grv, marker="o", label="Gravity")
    ax0.set_ylabel("RMSE_norm (lower better)")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    ax1.plot(x, corr_lin, marker="o", label="Linear")
    if np.any(np.isfinite(corr_gyr)):
        ax1.plot(x, corr_gyr, marker="o", label="Gyro")
    if np.any(np.isfinite(corr_grv)):
        ax1.plot(x, corr_grv, marker="o", label="Gravity")
    ax1.set_ylabel("Corr (higher better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=30, ha="right")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary_fit_metrics(rows: list[dict], out_path: str):
    if not rows:
        return
    names = [r["name"] for r in rows]
    x = np.arange(len(names), dtype=np.float64)
    freq = np.array([float(r.get("frequency_hz", float("nan"))) for r in rows], dtype=np.float64)
    s_lin = np.array([float(r.get("score_linear", float("nan"))) for r in rows], dtype=np.float64)
    s_gyr = np.array([float(r.get("score_gyro", float("nan"))) for r in rows], dtype=np.float64)
    s_grv = np.array([float(r.get("score_gravity", float("nan"))) for r in rows], dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax0, ax1 = axes[0], axes[1]

    ax0.plot(x, freq, marker="o", label="Frequency (Hz)")
    ax0.set_ylabel("Frequency (Hz)")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    ax1.plot(x, s_lin, marker="o", label="Linear score")
    if np.any(np.isfinite(s_gyr)):
        ax1.plot(x, s_gyr, marker="o", label="Gyro score")
    if np.any(np.isfinite(s_grv)):
        ax1.plot(x, s_grv, marker="o", label="Gravity score")
    ax1.set_ylabel("Fit score (higher better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=30, ha="right")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

