import matplotlib.pyplot as plt
import numpy as np
from src.core.fourier import synth_mock_signals
from src.utils.time_utils import to_seconds

def plot_results(
    linear_data: dict,
    gyro_data: dict | None,
    gravity_data: dict | None,
    gait_params: dict,
    out_path: str | None = None,
):
    if linear_data is None:
        return

    # Prepare data for plotting
    t_lin = to_seconds(linear_data["t"])
    t_gyro = to_seconds(gyro_data["t"]) if gyro_data else np.array([])
    t_grav = to_seconds(gravity_data["t"]) if gravity_data else np.array([])

    # Synthesize reconstruction
    recon_lin = synth_mock_signals(t_lin, gait_params, "Linear")
    recon_gyro = synth_mock_signals(t_gyro, gait_params, "Gyro") if len(t_gyro) else None
    recon_grav = synth_mock_signals(t_grav, gait_params, "Gravity") if len(t_grav) else None

    fig, axes = plt.subplots(3, 3, figsize=(18, 12), sharex="col")
    
    # Linear
    for i, axis in enumerate(["x", "y", "z"]):
        ax = axes[0, i]
        ax.plot(t_lin, linear_data[axis], label="Raw", alpha=0.5, color="gray")
        ax.plot(t_lin, recon_lin[:, i], label="Fit", color="red", linestyle="--")
        ax.set_title(f"Linear Accel {axis.upper()}")
        ax.grid(True)
        if i == 0:
            ax.legend()

    # Gyro
    if gyro_data and recon_gyro is not None:
        for i, axis in enumerate(["x", "y", "z"]):
            ax = axes[1, i]
            ax.plot(t_gyro, gyro_data[axis], label="Raw", alpha=0.5, color="gray")
            ax.plot(t_gyro, recon_gyro[:, i], label="Fit", color="blue", linestyle="--")
            ax.set_title(f"Gyro {axis.upper()}")
            ax.grid(True)
    else:
        for i in range(3):
            axes[1, i].text(0.5, 0.5, "No Gyro Data", ha="center", va="center")

    # Gravity
    if gravity_data and recon_grav is not None:
        for i, axis in enumerate(["x", "y", "z"]):
            ax = axes[2, i]
            ax.plot(t_grav, gravity_data[axis], label="Raw", alpha=0.5, color="gray")
            ax.plot(t_grav, recon_grav[:, i], label="Fit", color="green", linestyle="--")
            ax.set_title(f"Gravity {axis.upper()}")
            ax.grid(True)
    else:
        for i in range(3):
            axes[2, i].text(0.5, 0.5, "No Gravity Data", ha="center", va="center")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.close(fig)
