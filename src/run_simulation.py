import os
import sys
import json
import shutil
import numpy as np
from src.io.loader import load_data
from src.utils.time_utils import overlap_range_ns, crop_data_to_ns
from src.core.simulator import GaitSimulator, GaitModelParams
from src.utils.metrics_utils import summarize_xyz_metrics
from src.viz.simulation_plots import (
    plot_simulation_comparison,
    plot_summary_fit_metrics,
    plot_summary_test_metrics,
)
from src.main import run_analysis

def _to_seconds_from(t_ns: np.ndarray, t0_ns: int) -> np.ndarray:
    if len(t_ns) == 0:
        return np.array([], dtype=np.float64)
    return (t_ns.astype(np.float64) - float(t0_ns)) / 1e9

def _interp_xyz(t_src: np.ndarray, xyz_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    if len(t_src) == 0 or len(t_dst) == 0:
        return np.zeros((len(t_dst), 3), dtype=np.float64)
    out = np.zeros((len(t_dst), 3), dtype=np.float64)
    for i in range(3):
        out[:, i] = np.interp(t_dst, t_src, xyz_src[:, i])
    return out

def _simulate_on_timebase(params: GaitModelParams, t_base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    simulator = GaitSimulator(params)
    n = len(t_base)
    sim_accel = np.zeros((n, 3), dtype=np.float64)
    sim_gyro = np.zeros((n, 3), dtype=np.float64)
    sim_gravity = np.zeros((n, 3), dtype=np.float64)
    sim_linear = np.zeros((n, 3), dtype=np.float64)
    for i, t in enumerate(t_base):
        acc, gyr, grav, lin = simulator.get_motion_values(float(t))
        sim_accel[i] = acc
        sim_gyro[i] = gyr
        sim_gravity[i] = grav
        sim_linear[i] = lin
    return sim_accel, sim_gyro, sim_gravity, sim_linear

def run_simulation(
    base_dir,
    force_analysis=False,
    humanize: bool | None = None,
    intensity: float | None = None,
    noise_scale: float | None = None,
    seed: int | None = 0,
    save_plot: bool = True,
    analysis_plot: bool = False,
):
    if os.path.isdir(base_dir) and not os.path.exists(os.path.join(base_dir, "linear.csv")):
        return run_simulation_batch(
            base_dir,
            force_analysis=force_analysis,
            humanize=humanize,
            intensity=intensity,
            noise_scale=noise_scale,
            seed=seed,
            save_plot=save_plot,
            analysis_plot=analysis_plot,
        )

    json_path = os.path.join(base_dir, "gait_analysis.json")
    
    # Run analysis if needed
    if force_analysis or not os.path.exists(json_path):
        print("Running gait analysis first...")
        run_analysis(base_dir, do_plot=analysis_plot)
        
    if not os.path.exists(json_path):
        print("Error: Analysis failed or JSON not found.")
        return None

    # Load params
    with open(json_path, "r") as f:
        params_dict = json.load(f)
    
    params = GaitModelParams.from_json(params_dict)
    if humanize is not None:
        params.humanize = bool(humanize)
    if intensity is not None:
        params.humanizeIntensity = float(intensity)
    if noise_scale is not None:
        params.noiseSigma = float(params.noiseSigma) * float(noise_scale)
        if params.noiseSigmaAccel > 0:
            params.noiseSigmaAccel = float(params.noiseSigmaAccel) * float(noise_scale)
        if params.noiseSigmaGyro > 0:
            params.noiseSigmaGyro = float(params.noiseSigmaGyro) * float(noise_scale)
        if params.noiseSigmaGravity > 0:
            params.noiseSigmaGravity = float(params.noiseSigmaGravity) * float(noise_scale)
    params.seed = seed
    
    # Load original data for time reference and comparison
    print(f"Loading original data from {base_dir}...")
    linear_data = load_data(os.path.join(base_dir, "linear.csv"))
    gyro_data = load_data(os.path.join(base_dir, "gyro.csv"))
    gravity_data = load_data(os.path.join(base_dir, "gravity.csv"))
    
    if linear_data is None:
        print("Error: Could not load linear.csv")
        return None

    common_start, common_end = overlap_range_ns(linear_data, gyro_data, gravity_data)
    if common_start > 0 and common_end > common_start:
        linear_use = crop_data_to_ns(linear_data, common_start, common_end)
        gyro_use = crop_data_to_ns(gyro_data, common_start, common_end) if gyro_data is not None else None
        grav_use = crop_data_to_ns(gravity_data, common_start, common_end) if gravity_data is not None else None
        t0_ns = int(common_start)
    else:
        linear_use = linear_data
        gyro_use = gyro_data
        grav_use = gravity_data
        t0_ns = int(linear_data["t"][0]) if len(linear_data["t"]) else 0

    t_lin = _to_seconds_from(linear_use["t"], t0_ns)
    t_gyro = _to_seconds_from(gyro_use["t"], t0_ns) if gyro_use is not None else np.array([], dtype=np.float64)
    t_grav = _to_seconds_from(grav_use["t"], t0_ns) if grav_use is not None else np.array([], dtype=np.float64)

    print("Running simulation...")
    sim_accel, sim_gyro_base, sim_gravity_base, sim_linear_base = _simulate_on_timebase(params, t_lin)

    sim_gyro = _interp_xyz(t_lin, sim_gyro_base, t_gyro) if len(t_gyro) else None
    sim_gravity = _interp_xyz(t_lin, sim_gravity_base, t_grav) if len(t_grav) else None

    metrics = {
        "linear": summarize_xyz_metrics(
            np.stack([linear_use["x"], linear_use["y"], linear_use["z"]], axis=1),
            sim_linear_base,
        )
    }
    if gyro_use is not None and sim_gyro is not None and len(t_gyro):
        metrics["gyro"] = summarize_xyz_metrics(
            np.stack([gyro_use["x"], gyro_use["y"], gyro_use["z"]], axis=1),
            sim_gyro,
        )
    if grav_use is not None and sim_gravity is not None and len(t_grav):
        metrics["gravity"] = summarize_xyz_metrics(
            np.stack([grav_use["x"], grav_use["y"], grav_use["z"]], axis=1),
            sim_gravity,
        )

    print(
        f"Metrics: linear rmse_norm={metrics['linear']['rmse_norm_mean']:.3f}, corr={metrics['linear']['corr_mean']:.3f}"
        + (f"; gyro rmse_norm={metrics['gyro']['rmse_norm_mean']:.3f}, corr={metrics['gyro']['corr_mean']:.3f}" if "gyro" in metrics else "")
        + (f"; gravity rmse_norm={metrics['gravity']['rmse_norm_mean']:.3f}, corr={metrics['gravity']['corr_mean']:.3f}" if "gravity" in metrics else "")
    )

    if save_plot:
        print("Plotting results...")
        out_path = os.path.join(base_dir, "sim.png")
        plot_simulation_comparison(
            t_lin=t_lin,
            linear_real=linear_use,
            t_gyro=t_gyro,
            gyro_real=gyro_use,
            t_grav=t_grav,
            gravity_real=grav_use,
            sim_linear=sim_linear_base,
            sim_gyro=sim_gyro,
            sim_gravity=sim_gravity,
            out_path=out_path,
            params=params,
            metrics=metrics,
        )
        print(f"Comparison plot saved to {out_path}")

    return metrics

def _list_sessions(data_root: str) -> list[str]:
    out = []
    for name in sorted(os.listdir(data_root)):
        p = os.path.join(data_root, name)
        if not os.path.isdir(p):
            continue
        if os.path.exists(os.path.join(p, "linear.csv")):
            out.append(p)
    return out

def run_simulation_batch(
    data_root: str,
    force_analysis: bool = False,
    humanize: bool | None = None,
    intensity: float | None = None,
    noise_scale: float | None = None,
    seed: int | None = 0,
    save_plot: bool = True,
    analysis_plot: bool = False,
):
    sessions = _list_sessions(data_root)
    if not sessions:
        print(f"No sessions found under {data_root}")
        return None

    all_metrics = []
    for s in sessions:
        print(f"\n=== {os.path.basename(s)} ===")
        m = run_simulation(
            s,
            force_analysis=force_analysis,
            humanize=humanize,
            intensity=intensity,
            noise_scale=noise_scale,
            seed=seed,
            save_plot=save_plot,
            analysis_plot=analysis_plot,
        )
        if m is not None:
            all_metrics.append((os.path.basename(s), m))

    def _mean_of(key: str, sub: str) -> float:
        vals = []
        for _, m in all_metrics:
            if key in m and sub in m[key]:
                v = float(m[key][sub])
                if not np.isnan(v):
                    vals.append(v)
        return float(np.mean(vals)) if vals else float("nan")

    print("\n=== Summary (mean over sessions) ===")
    print(f"linear rmse_norm={_mean_of('linear','rmse_norm_mean'):.3f}, corr={_mean_of('linear','corr_mean'):.3f}")
    if any("gyro" in m for _, m in all_metrics):
        print(f"gyro   rmse_norm={_mean_of('gyro','rmse_norm_mean'):.3f}, corr={_mean_of('gyro','corr_mean'):.3f}")
    if any("gravity" in m for _, m in all_metrics):
        print(f"gravity rmse_norm={_mean_of('gravity','rmse_norm_mean'):.3f}, corr={_mean_of('gravity','corr_mean'):.3f}")

    if all_metrics:
        out_path = os.path.join(data_root, "test.png")
        plot_summary_test_metrics(all_metrics, out_path=out_path)
        print(f"Summary plot saved to {out_path}")

    return all_metrics


def _mean_score_list(v) -> float:
    if not isinstance(v, list) or not v:
        return float("nan")
    a = np.array([float(x) for x in v], dtype=np.float64)
    return float(np.nanmean(a)) if len(a) else float("nan")


def collect_fit_summary_rows(data_root: str, force_analysis: bool, analysis_plot: bool) -> list[dict]:
    sessions = _list_sessions(data_root)
    rows: list[dict] = []
    for s in sessions:
        json_path = os.path.join(s, "gait_analysis.json")
        if force_analysis or not os.path.exists(json_path):
            run_analysis(s, do_plot=analysis_plot)
        if not os.path.exists(json_path):
            continue
        with open(json_path, "r") as f:
            params = json.load(f)
        rows.append(
            {
                "name": os.path.basename(s),
                "frequency_hz": float(params.get("frequency", float("nan"))),
                "score_linear": _mean_score_list(params.get("scoreAccel")),
                "score_gyro": _mean_score_list(params.get("scoreGyro")),
                "score_gravity": _mean_score_list(params.get("scoreGravity")),
            }
        )
    return rows


def export_assets(data_root: str, assets_dir: str, force_analysis: bool, analysis_plot: bool):
    os.makedirs(assets_dir, exist_ok=True)
    sessions = _list_sessions(data_root)
    pick = None
    if sessions:
        pick = os.path.basename(sessions[min(2, len(sessions) - 1)])

    rows = collect_fit_summary_rows(data_root, force_analysis=force_analysis, analysis_plot=analysis_plot)
    summary_fit = os.path.join(assets_dir, "summary.png")
    plot_summary_fit_metrics(rows, out_path=summary_fit)

    summary_test_src = os.path.join(data_root, "test.png")
    if os.path.exists(summary_test_src):
        shutil.copyfile(summary_test_src, os.path.join(assets_dir, "test.png"))

    if pick:
        src_fit = os.path.join(data_root, pick, "fit.png")
        if force_analysis or (analysis_plot and not os.path.exists(src_fit)):
            run_analysis(os.path.join(data_root, pick), do_plot=analysis_plot)
        if os.path.exists(src_fit):
            shutil.copyfile(src_fit, os.path.join(assets_dir, "compare.png"))

        src_sim = os.path.join(data_root, pick, "sim.png")
        if os.path.exists(src_sim):
            shutil.copyfile(src_sim, os.path.join(assets_dir, "sim.png"))

if __name__ == "__main__":
    base_dir = "data"
    force_analysis = "--force-analysis" in sys.argv
    deterministic = "--deterministic" in sys.argv
    optimize = "--optimize" in sys.argv
    analysis_plot = "--analysis-plot" in sys.argv
    export = "--export-assets" in sys.argv
    intensity = None
    noise_scale = None
    seed = 0

    if "--intensity" in sys.argv:
        i = sys.argv.index("--intensity")
        if i + 1 < len(sys.argv):
            intensity = float(sys.argv[i + 1])
    if "--noise-scale" in sys.argv:
        i = sys.argv.index("--noise-scale")
        if i + 1 < len(sys.argv):
            noise_scale = float(sys.argv[i + 1])
    if "--seed" in sys.argv:
        i = sys.argv.index("--seed")
        if i + 1 < len(sys.argv):
            seed = int(sys.argv[i + 1])

    for a in sys.argv[1:]:
        if not a.startswith("--"):
            base_dir = a
            break

    humanize = None if not deterministic else False

    if optimize and os.path.isdir(base_dir) and not os.path.exists(os.path.join(base_dir, "linear.csv")):
        sessions = _list_sessions(base_dir)
        best = None
        rng = np.random.default_rng(0)
        for _ in range(40):
            cand_intensity = float(rng.uniform(0.0, 1.4))
            cand_noise = float(rng.uniform(0.6, 1.8))
            vals = []
            for s in sessions:
                m = run_simulation(
                    s,
                    force_analysis=force_analysis,
                    humanize=True,
                    intensity=cand_intensity,
                    noise_scale=cand_noise,
                    seed=seed,
                    save_plot=False,
                    analysis_plot=False,
                )
                if m is None:
                    continue
                score = float(m["linear"]["rmse_norm_mean"])
                if "gyro" in m:
                    score += 0.7 * float(m["gyro"]["rmse_norm_mean"])
                if "gravity" in m:
                    score += 0.3 * float(m["gravity"]["rmse_norm_mean"])
                if not np.isnan(score):
                    vals.append(score)
            if not vals:
                continue
            obj = float(np.mean(vals))
            if best is None or obj < best["obj"]:
                best = {"obj": obj, "intensity": cand_intensity, "noise_scale": cand_noise}
                print(f"best obj={best['obj']:.4f} intensity={best['intensity']:.3f} noise_scale={best['noise_scale']:.3f}")

        if best is not None:
            all_metrics = run_simulation_batch(
                base_dir,
                force_analysis=force_analysis,
                humanize=True,
                intensity=float(best["intensity"]),
                noise_scale=float(best["noise_scale"]),
                seed=seed,
                save_plot=True,
                analysis_plot=analysis_plot,
            )
            if export and os.path.isdir(base_dir):
                export_assets(
                    data_root=base_dir,
                    assets_dir=os.path.join(os.path.dirname(base_dir), "assets"),
                    force_analysis=force_analysis,
                    analysis_plot=True,
                )
    else:
        out = run_simulation(
            base_dir,
            force_analysis=force_analysis,
            humanize=humanize,
            intensity=intensity,
            noise_scale=noise_scale,
            seed=seed,
            save_plot=True,
            analysis_plot=analysis_plot,
        )
        if export and os.path.isdir(base_dir) and not os.path.exists(os.path.join(base_dir, "linear.csv")):
            export_assets(
                data_root=base_dir,
                assets_dir=os.path.join(os.path.dirname(base_dir), "assets"),
                force_analysis=force_analysis,
                analysis_plot=True,
            )
