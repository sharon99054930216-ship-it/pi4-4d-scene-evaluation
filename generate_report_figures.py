import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

SCENES = ["cycling", "kart", "quickstart"]
COLORS = {"cycling": "#1f77b4", "kart": "#ff7f0e", "quickstart": "#2ca02c"}


def load_scene_csv(scene_name: str):
    csv_path = Path(f"trajectory_metrics_{scene_name}.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run export_trajectory_csv.py first.")

    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "frame_idx": int(r["frame_idx"]),
                "mx": float(r["metric_x"]),
                "my": float(r["metric_y"]),
                "mz": float(r["metric_z"]),
                "step_m": float(r["step_metric"]),
                "cum_m": float(r["cum_metric"]),
            })
    return rows


def plot_trajectory_and_cumulative():
    fig = plt.figure(figsize=(12, 4.8), dpi=300)

    # Left subplot: 3D metric camera trajectories (centered at frame 0 for fair shape comparison)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    for s in SCENES:
        rows = load_scene_csv(s)
        pts = np.array([[r["mx"], r["my"], r["mz"]] for r in rows], dtype=np.float64)
        pts_rel = pts - pts[0]
        ax3d.plot(pts_rel[:, 0], pts_rel[:, 1], pts_rel[:, 2], label=s, color=COLORS[s], linewidth=1.8)
        ax3d.scatter(pts_rel[0, 0], pts_rel[0, 1], pts_rel[0, 2], color=COLORS[s], marker="o", s=24)
        ax3d.scatter(pts_rel[-1, 0], pts_rel[-1, 1], pts_rel[-1, 2], color=COLORS[s], marker="^", s=30)

    ax3d.set_title("Relative 3D Camera Trajectories (Metric)")
    ax3d.set_xlabel("dX (m)")
    ax3d.set_ylabel("dY (m)")
    ax3d.set_zlabel("dZ (m)")
    ax3d.legend(loc="best", fontsize=8.5)

    # Right subplot: Cumulative metric trajectory length over frames
    ax2d = fig.add_subplot(1, 2, 2)
    for s in SCENES:
        rows = load_scene_csv(s)
        frames = [r["frame_idx"] for r in rows]
        cum_m = [r["cum_m"] for r in rows]
        ax2d.plot(frames, cum_m, label=f"{s} ({cum_m[-1]:.1f} m)", color=COLORS[s], linewidth=2.0)

    ax2d.set_title("Cumulative Metric Path Length Across Frames")
    ax2d.set_xlabel("Frame Index")
    ax2d.set_ylabel("Cumulative Distance (m)")
    ax2d.grid(True, linestyle="--", alpha=0.4)
    ax2d.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out_file = Path("fig_trajectory_3d_and_cum.png")
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_file.resolve()}")


def plot_step_dynamics_and_jumps():
    outliers_path = Path("step_outliers_report.json")
    jump_map = {}
    if outliers_path.exists():
        for item in json.loads(outliers_path.read_text(encoding="utf-8")):
            jump_map[item["scene"]] = [j["to_frame"] for j in item.get("jumps", [])]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

    # Left: Per-step metric displacement (steps 1..N-1)
    ax_step = axes[0]
    for s in SCENES:
        rows = load_scene_csv(s)
        steps = [r["step_m"] for r in rows[1:]]
        f_idx = [r["frame_idx"] for r in rows[1:]]
        ax_step.plot(f_idx, steps, label=s, color=COLORS[s], linewidth=1.5, alpha=0.9)
        if s in jump_map and jump_map[s]:
            j_frames = [jf for jf in jump_map[s] if jf < len(rows)]
            j_vals = [rows[jf]["step_m"] for jf in j_frames]
            ax_step.scatter(j_frames, j_vals, color="red", marker="x", s=28, zorder=5,
                            label=f"{s} jumps (>2.5x mean)" if s == "quickstart" else None)

    ax_step.set_title("Per-Step Metric Displacement Across Frames")
    ax_step.set_xlabel("Frame Index")
    ax_step.set_ylabel("Step Displacement (m)")
    ax_step.grid(True, linestyle="--", alpha=0.4)
    ax_step.legend(loc="best", fontsize=8.5)

    # Right: Mean vs. Max step comparison bar chart
    ax_bar = axes[1]
    x = np.arange(len(SCENES))
    width = 0.35
    means = []
    maxs = []
    for s in SCENES:
        rows = load_scene_csv(s)
        st = np.array([r["step_m"] for r in rows[1:]], dtype=np.float64)
        means.append(float(np.mean(st)))
        maxs.append(float(np.max(st)))

    rects1 = ax_bar.bar(x - width / 2, means, width, label="Mean Step (m)", color="#4C72B0")
    rects2 = ax_bar.bar(x + width / 2, maxs, width, label="Max Step (m)", color="#DD8452")
    ax_bar.set_title("Mean vs. Maximum Per-Step Displacement")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(SCENES)
    ax_bar.set_ylabel("Displacement (m)")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_bar.legend(loc="best", fontsize=8.5)

    for rect in rects1:
        h = rect.get_height()
        ax_bar.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    for rect in rects2:
        h = rect.get_height()
        ax_bar.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    out_file = Path("fig_step_dynamics.png")
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_file.resolve()}")


def main():
    plot_trajectory_and_cumulative()
    plot_step_dynamics_and_jumps()


if __name__ == "__main__":
    main()
