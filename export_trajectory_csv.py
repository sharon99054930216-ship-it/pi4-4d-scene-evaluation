import csv
import json
from pathlib import Path
import numpy as np

OUTPUT_ROOT = Path("outputs")
SCENES = ["cycling", "kart", "quickstart"]


def export_scene_csv(scene_name: str):
    scene_path = OUTPUT_ROOT / scene_name / "scene.json"
    meta = json.loads(scene_path.read_text(encoding="utf-8"))
    scale = float(meta.get("metric_scale", 1.0))
    frames = meta.get("frames", [])

    positions = np.array(
        [np.array(fr["camera_to_world"], dtype=np.float64)[:3, 3] for fr in frames if "camera_to_world" in fr],
        dtype=np.float64,
    )

    out_csv = Path(f"trajectory_metrics_{scene_name}.csv")
    cum_raw = 0.0
    cum_m = 0.0

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame_idx",
            "raw_x", "raw_y", "raw_z",
            "metric_x", "metric_y", "metric_z",
            "step_raw", "step_metric",
            "cum_raw", "cum_metric",
        ])

        for i, pos in enumerate(positions):
            if i == 0:
                step_r = 0.0
                step_met = 0.0
            else:
                step_r = float(np.linalg.norm(pos - positions[i - 1]))
                step_met = step_r * scale
                cum_raw += step_r
                cum_m += step_met

            m_pos = pos * scale
            writer.writerow([
                i,
                f"{pos[0]:.6f}", f"{pos[1]:.6f}", f"{pos[2]:.6f}",
                f"{m_pos[0]:.4f}", f"{m_pos[1]:.4f}", f"{m_pos[2]:.4f}",
                f"{step_r:.6f}", f"{step_met:.4f}",
                f"{cum_raw:.6f}", f"{cum_m:.4f}",
            ])

    return out_csv, len(positions), cum_m


def main():
    for s in SCENES:
        csv_path, n_rows, total_m = export_scene_csv(s)
        print(f"[{s:<10}] wrote {n_rows} rows -> {csv_path} (total metric dist: {total_m:.2f} m)")


if __name__ == "__main__":
    main()
