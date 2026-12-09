import json
from pathlib import Path
import numpy as np

OUTPUT_ROOT = Path("outputs")
SCENES = ["cycling", "kart", "quickstart"]
JUMP_RATIO_THRESHOLD = 2.5  # Flag steps > 2.5x mean step distance


def detect_scene_jumps(scene_name: str):
    scene_path = OUTPUT_ROOT / scene_name / "scene.json"
    meta = json.loads(scene_path.read_text(encoding="utf-8"))
    scale = float(meta.get("metric_scale", 1.0))
    frames = meta.get("frames", [])

    positions = np.array(
        [np.array(fr["camera_to_world"], dtype=np.float64)[:3, 3] for fr in frames if "camera_to_world" in fr],
        dtype=np.float64,
    )

    if len(positions) < 3:
        return {"scene": scene_name, "error": "Not enough frames"}

    steps_m = np.linalg.norm(np.diff(positions, axis=0), axis=1) * scale
    mean_step = float(np.mean(steps_m))
    std_step = float(np.std(steps_m))
    median_step = float(np.median(steps_m))

    # Second-order difference (discrete velocity change) in meters
    accel_m = np.diff(steps_m)
    max_abs_accel = float(np.max(np.abs(accel_m))) if len(accel_m) > 0 else 0.0

    jump_indices = [
        {"from_frame": int(i), "to_frame": int(i + 1), "step_m": round(float(d), 4), "ratio_to_mean": round(float(d / mean_step), 2)}
        for i, d in enumerate(steps_m)
        if mean_step > 1e-9 and (d > JUMP_RATIO_THRESHOLD * mean_step)
    ]

    return {
        "scene": scene_name,
        "frames": len(frames),
        "metric_scale": scale,
        "mean_step_m": round(mean_step, 4),
        "std_step_m": round(std_step, 4),
        "median_step_m": round(median_step, 4),
        "max_abs_accel_m": round(max_abs_accel, 4),
        "jump_count": len(jump_indices),
        "jumps": jump_indices[:10],  # Keep top 10 listed jumps for concise JSON
    }


def main():
    report = [detect_scene_jumps(s) for s in SCENES]
    print(f"{'Scene':<12} | {'MeanStep':>9} | {'StdStep':>9} | {'MedStep':>9} | {'Max|dV|':>9} | {'Jumps':>5}")
    print("-" * 68)
    for r in report:
        print(
            f"{r['scene']:<12} | {r['mean_step_m']:>9.4f} | {r['std_step_m']:>9.4f} | "
            f"{r['median_step_m']:>9.4f} | {r['max_abs_accel_m']:>9.4f} | {r['jump_count']:>5}"
        )

    out_path = Path("step_outliers_report.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {out_path.resolve()}")


if __name__ == "__main__":
    main()
