import json
from pathlib import Path
import numpy as np

OUTPUT_ROOT = Path("outputs")
SCENES = ["cycling", "kart", "quickstart"]

def main():
    print(f"{'Scene':<12} | {'Size':<9} | {'Cams':>4} | {'Scale':>8} | {'RawTraj':>9} | {'ScaledTraj':>10} | {'FinPts0':>8} | {'TracksMB':>8}")
    print("-" * 92)
    for s in SCENES:
        s_dir = OUTPUT_ROOT / s
        d = json.load((s_dir / "scene.json").open("r", encoding="utf-8"))
        scale = float(d.get("metric_scale", 1.0))
        img_sz = d.get("image_size", [0, 0])
        size_str = f"{img_sz[1]}x{img_sz[0]}" if len(img_sz) == 2 else "N/A"
        frames = d.get("frames", [])
        positions = np.array([np.array(f["camera_to_world"], dtype=float)[:3, 3] for f in frames if "camera_to_world" in f], dtype=float)
        cam_cnt = len(positions)
        raw_traj = float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))) if cam_cnt >= 2 else 0.0
        scaled_traj = raw_traj * scale
        fin_pts0 = frames[0].get("finite_points", 0) if frames else 0
        tracks_mb = (s_dir / "tracks.bin").stat().st_size / (1024 * 1024) if (s_dir / "tracks.bin").exists() else 0.0
        print(f"{s:<12} | {size_str:<9} | {cam_cnt:>4} | {scale:>8.3f} | {raw_traj:>9.4f} | {scaled_traj:>10.4f} | {fin_pts0:>8} | {tracks_mb:>7.2f}M")

if __name__ == "__main__":
    main()
