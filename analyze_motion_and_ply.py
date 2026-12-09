import json
import struct
from pathlib import Path
import numpy as np

OUTPUT_ROOT = Path("outputs")
SCENES = ["cycling", "kart", "quickstart"]


def read_ply_xyz(ply_path: Path):
    """Parse ASCII or binary_little_endian PLY vertex (x, y, z) coordinates."""
    if not ply_path.exists():
        return np.empty((0, 3), dtype=np.float32)

    with ply_path.open("rb") as f:
        num_verts = 0
        fmt = "ascii"
        prop_types = []
        in_vertex = False

        while True:
            line_bytes = f.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="ignore").strip()
            if line.startswith("element "):
                parts = line.split()
                in_vertex = (len(parts) >= 3 and parts[1] == "vertex")
                if in_vertex:
                    num_verts = int(parts[2])
            elif line.startswith("format "):
                fmt = line.split()[1]
            elif in_vertex and line.startswith("property "):
                parts = line.split()
                if len(parts) >= 3:
                    prop_types.append(parts[1])
            elif line == "end_header":
                break

        if num_verts <= 0:
            return np.empty((0, 3), dtype=np.float32)

        if fmt == "ascii":
            with ply_path.open("r", encoding="utf-8", errors="ignore") as rf:
                after_hdr = False
                rows = []
                for ln in rf:
                    if after_hdr:
                        vals = ln.strip().split()
                        if len(vals) >= 3:
                            rows.append([float(vals[0]), float(vals[1]), float(vals[2])])
                            if len(rows) >= num_verts:
                                break
                    elif ln.strip() == "end_header":
                        after_hdr = True
            return np.array(rows, dtype=np.float32) if rows else np.empty((0, 3), dtype=np.float32)

        if fmt == "binary_little_endian":
            type_map = {
                "char": ("<b", 1), "int8": ("<b", 1),
                "uchar": ("<B", 1), "uint8": ("<B", 1),
                "short": ("<h", 2), "int16": ("<h", 2),
                "ushort": ("<H", 2), "uint16": ("<H", 2),
                "int": ("<i", 4), "int32": ("<i", 4),
                "uint": ("<I", 4), "uint32": ("<I", 4),
                "float": ("<f", 4), "float32": ("<f", 4),
                "double": ("<d", 8), "float64": ("<d", 8),
            }
            if len(prop_types) >= 3 and all(t in type_map for t in prop_types[:3]):
                stride = sum(type_map[t][1] for t in prop_types)
                data = f.read(num_verts * stride)
                if len(data) == num_verts * stride:
                    pts = np.zeros((num_verts, 3), dtype=np.float32)
                    dt_fields = [(f"f{i}", type_map[t][0]) for i, t in enumerate(prop_types)]
                    rec = np.frombuffer(data, dtype=np.dtype(dt_fields), count=num_verts)
                    pts[:, 0] = rec["f0"].astype(np.float32)
                    pts[:, 1] = rec["f1"].astype(np.float32)
                    pts[:, 2] = rec["f2"].astype(np.float32)
                    return pts

        return np.empty((0, 3), dtype=np.float32)


def analyze_scene(scene_name: str):
    s_dir = OUTPUT_ROOT / scene_name
    scene_path = s_dir / "scene.json"
    ply_path = s_dir / "pc_preview.ply"
    tracks_path = s_dir / "tracks.bin"

    meta = json.loads(scene_path.read_text(encoding="utf-8"))
    scale = float(meta.get("metric_scale", 1.0))
    frames = meta.get("frames", [])

    positions = np.array(
        [np.array(fr["camera_to_world"], dtype=np.float64)[:3, 3] for fr in frames if "camera_to_world" in fr],
        dtype=np.float64,
    )

    step_dists_raw = np.linalg.norm(np.diff(positions, axis=0), axis=1) if len(positions) >= 2 else np.array([])
    step_dists_metric = step_dists_raw * scale
    net_disp_raw = float(np.linalg.norm(positions[-1] - positions[0])) if len(positions) >= 2 else 0.0
    net_disp_metric = net_disp_raw * scale
    total_path_metric = float(np.sum(step_dists_metric))
    straightness = (net_disp_metric / total_path_metric) if total_path_metric > 1e-9 else 0.0

    pts = read_ply_xyz(ply_path)
    valid_mask = np.isfinite(pts).all(axis=1) if len(pts) > 0 else np.array([], dtype=bool)
    valid_pts = pts[valid_mask] if len(pts) > 0 else np.empty((0, 3), dtype=np.float32)

    if len(valid_pts) > 0:
        bbox_min = valid_pts.min(axis=0)
        bbox_max = valid_pts.max(axis=0)
        bbox_span = bbox_max - bbox_min
        centroid = valid_pts.mean(axis=0)
    else:
        bbox_span = np.zeros(3, dtype=np.float32)
        centroid = np.zeros(3, dtype=np.float32)

    tracks_bytes = tracks_path.stat().st_size if tracks_path.exists() else 0
    tracks_header = None
    if tracks_bytes >= 16:
        with tracks_path.open("rb") as tf:
            raw_hdr = tf.read(16)
            tracks_header = struct.unpack("<4i", raw_hdr)

    return {
        "scene": scene_name,
        "frames": len(frames),
        "metric_scale": scale,
        "mean_step_m": float(np.mean(step_dists_metric)) if len(step_dists_metric) > 0 else 0.0,
        "max_step_m": float(np.max(step_dists_metric)) if len(step_dists_metric) > 0 else 0.0,
        "net_disp_m": net_disp_metric,
        "total_path_m": total_path_metric,
        "straightness": straightness,
        "ply_valid_pts": int(len(valid_pts)),
        "bbox_span": [round(float(x), 3) for x in bbox_span],
        "centroid": [round(float(x), 3) for x in centroid],
        "tracks_mb": round(tracks_bytes / (1024 * 1024), 2),
        "tracks_i32_hdr": tracks_header,
    }


def main():
    results = [analyze_scene(s) for s in SCENES]
    print(
        f"{'Scene':<12} | {'MeanStep(m)':>11} | {'MaxStep(m)':>10} | "
        f"{'NetDisp(m)':>10} | {'Straight':>8} | {'PLY_Valid':>10} | {'BBox_Span(XYZ)'}"
    )
    print("-" * 105)
    for r in results:
        print(
            f"{r['scene']:<12} | {r['mean_step_m']:>11.4f} | {r['max_step_m']:>10.4f} | "
            f"{r['net_disp_m']:>10.2f} | {r['straightness']:>8.4f} | "
            f"{r['ply_valid_pts']:>10} | {r['bbox_span']}"
        )

    out_json = Path("motion_ply_summary.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved detailed summary to {out_json.resolve()}")


if __name__ == "__main__":
    main()
