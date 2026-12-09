# Pi4 4D Scene Evaluation

Quantitative post-processing and trajectory profiling utilities for **$\pi^4$** (`yyfz/Pi4`) 4D scene geometry and motion outputs.

## Overview

`analyze_outputs.py` parses generated scene outputs (`scene.json`, `pc_preview.ply`, and `tracks.bin`) across dynamic sequences (`cycling`, `kart`, and `quickstart`) to summarize:
- Image resolution and number of camera views
- Predicted metric scale factor ($m$)
- Raw and metric-scaled camera trajectory lengths computed from `camera_to_world` translation vectors
- Valid 3D point counts per frame, preview mesh vertex counts, and tracking archive sizes

## Usage

Run from the `Pi4` workspace root containing `outputs/`:

```bash
python analyze_outputs.py
