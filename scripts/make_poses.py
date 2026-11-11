"""Write a camera path (world-to-camera matrices, glTF world frame) to a JSON file.

Example:
  python scripts/make_poses.py --trajectory slow_forward --eye -8 1.7 0 --forward 1 0 0 \
      --frames 30 --out data/trajectories/sponza_slow_forward_30.json
"""

import argparse
import json
from pathlib import Path

from wpr.raster import camera as cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--eye", type=float, nargs=3, required=True)
    ap.add_argument("--forward", type=float, nargs=3, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--fov-y", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    poses = cam.trajectory(args.trajectory, eye=args.eye, forward=args.forward, n_frames=args.frames)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "trajectory": args.trajectory,
                "eye": args.eye,
                "forward": args.forward,
                "width": args.width,
                "height": args.height,
                "fov_y_deg": args.fov_y,
                "world_frame": "glTF: right handed, +Y up, metres",
                "camera_frame": "OpenGL: +X right, +Y up, looks down -Z",
                "w2c": poses.tolist(),
            },
            indent=1,
        )
    )
    print(f"wrote {len(poses)} poses to {out}")


if __name__ == "__main__":
    main()
