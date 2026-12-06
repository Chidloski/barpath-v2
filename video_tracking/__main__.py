"""python -m video_tracking [video.mov ...] [--force] [--cache DIR]

Tracks each video (default: every clip in data/video) into data/tracked/<name>.csv.
Clips already tracked are skipped unless --force. --cache keeps the sticker
detections, the slow part, so re-tracking after a change to the tracking is quick.
"""

import argparse
import warnings
from pathlib import Path

from .track import bar_path, write_track

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache", type=Path)
    args = ap.parse_args()

    for video in args.videos or sorted((DATA / "video").glob("*.mov")):
        dest = DATA / "tracked" / f"{video.stem}.csv"
        if dest.exists() and not args.force:
            print(f"{video.stem:36s} already tracked")
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                path = bar_path(video, args.cache)
            except ValueError as e:
                print(f"{video.stem:36s} FAILED  {e}")
                continue
        write_track(path, video, dest)

        flags = [str(w.message) for w in caught]
        if path["implausible"]:
            flags.append(f"travel {path['travel_m'] * 100:.1f} cm is implausible for the lift: check it's the bar")
        if path["coverage"] < 0.9:
            flags.append(f"only {path['coverage'] * 100:.0f}% of frames tracked")
        print(f"{video.stem:36s} coverage {path['coverage'] * 100:5.1f}%  travel {path['travel_m'] * 100:5.1f} cm  "
              f"rejected {path['n_rejected']}")
        for flag in flags:
            print(f"    {flag}")


if __name__ == "__main__":
    main()
