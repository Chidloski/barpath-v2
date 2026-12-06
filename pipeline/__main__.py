"""Command line.

python -m pipeline                       a summary of every capture in data/raw
python -m pipeline capture               its summary and one window of figures (figures/capture.py)
python -m pipeline a b ...               summaries only (as does --no-plot)
python -m pipeline --in-depth [LIFT]     the same window for a random capture with video, of any lift or of LIFT
python -m pipeline --compare [WORD ...] [--n N] [--per-page N]
                                         one panel per set, its watch path against its video path, for the
                                         captures with video whose names contain every WORD (a random N with --n),
                                         6 sets to a page (turn pages with the buttons or the arrow keys)
--video-sign                             against video, give the watch the fore-aft sign the scorer took from the
                                         video (the default keeps the watch's own)
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

from . import lifts, score
from .run import DATA, run, summary


def capture(arg):
    """A capture given as a path, or by its name in data/raw (with or without .csv)."""
    path = Path(arg)
    if path.exists():
        return path
    guess = DATA / "raw" / (path.name if path.name.endswith(".csv") else f"{path.name}.csv")
    if guess.exists():
        return guess
    raise argparse.ArgumentTypeError(f"no capture {arg}, here or in {DATA / 'raw'}")


def everything(words=()):
    """Captures in data/raw whose names contain every word. Those lifts.SET_ASIDE leaves out are dropped
    unless a word is their tag or their whole name, and are listed so it's clear they were."""
    paths = [p for p in sorted((DATA / "raw").glob("*.csv")) if all(w in p.stem for w in words)]
    kept = [p for p in paths if not lifts.set_aside(p) or any(w in lifts.SET_ASIDE or w == p.stem for w in words)]
    dropped = sorted({lifts.set_aside(p) for p in paths if p not in kept})
    for why in dropped:
        n = sum(lifts.set_aside(p) == why for p in paths if p not in kept)
        print(f"left out {n} capture{'s' * (n != 1)} ({why}); name them, or the tag, to include them")
    return kept


def with_video(words=()):
    """As everything(), keeping the captures with a video track."""
    return [p for p in everything(words) if score.find_track(p, DATA / "tracked") is not None]


def summaries(paths):
    rows = []
    for path in paths:
        result = run(path)
        print(summary(result), end="\n\n")
        v = result.get("vs_truth")
        rows.append((path.stem, len(result["bounds"]), result["expected_reps"],
                     v["pipeline_h_rms"] if v else np.nan, v["pipeline_v_rms"] if v else np.nan,
                     v["beats_null"] if v else np.nan))

    print(f"{'capture':42s} {'reps':>7s} {'h cm':>6s} {'v cm':>6s} {'vs null':>8s}")
    for name, n, want, h, v, null in rows:
        print(f"{name:42s} {n:>3d}/{want if want else '?':<3} {h:6.2f} {v:6.2f} {null:7.2f}x")


def show(result, video_sign):
    import matplotlib.pyplot as plt
    from figures.capture import dashboard

    print(summary(result), end="\n\n")
    print("drawing the figures (reading the video can take a little while)")
    dashboard(result, video_sign)
    plt.show()


def in_depth(lift, rng):
    """A random capture with a video on disk that was scored against it."""
    from figures.capture import video_of

    paths = [p for p in with_video([lift] if lift else []) if video_of(score.find_track(p, DATA / "tracked")).exists()]
    rng.shuffle(paths)
    for path in paths:
        result = run(path)
        if result.get("vs_truth"):
            return result
    raise SystemExit("no capture with video was scored against it")


def main(argv):
    ap = argparse.ArgumentParser(prog="python -m pipeline")
    ap.add_argument("captures", nargs="*", type=capture, help="paths, or names in data/raw")
    ap.add_argument("--no-plot", action="store_true", help="summaries only, even for one capture")
    ap.add_argument("--in-depth", nargs="?", const="", metavar="LIFT", help="figures for a random capture")
    ap.add_argument("--compare", nargs="*", metavar="WORD", help="each set's path, watch against video")
    ap.add_argument("--n", type=int, help="with --compare: a random N of the matching captures")
    ap.add_argument("--per-page", type=int, default=6, help="with --compare: sets on each page of the window")
    ap.add_argument("--video-sign", action="store_true", help="the watch's fore-aft sign taken from the video")
    ap.add_argument("--seed", type=int, help="for the random choices")
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)

    if args.compare is not None:
        from figures.compare import compare

        paths = with_video(args.compare)
        if args.n:
            paths = sorted(rng.sample(paths, min(args.n, len(paths))))
        if not paths:
            ap.error(f"no captures with video match {args.compare}")
        print(f"comparing {len(paths)} captures:")
        compare(paths, args.video_sign, args.per_page)
    elif args.in_depth is not None:
        if args.in_depth and args.in_depth not in lifts.LIFTS:
            ap.error(f"--in-depth takes one of {', '.join(lifts.LIFTS)}")
        result = in_depth(args.in_depth, rng)
        print(f"in depth: {Path(result['path']).stem}\n")
        show(result, args.video_sign)
    elif len(args.captures) == 1 and not args.no_plot:
        show(run(args.captures[0]), args.video_sign)
    else:
        summaries(args.captures or everything())


if __name__ == "__main__":
    main(sys.argv[1:])
