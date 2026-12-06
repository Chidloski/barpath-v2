"""One window for one capture.

Left: the tracked bar path drawn on a frame of the video. Top: the reps the watch found, on the bar's
height against time. Bottom: each rep's path from the watch, the mean rep from the watch against the
video's, forwards through the rep, and watch minus video through the rep.
"""

from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from pipeline import score
from pipeline.run import DATA
from video_tracking import circles
from video_tracking.detect import detect_frame, read_frames, strict_points

from .compare import SIGN, draw_path, draw_residuals, draw_through, numbers, rep_curves, resample, signs

REP_COLOURS = plt.cm.tab10.colors
OUTLINE = [pe.Stroke(linewidth=4, foreground="black"), pe.Normal()]


def video_of(track_csv):
    return DATA / "video" / f"{track_csv.stem}.mov"


def moving_span(h, lift, fps):
    """Video frames from 1.5 s before the bar first moves half its travel to 1.5 s after it last does."""
    lo, hi = np.nanpercentile(h, [1, 99])
    with np.errstate(invalid="ignore"):
        away = np.flatnonzero(h > (lo + hi) / 2 if lift == "deadlift" else h < (lo + hi) / 2)
    pad = int(1.5 * fps)
    return max(away[0] - pad, 0), min(away[-1] + pad, len(h) - 1)


def circle_at(rgb, r_px):
    radii = np.arange(r_px * 0.88, r_px * 1.12, 1.5)
    hyps = circles.frame_hypotheses(strict_points(detect_frame(rgb)), rgb.shape[:2], radii,
                                    circles.ring_offsets(radii), top=4, min_inliers=4)
    return hyps[0] if hyps else None


def pixel_path(video, track, frame_no, n_pins=25):
    """The track in pixels, and frame frame_no of the video.

    The track is in metres from an arbitrary origin, so it is pinned to pixels by the sticker
    circle fitted in frames where all 8 stickers were seen (the median offset over n_pins of them).
    """
    m, x, h = track["m_per_px"], track["x"], track["height"]
    full = np.flatnonzero(np.isfinite(x) & (track["n_markers"] == 8) & (track["rejected"] == 0))
    if not len(full):
        raise ValueError("no frame with all 8 stickers")
    pins = set(full[np.linspace(0, len(full) - 1, min(n_pins, len(full))).astype(int)])
    offsets, frame, i = [], None, 0
    for chunk in read_frames(video):
        for rgb in chunk:
            if i in pins:
                c = circle_at(rgb, track["plate_radius_px"])
                if c is not None and c["nslot"] == 8:
                    offsets.append((c["cx"] - x[i] / m, c["cy"] + h[i] / m))
            if i == frame_no:
                frame = rgb.copy()
            i += 1
    if not offsets:
        raise ValueError("the sticker circle wasn't found in any frame")
    cx0, cy0 = np.median(offsets, axis=0)
    return cx0 + x / m, cy0 - h / m, frame


def draw_frame(ax, track, video, lift):
    """The tracked path over the set, on the frame where the bar is highest mid-set."""
    h = track["height"]
    lo, hi = moving_span(h, lift, track["fps"])
    middle = np.arange(lo + (hi - lo) // 4, hi - (hi - lo) // 4)
    middle = middle[np.isfinite(h[middle]) & (track["rejected"][middle] == 0)]
    f = int(middle[np.argmax(h[middle])])
    px, py, frame = pixel_path(video, track, f)

    ax.imshow(frame)
    ax.plot(px[lo:hi + 1], py[lo:hi + 1], color="#ffd400", lw=1.8, path_effects=OUTLINE)
    ax.add_patch(plt.Circle((px[f], py[f]), track["plate_radius_px"], fill=False, color="#00e5ff", lw=1.5))
    ax.plot(px[f], py[f], "+", color="#00e5ff", ms=10, mew=2)
    H, W = frame.shape[:2]
    x0, bar = 0.06 * W, 0.10 / track["m_per_px"]
    ax.plot([x0, x0 + bar], [0.95 * H] * 2, color="white", lw=3, path_effects=OUTLINE)
    ax.text(x0 + bar / 2, 0.935 * H, "10 cm", color="white", ha="center", va="bottom", fontsize=8,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_title("video: the tracked path (yellow) and\nthe sticker circle in this frame (blue)", fontsize=9)


def draw_reps_in_time(ax, res, track):
    """The reps the watch found (shaded), on the bar's height against time."""
    t, bounds = res["log"]["t"], res["bounds"]
    video_h = None
    if track is not None:
        try:
            fit = score.sync(res, track)
            ok = np.isfinite(track["height"]) & np.isfinite(fit["t_imu"])
            tv, hv = fit["t_imu"][ok], track["height"][ok] * 100
            inside = (tv >= t[0]) & (tv <= t[-1])
            ax.plot(tv[inside], hv[inside], color="k", lw=1, label="video, synced")
            video_h = lambda x: float(np.interp(x, tv, hv))
        except ValueError:
            pass
    for k, ((a, b), rep) in enumerate(zip(bounds, res["reps"])):
        colour = REP_COLOURS[k % 10]
        ax.axvspan(t[a], t[b - 1], color=colour, alpha=0.12, lw=0)
        start = video_h(t[a]) if video_h else 0.0
        ax.plot(t[a:b], rep[:, 2] * 100 + start, color=colour, lw=1.6, label="watch, each rep" if k == 0 else None)
        ax.text((t[a] + t[b - 1]) / 2, 0.98, f"rep {k + 1}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8)
    for i, k in enumerate(res["impacts"]):
        ax.axvline(t[k], color="tab:purple", ls=":", lw=1, label="impact" if i == 0 else None)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("watch time (s)")
    ax.set_ylabel("height (cm)")
    want = res["expected_reps"]
    ax.set_title(f"{len(bounds)} reps found" + (f" ({want} expected)" if want else "") + ", shaded. Each rep's height "
                 "from the watch starts " + ("where the video's does" if video_h else "at 0"), fontsize=9)
    ax.legend(fontsize=8, loc="lower right")


def draw_rep_paths(ax, res, sign):
    for k, p in enumerate(res["planar"]):
        ax.plot(sign * p[:, 0] * 100, p[:, 1] * 100, color=REP_COLOURS[k % 10], lw=1.2, label=f"rep {k + 1}")
    mean = np.mean([resample(p) for p in res["planar"]], axis=0)
    ax.plot(sign * mean[:, 0] * 100, mean[:, 1] * 100, "k", lw=2.5, label="mean")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("forwards (cm)")
    ax.set_ylabel("height (cm)")
    d = res.get("dispersion")
    ax.set_title("each rep's path from the watch" + (f"\nspread {d['horizontal_rms']:.1f} cm fwd, "
                                                     f"{d['vertical_rms']:.1f} cm height" if d else ""), fontsize=8.5)
    ax.legend(fontsize=7)


def blank(ax, text):
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=9, wrap=True, transform=ax.transAxes)


def dashboard(res, video_sign=False):
    path = Path(res["path"])
    track_csv = score.find_track(path, DATA / "tracked")
    track = score.read_track(track_csv) if track_csv else None
    v = res.get("vs_truth")

    fig = plt.figure(figsize=(14, 8.2), layout="constrained")  # fits a laptop screen
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(path.stem)
    gs = fig.add_gridspec(2, 5, width_ratios=[1.1, 1, 1, 1, 1])
    ax_frame, ax_time = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1:])
    ax_paths, ax_mean, ax_fwd, ax_res = (fig.add_subplot(gs[1, i]) for i in (1, 2, 3, 4))

    if track_csv and video_of(track_csv).exists():
        try:
            draw_frame(ax_frame, track, video_of(track_csv), res["lift"])
        except ValueError as e:
            blank(ax_frame, f"no video frame: {e}")
    else:
        blank(ax_frame, "no video on disk for this capture")
    draw_reps_in_time(ax_time, res, track)

    # The paths panel matches the comparison: with video_sign, the sign the scorer took from the video.
    unflip, side = signs(v) if v else (np.ones(2), np.ones(2))
    draw_rep_paths(ax_paths, res, unflip[0] * side[0] if video_sign else 1.0)

    if v:
        W, V = rep_curves(res, video_sign)
        n = numbers(W, V)
        draw_path(ax_mean, W, V)
        ax_mean.set_title(f"mean rep, watch against video\napart: {n['mean_fwd']:.1f} cm fwd, "
                          f"{n['mean_height']:.1f} cm height", fontsize=8.5)
        draw_through(ax_fwd, W, V, 0)
        ax_fwd.set_title(f"forwards through the rep\nper rep {n['row_fwd']:.1f} cm, flat line {n['row_flat']:.1f} cm",
                         fontsize=8.5)
        draw_residuals(ax_res, W, V)
        ax_res.legend(fontsize=7)
        ax_res.set_title(f"watch minus video, reps and mean\nmean rms {n['mean_fwd']:.1f} cm fwd, "
                         f"{n['mean_height']:.1f} cm height", fontsize=8)
        note = (f"Against video: {len(W)} reps, synced by {v['sync_method']}. Thin lines are single reps on a 0-100% "
                f"clock; per rep is the median over reps of each rep's rms gap.\nForwards (fwd) is the way the lifter "
                f"faces: {SIGN[video_sign]}.")
    else:
        why = "; ".join(res["blocked"]) or "no video track"
        blank(ax_mean, f"not scored against video:\n{why}")
        blank(ax_fwd, "")
        blank(ax_res, "")
        note = "Not scored against video."
    fig.suptitle(f"{path.stem}\n{note}", x=0.01, ha="left", fontsize=10)
    for ax in (ax_time, ax_paths, ax_mean, ax_fwd, ax_res):
        if ax.axison:
            ax.grid(alpha=0.3)
    return fig
