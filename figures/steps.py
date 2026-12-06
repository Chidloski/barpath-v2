"""A figure for each step of the pipeline, for one capture per lift.

python -m figures.steps [capture name ...]
Writes figures/out/<capture>/NN_<step>.png. Each title names the functions involved.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from pipeline import correct, lifts, motion, project, score, segment
from pipeline.load import G
from pipeline.run import DATA, run
from video_tracking import circles
from video_tracking.detect import OPEN_SIZE, REF_HEIGHT_PX, detect_frame, read_frames, strict_points, top_hat, whiteness

OUT = Path(__file__).resolve().parent / "out"
EXAMPLES = ("bench_90x4_20260824_140300", "squat_140x4_1_20260813_111843", "deadlift_160x6_20260825_121430")
XYZ = ("x", "y", "z")
AXIS_COLOURS = ("tab:blue", "tab:orange", "tab:green")
REP_COLOURS = plt.cm.tab10.colors

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


# ---- helpers -------------------------------------------------------------------

def figure(rows, cols, title, note, size=(12, 8), **kw):
    fig, axs = plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained", **kw)
    fig.suptitle(f"{title}\n{note}", x=0.01, ha="left", fontsize=9.5)
    return fig, axs


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=110)
    plt.close(fig)


def shade_reps(ax, t, bounds):
    for k, (a, b) in enumerate(bounds):
        ax.axvspan(t[a], t[b - 1], color=REP_COLOURS[k % 10], alpha=0.12, lw=0)


def plot_xyz(ax, t, data, ylabel):
    for k in range(3):
        ax.plot(t, data[:, k], lw=0.8, color=AXIS_COLOURS[k], label=XYZ[k])
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=8)


def top_view(ax, reps, title):
    for k, rep in enumerate(reps):
        ax.plot(rep[:, 0] * 100, rep[:, 1] * 100, lw=1, color=REP_COLOURS[k % 10], label=f"rep {k + 1}")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("world x (cm)")
    ax.set_ylabel("world y (cm)")
    ax.set_title(title)
    ax.legend(fontsize=8)


def spread_cm(reps):
    """The quantity fit_drift_tilt minimises: rms distance of each rep's horizontal path from the mean."""
    grid = np.stack([np.column_stack([np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(r)), r[:, i])
                                      for i in range(2)]) for r in reps])
    return float(np.sqrt(((grid - grid.mean(axis=0)) ** 2).sum(axis=2).mean())) * 100


# ---- the steps -----------------------------------------------------------------

def step_input(s):
    log, t = s["log"], s["t"]
    fig, axs = figure(4, 1, "1. Input: load.load_log",
                      "What the watch recorded at 100 Hz. Acceleration is in the watch's own frame, with gravity already removed by "
                      "Core Motion.\nThe attitude quaternion says which way the watch points.", sharex=True)
    plot_xyz(axs[0, 0], t, log["accel"], "acceleration (m/s²)")
    plot_xyz(axs[1, 0], t, log["gyro"], "rotation rate (rad/s)")
    for k, name in enumerate("wxyz"):
        axs[2, 0].plot(t, log["quat"][:, k], lw=0.8, label=f"q{name}")
    axs[2, 0].set_ylabel("attitude quaternion")
    axs[2, 0].legend(loc="upper right", fontsize=8)
    if log["phase"] is not None:
        axs[3, 0].step(t, log["phase"], where="post", color="k")
    axs[3, 0].set_ylabel("phase")
    axs[3, 0].set_yticks([0, 1, 2], ["opening hold", "lifting", "closing hold"])
    axs[3, 0].set_xlabel("time (s)")
    save(fig, s["folder"], "01_input")


def step_world(s):
    t, (i, j), bias = s["t"], s["still"], s["bias"]
    fig, axs = figure(3, 1, "2. World frame: motion.to_world, motion.stillest_window",
                      "The acceleration rotated into a frame with z up. The shaded second (the stillest in the first 3 s) gives "
                      f"the bias,\nwhich is subtracted: here ({bias[0]:.3f}, {bias[1]:.3f}, {bias[2]:.3f}) m/s².", sharex=True)
    for k in range(3):
        ax = axs[k, 0]
        ax.plot(t, s["world0"][:, k], lw=0.7, color=AXIS_COLOURS[k])
        ax.axvspan(t[i], t[j - 1], color="gold", alpha=0.4, lw=0)
        ax.set_ylabel(f"world {XYZ[k]} (m/s²)")
    axs[2, 0].set_xlabel("time (s)")
    save(fig, s["folder"], "02_world_frame")


def step_integrate(s):
    t, pos0 = s["t"], s["pos0"]
    drift = float(np.hypot(*pos0[-1, :2]))
    fig, axs = figure(2, 1, "3. Integrate twice: motion.integrate (no corrections yet)",
                      "Velocity and position from the acceleration above. Any small error integrates into a drift that grows "
                      f"with time:\nby the end the watch appears to be {drift:.1f} m sideways from where it started. "
                      "The reps found in step 5 are shaded.", sharex=True)
    plot_xyz(axs[0, 0], t, s["vel0"], "velocity (m/s)")
    plot_xyz(axs[1, 0], t, pos0, "position (m)")
    for ax in axs[:, 0]:
        shade_reps(ax, t, s["bounds"])
    axs[1, 0].set_xlabel("time (s)")
    save(fig, s["folder"], "03_integrate")


def step_impacts(s):
    log, t = s["log"], s["t"]
    mag = np.linalg.norm(log["accel"], axis=1) / G
    rate = np.linalg.norm(log["gyro"], axis=1)
    found = segment.spikes(log)
    accepted = set(s["impacts"])
    note = ("A spike over 6 g (after the first 5 s) is a floor impact if the wrist was still just before it: median "
            "rotation rate under 1.3 rad/s\nfrom 1 s to 0.25 s before. Green: accepted. Red: rejected as a hand movement.")
    if not found:
        note += " This set has no spikes over 6 g."
    elif s["lift"] != "deadlift":
        note += f" Not used on {s['lift']}, so all are red."
    fig, axs = figure(2, 1, "4. Floor impacts: segment.spikes, segment.impact_anchors", note, sharex=True)
    axs[0, 0].plot(t, mag, lw=0.7, color="k")
    axs[0, 0].axhline(6, color="r", ls="--", lw=0.8)
    axs[0, 0].axvspan(t[0], 5, color="grey", alpha=0.15, lw=0)
    axs[0, 0].set_ylabel("|acceleration| (g)")
    axs[1, 0].plot(t, rate, lw=0.7, color="k")
    axs[1, 0].set_ylabel("|rotation rate| (rad/s)")
    for k in found:
        colour = "tab:green" if k in accepted else "tab:red"
        axs[0, 0].plot(t[k], mag[k], "o", color=colour)
        before = segment.wrist_rate_before(log, k)
        axs[1, 0].hlines(before, t[k] - 1.0, t[k] - 0.25, color=colour, lw=2)
        axs[1, 0].annotate(f"{before:.2f}", (t[k] - 0.6, before), textcoords="offset points", xytext=(0, 4),
                           ha="center", fontsize=7, color=colour)
    axs[1, 0].axhline(1.3, color="r", ls="--", lw=0.8)
    axs[1, 0].set_xlabel("time (s)")
    save(fig, s["folder"], "04_impacts")


def step_segment(s):
    log, t, bounds = s["log"], s["t"], s["bounds"]
    vz = s["vel0"][:, 2]
    band = segment.bandpass(vz, log["fs"])
    lobes = segment.find_lobes(band, t, 0.08)
    if len(s["impacts"]) >= 3:
        note = ("Three or more floor impacts, so each rep runs from one impact to the next (segment.cycles_from_impacts).\n"
                "The lobes below are still computed, but this route doesn't use them.")
    else:
        note = ("Vertical velocity, band-passed to 0.12-3 Hz to remove drift and noise, then split into lobes of one sign. "
                "Upward lobes (green) are\ncandidate lifts. Alike ones are kept and widened into full reps by taking in the "
                "downward lobes (red) next to them.")
    fig, axs = figure(3, 1, "5. Rep boundaries: segment.bandpass, segment.find_lobes, segment.rep_bounds", note, sharex=True)
    axs[0, 0].plot(t, vz, lw=0.7, color="grey", label="vertical velocity (drifting)")
    axs[0, 0].plot(t, band, lw=0.9, color="k", label="band-passed")
    axs[0, 0].set_ylabel("m/s")
    axs[0, 0].legend(loc="upper right", fontsize=8)
    axs[1, 0].plot(t, band, lw=0.9, color="k")
    for lobe in lobes:
        up = lobe.area > 0
        axs[1, 0].axvspan(t[lobe.start], t[lobe.stop - 1], color="tab:green" if up else "tab:red", alpha=0.2, lw=0)
        axs[1, 0].annotate(f"{lobe.area * 100:+.0f}", (t[lobe.peak], band[lobe.peak]), fontsize=7, ha="center",
                           textcoords="offset points", xytext=(0, 5 if up else -10))
    axs[1, 0].set_ylabel("m/s (lobe area in cm)")
    axs[2, 0].plot(t, band, lw=0.9, color="k")
    shade_reps(axs[2, 0], t, bounds)
    for k, (a, b) in enumerate(bounds):
        axs[2, 0].text((t[a] + t[b - 1]) / 2, 0.95, f"rep {k + 1}", transform=axs[2, 0].get_xaxis_transform(),
                       ha="center", va="top", fontsize=8)
    for k in s["impacts"]:
        axs[2, 0].axvline(t[k], color="tab:purple", lw=1, ls=":")
    axs[2, 0].set_ylabel("m/s (reps found)")
    axs[2, 0].set_xlabel("time (s)")
    save(fig, s["folder"], "05_segment")


def step_drift_tilt(s):
    t, bounds, offset = s["t"], s["bounds"], s["offset"]
    before = correct.detrend_set(correct.apply_offset(s["pos0"], s["quat0"], offset), bounds, t)
    after = correct.detrend_set(correct.apply_offset(s["res"]["position"], s["res"]["quat"], offset), bounds, t)
    beta = np.rad2deg(s["res"]["drift_tilt"])
    capped = " (capped at 0.1°/s)" if s["res"]["drift_tilt_info"].get("capped") else ""
    fig, axs = figure(1, 2, "6. Drift tilt: correct.fit_drift_tilt, correct.tilt_quat",
                      "An attitude error that grows through the set leaks gravity into horizontal acceleration. Nelder-Mead "
                      "finds the tilt rate that lines the reps up best:\n"
                      f"({beta[0]:.4f}, {beta[1]:.4f}) °/s{capped}. Spread between reps: {spread_cm(before):.1f} cm before, "
                      f"{spread_cm(after):.1f} cm after. Top view of each rep (linear detrend for both).",
                      size=(12, 6.5))
    top_view(axs[0, 0], before, "before")
    top_view(axs[0, 1], after, "after")
    pts = np.concatenate(before + after)[:, :2] * 100
    lo, hi = pts.min(axis=0) - 1, pts.max(axis=0) + 1
    for ax in axs[0]:
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal", "box")
    save(fig, s["folder"], "06_drift_tilt")


def step_offset(s):
    t, res = s["t"], s["res"]
    rd = Rotation.from_quat(res["quat"], scalar_first=True).apply(s["offset"]) * 100
    d = s["offset"] * 100
    fig, axs = figure(2, 1, "7. Watch to bar: correct.apply_offset",
                      f"The bar sits a fixed offset from the watch, in the watch's own frame: ({d[0]:.0f}, {d[1]:.0f}, "
                      f"{d[2]:.0f}) cm, tape-measured. Rotated into the world at every sample\nand subtracted, it moves the "
                      "path from the wrist to the bar. Shown: that offset in world axes, then along the fore-aft axis "
                      "and vertical.", sharex=True)
    plot_xyz(axs[0, 0], t, rd, "offset, world axes (cm)")
    axs[1, 0].plot(t, rd[:, :2] @ res["axis"], lw=0.8, label="fore-aft")
    axs[1, 0].plot(t, rd[:, 2], lw=0.8, label="vertical")
    axs[1, 0].set_ylabel("offset (cm)")
    axs[1, 0].legend(loc="upper right", fontsize=8)
    for ax in axs[:, 0]:
        shade_reps(ax, t, s["bounds"])
    axs[1, 0].set_xlabel("time (s)")
    save(fig, s["folder"], "07_watch_to_bar")


def step_detrend(s):
    t, res = s["t"], s["res"]
    k = len(s["bounds"]) // 2
    a, b = s["bounds"][k]
    tt = t[a:b] - t[a]
    raw = res["bar_position"][a:b] - res["bar_position"][a]
    done = res["reps"][k]
    trend = raw - done
    quad = (f"On {s['lift']}, world x and y get a parabola instead, so the end velocity also matches the start. "
            if res["quad_axes"] else "")
    fig, axs = figure(2, 2, f"8. Per-rep detrend: correct.detrend_rep, correct.detrend_set (rep {k + 1})",
                      "Each rep ends where it started, so its end-minus-start displacement is drift. A straight line in time "
                      f"(dashed) is removed.\n{quad}Grey: before. Colour: after. Each rep is then shifted to start at 0.")
    for i in range(3):
        ax = axs.flat[i]
        ax.plot(tt, raw[:, i] * 100, color="grey", lw=1, label="before")
        ax.plot(tt, trend[:, i] * 100, "k--", lw=1, label="removed")
        ax.plot(tt, done[:, i] * 100, color=AXIS_COLOURS[i], lw=1.3, label="after")
        ax.set_title(f"world {XYZ[i]}")
        ax.set_ylabel("cm")
        ax.set_xlabel("time in rep (s)")
        ax.legend(fontsize=8)
    side = axs[1, 1]
    side.plot(raw[:, :2] @ res["axis"] * 100, raw[:, 2] * 100, color="grey", label="before")
    side.plot(done[:, :2] @ res["axis"] * 100, done[:, 2] * 100, color="k", label="after")
    side.set_aspect("equal", "datalim")
    side.set_title("side view")
    side.set_xlabel("fore-aft (cm)")
    side.set_ylabel("vertical (cm)")
    side.legend(fontsize=8)
    save(fig, s["folder"], "08_detrend")


def step_axis(s):
    res, bounds = s["res"], s["bounds"]
    reps, axis = res["reps"], res["axis"]
    pca, ratio, excursion = project.principal_axis(reps)
    angle = lifts.FORE_AFT_ANGLE_DEG[s["lift"]]

    inside = np.zeros(len(res["quat"]), bool)
    for a, b in bounds:
        inside[a:b] = True
    phi = np.deg2rad(angle)
    body = np.array([0.0, np.sin(phi), np.cos(phi)])
    into_screen = -Rotation.from_quat(res["quat"][inside], scalar_first=True).apply(np.tile(body, (int(inside.sum()), 1)))
    directions = np.degrees(np.arctan2(into_screen[:, 1], into_screen[:, 0]))

    fig, axs = figure(1, 2, "9. Fore-aft axis: project.fore_aft_axis, project.principal_axis",
                      f"Left: top view of every rep. The fore-aft axis (black) comes from the attitude only: {angle:g}° from "
                      "the screen normal, rotated into the world at each sample\n(right: those directions). Grey: the direction "
                      f"of most horizontal motion (PCA, the fallback; ratio {ratio:.1f}). Its spread, "
                      f"{excursion * 100:.1f} cm, flags drift above {project.MAX_EXCURSION_M * 100:.0f} cm.",
                      size=(12, 6.5))
    top_view(axs[0, 0], reps, "reps, top view")
    centre = np.concatenate(reps)[:, :2].mean(axis=0) * 100
    half = 0.6 * np.ptp(np.concatenate(reps)[:, :2] * 100, axis=0).max()
    for vec, colour, style, label in ((axis, "k", "-", "fore-aft axis"), (pca, "grey", "--", "most motion")):
        ends = centre + np.outer([-half, half], vec)
        axs[0, 0].plot(ends[:, 0], ends[:, 1], color=colour, ls=style, lw=2, label=label)
        axs[0, 0].plot(*ends[1], ">", color=colour, ms=8)
    axs[0, 0].legend(fontsize=8)
    chosen = np.degrees(np.arctan2(axis[1], axis[0]))
    axs[0, 1].hist(directions, bins=np.arange(chosen - 45, chosen + 45.5, 1.0), color="grey")
    axs[0, 1].axvline(chosen, color="k", lw=2, label="chosen axis")
    axs[0, 1].set_xlabel("direction into the screen, per sample (degrees from world x)")
    axs[0, 1].set_ylabel("samples")
    axs[0, 1].legend(fontsize=8)
    save(fig, s["folder"], "09_fore_aft_axis")


def step_paths(s):
    res = s["res"]
    d = res.get("dispersion", {"horizontal_rms": np.nan, "vertical_rms": np.nan})
    fig, axs = figure(1, 1, "10. Bar path per rep: project.project_to_plane, score.dispersion",
                      "Each rep projected onto (fore-aft, vertical), starting at 0. Black: the mean path. Rep-to-rep spread: "
                      f"{d['horizontal_rms']:.1f} cm horizontal, {d['vertical_rms']:.1f} cm vertical.\nThat checks "
                      "consistency only: an error repeated in every rep doesn't show.", size=(11, 8))
    ax = axs[0, 0]
    grid = np.linspace(0, 1, 100)
    stack = []
    for k, p in enumerate(res["planar"]):
        ax.plot(p[:, 0] * 100, p[:, 1] * 100, color=REP_COLOURS[k % 10], lw=1, label=f"rep {k + 1}")
        stack.append(np.column_stack([np.interp(grid, np.linspace(0, 1, len(p)), p[:, i]) for i in range(2)]))
    mean = np.mean(stack, axis=0)
    ax.plot(mean[:, 0] * 100, mean[:, 1] * 100, "k", lw=2.5, label="mean")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("fore-aft (cm)")
    ax.set_ylabel("vertical (cm)")
    ax.legend(fontsize=8)
    save(fig, s["folder"], "10_paths")


def step_video_track(s):
    track = s["track"]
    tv = track["t"]
    bad = track["rejected"] > 0
    fig, axs = figure(3, 1, f"11. Video track: data/tracked/{s['track_csv'].name} (made by video_tracking)",
                      "The plate's sticker circle, tracked frame by frame and converted to metres. Grey (wide): raw. Blue: after "
                      f"clean.py (bad frames dropped,\nshort gaps bridged, smoothed). Red ticks: the {int(bad.sum())} rejected "
                      "frames.", sharex=True)
    for ax, raw, clean, label in ((axs[0, 0], track["x_raw"], track["x"], "fore-aft (cm)"),
                                  (axs[1, 0], track["height_raw"], track["height"], "height (cm)")):
        ax.plot(tv, raw * 100, color="grey", lw=3, alpha=0.6)
        ax.plot(tv, clean * 100, color="tab:blue", lw=0.9)
        ax.plot(tv[bad], np.full(bad.sum(), np.nanmin(raw) * 100), "|", color="r", ms=8)
        ax.set_ylabel(label)
    axs[2, 0].plot(tv, track["residual_px"] * track["m_per_px_t"] * 100, color="k", lw=0.7)
    axs[2, 0].axhline(2.0, color="r", ls="--", lw=0.8)
    axs[2, 0].set_ylabel("circle fit error (cm)")
    axs[2, 0].set_xlabel("video time (s)")
    save(fig, s["folder"], "11_video_track")


def step_sync(s):
    res, track, log = s["res"], s["track"], s["log"]
    fit = score.sync(res, track)
    if fit["method"] == "impacts":
        landings = score.video_landings(track)
        imu = np.array([log["t"][k] for k in res["impacts"]])
        n = min(len(landings), len(imu))
        fig, axs = figure(3, 1, "12. Clock sync: score.video_landings, score.impact_sync",
                          "The watch and phone clocks are unrelated. Floor impacts in the watch data are paired in order "
                          "with plate landings in the video (where the bar stops falling,\nwithin 5 cm of the floor). Both "
                          f"clocks count real seconds, so video time = watch time + offset: offset {fit['offset']:.2f} s, "
                          f"{fit['rms_ms']:.0f} ms rms.")
        axs[0, 0].plot(track["t"], track["height"] * 100, color="k", lw=0.8)
        for x in landings:
            axs[0, 0].axvline(x, color="tab:purple", ls=":")
        axs[0, 0].set_xlabel("video time (s)")
        axs[0, 0].set_ylabel("video height (cm)")
        axs[1, 0].plot(log["t"], np.linalg.norm(log["accel"], axis=1) / G, color="k", lw=0.7)
        for x in imu:
            axs[1, 0].axvline(x, color="tab:purple", ls=":")
        axs[1, 0].set_xlabel("watch time (s)")
        axs[1, 0].set_ylabel("|acceleration| (g)")
        ax = axs[2, 0]
        ax.plot(imu[:n], landings[:n], "o", color="tab:purple")
        line = np.array([imu[0], imu[n - 1]])
        ax.plot(line, line + fit["offset"], "k-", lw=1)
        for x, y in zip(imu[:n], landings[:n]):
            ax.annotate(f"{(y - x - fit['offset']) * 1000:+.0f} ms", (x, y), fontsize=7,
                        textcoords="offset points", xytext=(6, -10))
        ax.set_xlabel("impact, watch time (s)")
        ax.set_ylabel("landing, video time (s)")
    else:
        lag = -fit["offset"]  # what is added to video time to get watch time
        starts = [log["t"][a] for a, _ in res["bounds"]]
        cadence = float(np.median(np.diff(starts)))
        landmark = score.bottoms_offset(track, log, res["bounds"])
        check = ("not enough reps for it" if landmark is None else
                 f"it gives {-landmark:+.2f} s, {abs(landmark + lag) / cadence:.2f} rep periods away (limit 0.25)")
        fig, axs = figure(3, 1, "12. Clock sync: score.correlation_sync, score.bottoms_offset",
                          "The watch and phone clocks are unrelated. Vertical velocity from the video is slid over the "
                          f"watch's to find the best-correlated lag: {lag:+.2f} s (r = {fit['corr']:.2f}).\nPeaks one rep "
                          f"apart (dotted) look alike, so the pause at the bottom of each rep is an independent check: {check}.")
        ax = axs[0, 0]
        ax.plot(fit["lags"], fit["curve"], color="k", lw=1)
        ax.axvline(lag, color="tab:red", lw=1.5)
        for m in range(-6, 7):
            if m and fit["lags"][0] <= lag + m * cadence <= fit["lags"][-1]:
                ax.axvline(lag + m * cadence, color="grey", ls=":", lw=0.8)
        ax.set_xlim(fit["lags"][0], fit["lags"][-1])
        ax.set_xlabel("lag (s)")
        ax.set_ylabel("correlation")
        ok = np.isfinite(track["height"])
        tv = track["t"]
        grid = np.arange(tv[ok][0], tv[ok][-1], 1.0 / score.SYNC_FS)
        v_video = score.band(np.gradient(np.interp(grid, tv[ok], score.smooth(track["height"], 9)[ok]), grid))
        ti = np.arange(log["t"][0], log["t"][-1], 1.0 / score.SYNC_FS)
        v_imu = score.band(np.interp(ti, log["t"], res["velocity"][:, 2]))
        axs[1, 0].plot(ti, v_imu, color="tab:blue", lw=0.9, label="watch")
        axs[1, 0].plot(grid + lag, v_video, color="k", lw=0.9, label="video, shifted by the lag")
        axs[1, 0].set_ylabel("band-passed vertical velocity")
        axs[1, 0].legend(fontsize=8)
        axs[2, 0].plot(tv + lag, track["height"] * 100, color="k", lw=0.9, label="video height, shifted")
        for k in segment.dwell_instants(log, res["bounds"]):
            axs[2, 0].axvline(log["t"][k], color="tab:blue", ls="--", lw=1)
        bottoms = score.video_bottoms(track, len(res["bounds"])) + lag
        axs[2, 0].plot(bottoms, np.interp(bottoms - lag, tv, track["height"]) * 100, "v", color="tab:red",
                       label="video bottoms")
        axs[2, 0].plot([], [], color="tab:blue", ls="--", label="watch: stillest moment mid-rep")
        axs[2, 0].set_ylabel("height (cm)")
        axs[2, 0].set_xlabel("watch time (s)")
        axs[2, 0].legend(fontsize=8)
        axs[1, 0].sharex(axs[2, 0])
    save(fig, s["folder"], "12_sync")


def step_compare(s):
    res, t = s["res"], s["t"]
    v = res["vs_truth"]
    reps = [r for r in v["per_rep"] if r["covered"]]
    n = len(reps)
    flipped = " (flipped on this set)" if v["axis_flipped"] else ""
    fig, axs = figure(2, n, "13. Against video: score.vs_truth",
                      "Each rep from the watch (colour) and the video (black), both starting at 0. The fore-aft sign is "
                      f"taken from the video{flipped}.\nMedian per rep: horizontal {v['pipeline_h_rms']:.1f} cm, vertical "
                      f"{v['pipeline_v_rms']:.1f} cm. A flat line (no fore-aft motion) scores {v['null_h_rms']:.1f} cm, so "
                      f"the pipeline beats it {v['beats_null']:.2f}x.", size=(2.6 * n + 1.5, 8))
    for col, r in enumerate(reps):
        a, b = s["bounds"][r["rep"]]
        tt = t[a:b] - t[a]
        vid, pipe = r["curve_video"] * 100, r["curve_pipeline"] * 100
        colour = REP_COLOURS[r["rep"] % 10]
        ax = axs[0, col]
        ax.plot(vid[:, 0], vid[:, 1], "k", lw=1.2)
        ax.plot(pipe[:, 0], pipe[:, 1], color=colour, lw=1.2)
        ax.set_aspect("equal", "datalim")
        ax.set_title(f"rep {r['rep'] + 1}: h {r['pipeline_h_rms']:.1f}, v {r['pipeline_v_rms']:.1f} cm")
        ax.set_xlabel("fore-aft (cm)")
        ax = axs[1, col]
        ax.plot(tt, vid[:, 0], "k", lw=1.2, label="video")
        ax.plot(tt, pipe[:, 0], color=colour, lw=1.2, label="watch")
        ax.axhline(0, color="grey", ls="--", lw=1, label="flat line")
        ax.set_title(f"flat line {r['null_h_rms']:.1f} cm")
        ax.set_xlabel("time in rep (s)")
    axs[0, 0].set_ylabel("vertical (cm)")
    axs[1, 0].set_ylabel("fore-aft (cm)")
    axs[1, 0].legend(fontsize=8)
    save(fig, s["folder"], "13_vs_video")


def step_video_detect(s):
    track, video = s["track"], s["video"]
    good = np.flatnonzero(track["n_markers"] == 8)
    frame_no = int(good[len(good) // 2]) if len(good) else int(np.argmax(track["n_markers"]))
    counts, frame, i = [], None, 0
    for chunk in read_frames(video):
        for rgb in chunk:
            if i % 30 == 0:
                d = detect_frame(rgb)
                counts.append((int((d[:, 5] == 0).sum()), int((d[:, 5] == 1).sum())))
            if i == frame_no:
                frame = rgb.copy()
            i += 1

    h = frame.shape[0]
    scale = h / REF_HEIGHT_PX
    v, _ = whiteness(frame)
    resp = top_hat(v, h)
    dets = detect_frame(frame)
    r = track["plate_radius_px"]
    radii = np.arange(r * 0.88, r * 1.12, 1.5)
    hyps = circles.frame_hypotheses(strict_points(dets), frame.shape[:2], radii, circles.ring_offsets(radii),
                                    top=4, min_inliers=4)
    strict, relaxed = dets[dets[:, 5] == 0], dets[dets[:, 5] == 1]
    med_strict, med_relaxed = np.median(counts, axis=0)
    size = int(round(OPEN_SIZE * scale)) | 1

    endcap, endcap_note = None, ""
    if hyps:
        c = hyps[0]
        cy, cx, cr = c["cy"], c["cx"], c["r"]
        endcap = endcap_dot(v, cy, cx, cr, scale)
        off = float(np.hypot(endcap[0] - cy, endcap[1] - cx))
        kept = bool(len(dets)) and np.hypot(dets[:, 0] - endcap[0], dets[:, 1] - endcap[1]).min() < 3 * scale
        endcap_note = (f"\nMagenta: the endcap dot, {off:.0f} px ({off / cr:.2f} r) from the circle's centre; "
                       f"the detector {'kept' if kept else 'rejected'} it.")

    fig, axs = figure(2, 3, "14. Video tracking, one frame: detect.whiteness, detect.top_hat, detect.detect_frame, "
                      "circles.frame_hypotheses",
                      f"Frame {frame_no} of {video.name}. Brightness with colour dimmed, then the top-hat keeps only spots "
                      f"smaller than {size} px. Peaks that beat the ring around them are\ndetections: {len(strict)} strict "
                      f"(cyan), {len(relaxed)} smeared (yellow) in this frame; medians over every 30th frame {med_strict:.0f} "
                      f"and {med_relaxed:.0f}. Red: the fitted sticker circle.{endcap_note}",
                      size=(13, 9.5))
    axs[0, 0].imshow(frame)
    axs[0, 0].set_title("frame")
    axs[0, 1].imshow(v, cmap="gray")
    axs[0, 1].set_title("detect.whiteness")
    axs[0, 2].imshow(resp, cmap="magma")
    axs[0, 2].set_title("detect.top_hat")
    axs[1, 0].imshow(frame)
    axs[1, 0].set_title("detections")

    for ax, img, cmap in ((axs[1, 0], frame, None), (axs[1, 1], resp, "magma"), (axs[1, 2], frame, None)):
        if ax is not axs[1, 0]:
            ax.imshow(img, cmap=cmap)
        ax.plot(strict[:, 1], strict[:, 0], "o", mfc="none", mec="cyan", ms=7)
        ax.plot(relaxed[:, 1], relaxed[:, 0], "o", mfc="none", mec="yellow", ms=7)
        if hyps:
            a = np.linspace(0, 2 * np.pi, 200)
            ax.plot(cx + cr * np.cos(a), cy + cr * np.sin(a), "r-", lw=1)
            ax.plot(cx, cy, "r+", ms=10)
            ax.plot(endcap[1], endcap[0], "s", mfc="none", mec="magenta", ms=11, mew=1.5)
    if hyps:
        H, W = frame.shape[:2]
        for ax in (axs[1, 1], axs[1, 2]):
            ax.set_xlim(max(cx - 1.6 * cr, 0), min(cx + 1.6 * cr, W))
            ax.set_ylim(min(cy + 1.6 * cr, H), max(cy - 1.6 * cr, 0))
        axs[1, 1].set_title(f"top-hat, zoomed: {c['nslot']} of 8 slots filled")
        axs[1, 2].set_title("zoomed")
    for ax in axs.flat:
        ax.grid(False)
    save(fig, s["folder"], "14_video_detect")
    return frame_no, len(strict), len(relaxed), med_strict, med_relaxed, (hyps[0]["nslot"] if hyps else 0)


def endcap_dot(v, cy, cx, cr, scale):
    """For this figure only: the brightest spot within 0.6 r of the circle's centre, after a blur
    about the size of the dot. The tracker itself never looks for it."""
    blurred = ndimage.gaussian_filter(v, 2.0 * scale)
    yy, xx = np.mgrid[:v.shape[0], :v.shape[1]]
    blurred[np.hypot(yy - cy, xx - cx) > 0.6 * cr] = 0
    return np.unravel_index(np.argmax(blurred), v.shape)


# ---- per capture ---------------------------------------------------------------

def figures_for(path, folder, res=None):
    """Every step's figure for one capture, saved into folder. The video figures (11-14) need a track,
    12-13 a successful comparison with it, and 14 the video itself."""
    path = Path(path)
    res = res or run(path)
    log = res["log"]

    # Recompute the motion before the drift tilt, as run() does in its first step.
    quat0 = Rotation.from_quat(log["quat"], scalar_first=True).as_quat(scalar_first=True)
    world = motion.to_world(log["accel"], log["quat"], quat0)
    i, j = motion.stillest_window(log)
    bias = world[i:j].mean(axis=0)
    vel0, pos0 = motion.integrate(world - bias, log["dt"])

    track_csv = score.find_track(path, DATA / "tracked")
    s = dict(res=res, log=log, t=log["t"], lift=res["lift"], bounds=res["bounds"], impacts=res["impacts"],
             quat0=quat0, world0=world - bias, still=(i, j), bias=bias, vel0=vel0, pos0=pos0,
             offset=lifts.WRIST_OFFSET_M[res["lift"]], folder=folder, track_csv=track_csv,
             track=score.read_track(track_csv) if track_csv else None,
             video=DATA / "video" / f"{track_csv.stem}.mov" if track_csv else None)

    steps = [step_input, step_world, step_integrate, step_impacts, step_segment, step_drift_tilt, step_offset,
             step_detrend, step_axis, step_paths]
    if track_csv:
        steps.append(step_video_track)
    if res.get("vs_truth"):
        steps += [step_sync, step_compare]
    for step in steps:
        step(s)
    stats = step_video_detect(s) if s["video"] and s["video"].exists() else None
    print(f"{path.stem}: figures in {folder}")
    if stats:
        print(f"  frame {stats[0]}: {stats[1]} strict and {stats[2]} smeared detections, {stats[5]} of 8 slots on the "
              f"circle; clip medians {stats[3]:.0f} strict, {stats[4]:.0f} smeared")


if __name__ == "__main__":
    for name in sys.argv[1:] or EXAMPLES:
        stem = Path(name).stem
        figures_for(DATA / "raw" / f"{stem}.csv", OUT / stem)
