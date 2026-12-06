"""The watch's path against the video's, and the residuals, set by set in one window with pages.

python -m pipeline --compare [word ...] [--n N] [--per-page N] [--video-sign]
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

from pipeline import lifts
from pipeline.run import run

GRID = np.linspace(0.0, 1.0, 101)  # a 0-1 clock from the start of a rep to its end
SIGN = {False: "the watch's sign is its own, the video's comes from the camera side",
        True: "the watch's sign is the one the scorer chose to match the video (optimistic)"}


def resample(curve):
    """A rep's (fore-aft, height) curve on GRID."""
    clock = np.linspace(0.0, 1.0, len(curve))
    return np.column_stack([np.interp(GRID, clock, curve[:, i]) for i in range(2)])


def signs(v):
    """Multipliers for vs_truth's curves: (undo the scorer's flip, make the video's x point forwards)."""
    unflip = np.array([-1.0 if v["axis_flipped"] else 1.0, 1.0])
    side = np.array([-1.0 if v["camera_side"] == "left" else 1.0, 1.0])
    return unflip, side


def rep_curves(res, video_sign=False):
    """Each rep compared with video, from the watch and from the video, on GRID in cm (reps x GRID x 2).

    Forwards is the way the lifter faces. The watch's sign is its own (fore-aft points into
    the screen) and the video's comes from the camera side, so neither is taken from the other.
    With video_sign, the watch takes the sign the scorer chose to match the video instead.
    """
    v = res["vs_truth"]
    unflip, side = signs(v)
    reps = [r for r in v["per_rep"] if r["covered"]]
    return (np.array([resample(r["curve_pipeline"] * (side if video_sign else unflip)) for r in reps]) * 100,
            np.array([resample(r["curve_video"] * side) for r in reps]) * 100)


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def numbers(W, V):
    """How far apart the means of W and V are, and the median forwards gap row by row, with a flat line's."""
    w, v = W.mean(axis=0), V.mean(axis=0)
    return {"mean_fwd": rms(w[:, 0], v[:, 0]), "mean_height": rms(w[:, 1], v[:, 1]),
            "row_fwd": float(np.median([rms(a[:, 0], b[:, 0]) for a, b in zip(W, V)])),
            "row_flat": float(np.median([rms(0.0, b[:, 0]) for b in V]))}


def draw_path(ax, W, V, legend=True):
    """The mean path from the watch (blue) and the video (black) in bold, each row of W and V thin."""
    for a, b in zip(W, V):
        ax.plot(b[:, 0], b[:, 1], color="k", lw=0.8, alpha=0.2)
        ax.plot(a[:, 0], a[:, 1], color="tab:blue", lw=0.8, alpha=0.25)
    w, v = W.mean(axis=0), V.mean(axis=0)
    ax.plot(v[:, 0], v[:, 1], "k", lw=2.5, label="video")
    ax.plot(w[:, 0], w[:, 1], color="tab:blue", lw=2.5, label="watch")
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("forwards (cm)")
    ax.set_ylabel("height (cm)")
    if legend:
        ax.legend(fontsize=8)


def draw_through(ax, W, V, i):
    """Forwards (i = 0) or height (i = 1) through the rep, drawn as in draw_path."""
    pct = GRID * 100
    for a, b in zip(W, V):
        ax.plot(pct, b[:, i], color="k", lw=0.8, alpha=0.2)
        ax.plot(pct, a[:, i], color="tab:blue", lw=0.8, alpha=0.25)
    ax.plot(pct, V.mean(axis=0)[:, i], "k", lw=2.5)
    ax.plot(pct, W.mean(axis=0)[:, i], color="tab:blue", lw=2.5)
    if i == 0:
        ax.axhline(0, color="grey", ls="--", lw=1, label="flat line")
        ax.legend(fontsize=8)
    ax.set_xlabel("% of rep")
    ax.set_ylabel("forwards (cm)" if i == 0 else "height (cm)")


def draw_residuals(ax, W, V, legend=True):
    """Watch minus video through the rep, forwards and height: each rep thin, the mean bold."""
    pct = GRID * 100
    R = W - V
    for i, colour, label in ((0, "tab:purple", "forwards"), (1, "tab:orange", "height")):
        for r in R:
            ax.plot(pct, r[:, i], color=colour, lw=0.8, alpha=0.3)
        ax.plot(pct, R.mean(axis=0)[:, i], color=colour, lw=2.5, label=f"{label}, mean of the reps")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("% of rep")
    ax.set_ylabel("watch minus video (cm)")
    if legend:
        ax.legend(fontsize=8)
    return R


def grid_shape(n, wide=1.7):
    cols = max(1, min(n, int(np.ceil(np.sqrt(n * wide)))))
    return int(np.ceil(n / cols)), cols


def draw_set(ax, axr, res, W, V, reach, miss, legend=False):
    """One set's two panels: its path from the watch and the video, then watch minus video through the rep.
    reach and miss are the lift's shared forwards and residual ranges; a set that doesn't fit gets its own.
    The residual range is set by the mean, so a wild single rep runs off the panel rather than shrinking the rest."""
    n = numbers(W, V)
    name, lift = Path(res["path"]).stem, res["lift"]
    draw_path(ax, W, V, legend=legend)
    ax.set_aspect("auto")
    x_own, y_own = np.abs(np.concatenate([W[..., 0], V[..., 0]])).max(), 1.3 * np.abs((W - V).mean(axis=0)).max()
    x_lim, y_lim = max(x_own, reach.get(lift, 0.0)), max(y_own, miss.get(lift, 0.0))
    ax.set_xlim(-1.1 * x_lim, 1.1 * x_lim)
    ax.axvline(0, color="grey", ls="--", lw=0.8)
    ax.set_title(f"{name.rsplit('_', 1)[0]}\nper rep {n['row_fwd']:.1f} cm, flat line {n['row_flat']:.1f} cm",
                 fontsize=7.5)
    draw_residuals(axr, W, V, legend=legend)
    axr.set_ylim(-1.1 * y_lim, 1.1 * y_lim)
    own = x_own > reach.get(lift, 0.0) or y_own > miss.get(lift, 0.0)
    axr.set_title(f"mean residual {n['mean_fwd']:.1f} cm forwards,\n{n['mean_height']:.1f} cm height (rms)"
                  + (", own scale" if own else ""), fontsize=7.5)
    for a in (ax, axr):
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(7)
        a.yaxis.label.set_size(7)
        a.grid(alpha=0.3)
        if a.get_legend():
            for text in a.get_legend().get_texts():
                text.set_fontsize(6.5)


def compare(paths, video_sign=False, per_page=6):
    """Each set's path and residuals, per_page sets to a page of one window. Turn pages with the buttons,
    the arrow keys, n and p, or Page Up and Page Down."""
    results = []
    for p in paths:
        print(f"  {p.stem}", flush=True)
        results.append(run(p))
    skipped = [Path(r["path"]).stem for r in results if not r.get("vs_truth")]
    if skipped:
        print(f"not scored against video, left out: {', '.join(skipped)}")
    sets = sorted((r for r in results if r.get("vs_truth")),
                  key=lambda r: (lifts.LIFTS.index(r["lift"]), Path(r["path"]).stem))
    if not sets:
        print("nothing to compare")
        return None

    curves = [rep_curves(r, video_sign) for r in sets]
    # One forwards range and one residual range per lift, over every page, so sets of the same lift can be compared
    # by eye. Single-rep sets don't set them: a broken single would flatten every other panel.
    # The residual range follows each set's mean residual; single reps beyond it run off the panel.
    reach, miss = {}, {}
    for r, (W, V) in zip(sets, curves):
        if len(W) > 1:
            reach[r["lift"]] = max(reach.get(r["lift"], 5.0), np.abs(W[..., 0]).max(), np.abs(V[..., 0]).max())
            miss[r["lift"]] = max(miss.get(r["lift"], 2.0), 1.3 * np.abs((W - V).mean(axis=0)).max())

    print(f"\n{'set':40s} {'reps':>4s} {'means apart fwd':>15s} {'height':>6s} {'per rep fwd':>11s} {'flat line':>9s}")
    for r, (W, V) in zip(sets, curves):
        n = numbers(W, V)
        print(f"{Path(r['path']).stem:40s} {len(W):4d} {n['mean_fwd']:13.1f}cm {n['mean_height']:6.1f} "
              f"{n['row_fwd']:11.1f} {n['row_flat']:9.1f}")

    per_page = max(1, per_page)
    pages = [list(range(i, min(i + per_page, len(sets)))) for i in range(0, len(sets), per_page)]
    rows, cols = grid_shape(min(per_page, len(sets)), wide=0.85)  # each set takes two panels side by side
    for key in ("keymap.back", "keymap.forward"):  # the arrow keys turn pages here, not the toolbar's history
        plt.rcParams[key] = [k for k in plt.rcParams[key] if k not in ("left", "right")]
    fig = plt.figure(figsize=(14, 8.2), layout="constrained")
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("compare")
    state = {"page": 0, "axes": [], "buttons": []}
    title = ("Each set: the watch's path (blue) against the video's (black), then watch minus video through the rep "
             "(forwards purple, height orange).\nBold lines are means over the set's reps, thin lines single reps on a "
             "0-100% clock. Axes are the same for every set of a lift (the forwards axis is stretched),\nexcept where a "
             f"title says own scale. Forwards is the way the lifter faces: {SIGN[video_sign]}.")

    def draw(page):
        for ax in state["axes"]:
            ax.remove()
        state["page"] = page
        axs = fig.add_gridspec(rows, 2 * cols).subplots(squeeze=False)
        state["axes"] = list(axs.flat)
        for slot, k in enumerate(pages[page]):
            draw_set(axs[slot // cols, 2 * (slot % cols)], axs[slot // cols, 2 * (slot % cols) + 1], sets[k],
                     *curves[k], reach, miss, legend=slot == 0)
        for ax in state["axes"][2 * len(pages[page]):]:
            ax.axis("off")
        more = (f"\nPage {page + 1} of {len(pages)} ({len(sets)} sets): next with the button, the right arrow or n; "
                "previous with the left arrow or p.") if len(pages) > 1 else ""
        fig.suptitle(title + more, x=0.01, ha="left", fontsize=9.5)
        fig.canvas.draw_idle()

    def turn(step):
        draw((state["page"] + step) % len(pages))

    def on_key(event):
        if event.key in ("right", "n", "pagedown"):
            turn(1)
        elif event.key in ("left", "p", "pageup"):
            turn(-1)

    if len(pages) > 1:
        fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))  # a strip along the bottom for the buttons
        for x, label, step in ((0.80, "previous", -1), (0.89, "next", 1)):
            button = Button(fig.add_axes((x, 0.008, 0.08, 0.035)), label)
            button.on_clicked(lambda _, step=step: turn(step))
            state["buttons"].append(button)  # widgets stop working if nothing holds on to them
        fig.canvas.mpl_connect("key_press_event", on_key)
    draw(0)
    plt.show()
    return fig
