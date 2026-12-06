"""Find the white stickers on the plate in every video frame.

A sticker is a small, bright, unsaturated spot. A white top-hat (the frame minus
its grey opening) picks out spots smaller than the opening window; each peak must
then be brighter than the ring of pixels around it.
"""

import subprocess
from pathlib import Path

import numpy as np
from scipy import ndimage

# Sizes in pixels for a 640-pixel-high frame, scaled to the real height.
REF_HEIGHT_PX = 640.0
OPEN_SIZE = 7      # opening window, wider than a sticker
MERGE_PX = 3.0     # detections closer than this are the same sticker
CORE_PX = 2.0      # sticker core radius
RING_PX = 5.5      # outer radius of the surround the core must beat
SUBPIXEL_PX = 2    # half-width of the window for the sub-pixel centre


def probe(path):
    """Width, height and frame rate of a video."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.strip().split(",")
    num, den = out[2].split("/") # frame rate comes back as a fraction so must divide by denominator
    return int(out[0]), int(out[1]), float(num) / float(den)


def read_frames(path, chunk=64):
    """Yield RGB frames from ffmpeg, a chunk at a time."""
    w, h, _ = probe(path)
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", str(path), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, bufsize=10 ** 8)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size * chunk)
            n = len(buf) // size
            if n == 0:
                break
            yield np.frombuffer(buf[:n * size], np.uint8).reshape(n, h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def subpixel(resp, ys, xs, r):
    """Refine each peak to the response-weighted centre of the window around it."""
    H, W = resp.shape
    out = np.empty((len(ys), 2), np.float32)
    for i, (y, x) in enumerate(zip(ys, xs)):
        # take a window of length r around the peak, trimmed if it runs off of frame
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        w = resp[y0:y1, x0:x1].astype(np.float64)
        # subtract the dimmest
        w = w - w.min()
        s = w.sum()
        # if sum is 0, return whole-pixel position
        if s <= 0:
            out[i] = (y, x)
            continue
        # average the pixel coordinates, weighted by brightness
        gy, gx = np.mgrid[y0:y1, x0:x1]
        out[i] = ((w * gy).sum() / s, (w * gx).sum() / s)
    return out


def sector_contrast(v, ys, xs, r_in, r_out, n_sectors=8):
    """Core brightness minus the brightest ring sector (blob) and the third brightest (smear).

    A sticker beats every sector around it. One smeared by motion is bright in
    the two sectors along its streak, so it only beats the third.
    """
    H, W = v.shape
    # setup a patch of pixels that are k pixels from center
    k = int(np.ceil(r_out))
    dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
    rad = np.hypot(dy, dx)
    # core is all pixels within rad distance
    core = rad <= r_in
    # ring is everything not in core but within r_out distance
    ring = (rad > r_in) & (rad <= r_out)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
    # setup 8 sectors, each 45deg
    sectors = [ring & (ang >= s * 360 / n_sectors) & (ang < (s + 1) * 360 / n_sectors)
               for s in range(n_sectors)]

    # a sticker is surrounded by dark plate so it should beat every slice and pass blob
    # a motion-blurred sticker will have smears through two sectors (on opposite sides) so subtracting the third brightest should be the plate
    blob = np.zeros(len(ys), np.float32)
    smear = np.zeros(len(ys), np.float32)
    for i, (y, x) in enumerate(zip(ys, xs)):
        # if patch runs off of frame, skip it
        if y - k < 0 or y + k + 1 > H or x - k < 0 or x + k + 1 > W:
            continue
        patch = v[y - k:y + k + 1, x - k:x + k + 1]
        c = patch[core].mean() # core brightness
        means = sorted((patch[s].mean() if s.any() else 0.0) for s in sectors) # average of each of the slices, dimmest to brightest
        blob[i] = c - means[-1]
        smear[i] = c - means[-3]
    return blob, smear


def whiteness(rgb):
    """Brightness with anything coloured dimmed (white stays near 1), and the saturation."""
    f = rgb.astype(np.float32) / 255.0
    v = f.max(2)
    sat = np.where(v > 1e-6, (v - f.min(2)) / np.maximum(v, 1e-6), 0.0)
    # multiplying brightness by 1 - sat scales the brightness down of any coloured pixels
    return v * (1.0 - sat), sat


def top_hat(v, height_px):
    """The image minus its grey opening: keeps bright spots smaller than the opening window."""
    size = int(round(OPEN_SIZE * (height_px / REF_HEIGHT_PX))) | 1 # make the window size odd
    # grey opening slides a window over the image, takes the darkest in each window and then the brightest of those
    # bright features smaller than the window are erased
    # returning image minus opening leaves only the bright features smaller than the window
    return v - ndimage.grey_opening(v, size=size)


def detect_frame(rgb, max_dets=80, min_resp=0.04, max_relaxed=60):
    """Sticker candidates in one frame.

    Rows are (y, x, blob, whiteness, response, relaxed). Strict detections
    (relaxed = 0) come first, best first; relaxed ones are the smeared extras.
    """
    scale = rgb.shape[0] / REF_HEIGHT_PX
    merge_px = MERGE_PX * scale

    v, sat = whiteness(rgb)
    resp = top_hat(v, rgb.shape[0])
    # pixels that are the brightest in a 3x3 area and greater than 0.04 (removing background)
    peak = (resp == ndimage.maximum_filter(resp, size=3)) & (resp > min_resp)
    ys, xs = np.nonzero(peak)
    if len(ys) == 0:
        return np.zeros((0, 6), np.float32)

    # Keep the strongest few hundred peaks before the slower per-peak checks.
    r = resp[ys, xs]
    pre = min(len(ys), max(max_dets * 4, 400))
    keep = np.argpartition(-r, pre - 1)[:pre]
    ys, xs, r = ys[keep], xs[keep], r[keep]

    # find possible stickers
    blob, smear = sector_contrast(v, ys, xs, CORE_PX * scale, RING_PX * scale)
    yx = subpixel(resp, ys, xs, max(1, int(round(SUBPIXEL_PX * scale))))

    def dedup(order, cap, taken):
        chosen, pts = [], list(taken)
        for i in order:
            # measure the distance to each already taken position, if it is closer than merge_px to a point, skip it
            if all(np.hypot(*(yx[i] - q)) > merge_px for q in pts):
                chosen.append(i)
                pts.append(yx[i])
            # stop when cap points are reached
            if len(chosen) >= cap:
                break
        return np.array(chosen, int), pts

    by_blob = np.argsort(-blob)
    strict, taken = dedup(by_blob[blob[by_blob] > 0], max_dets, [])
    relaxed, _ = dedup([i for i in np.argsort(-smear) if smear[i] > 0 and blob[i] <= 0], max_relaxed, taken)

    # strict prioritised more than relaxed
    idx = np.concatenate([strict, relaxed]) if len(relaxed) else strict
    # 1 for strict, 0 for relaxed
    flag = np.concatenate([np.zeros(len(strict)), np.ones(len(relaxed))])
    return np.column_stack([yx[idx, 0], yx[idx, 1], blob[idx], 1.0 - sat[ys[idx], xs[idx]], r[idx],
                            flag]).astype(np.float32)


def detect_clip(path, cache_dir=None):
    """Detections for every frame, the frame rate and the frame shape.

    With cache_dir, detections are saved to (and later read from) <cache_dir>/<stem>.npz.
    """
    path = Path(path)
    cache = Path(cache_dir) / f"{path.stem}.npz" if cache_dir else None
    if cache and cache.exists():
        z = np.load(cache)
        flat, off = z["flat"], z["off"]
        return [flat[off[i]:off[i + 1]] for i in range(len(off) - 1)], float(z["fps"]), tuple(z["shape"])

    w, h, fps = probe(path)
    dets = [detect_frame(frame) for chunk in read_frames(path) for frame in chunk]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        off = np.concatenate([[0], np.cumsum([len(d) for d in dets])])
        np.savez_compressed(cache, flat=np.concatenate(dets).astype(np.float32),
                            off=off.astype(np.int64), fps=fps, shape=(h, w))
    return dets, fps, (h, w)


def strict_points(d, max_dets=80):
    d = np.asarray(d, float)
    return d[d[:, 5] == 0][:max_dets, :2]


def all_points(d, max_dets=80, max_relaxed=60):
    d = np.asarray(d, float)
    strict = d[d[:, 5] == 0][:max_dets, :2]
    relaxed = d[d[:, 5] == 1][:max_relaxed, :2]
    return np.concatenate([strict, relaxed]) if len(relaxed) else strict
