# barpath v2

Reconstructs a barbell's path from an Apple Watch worn during a lift, and scores it against the path tracked from
video of the same set.

v1 (https://github.com/Chidloski/barpath) was my first project built mainly with AI coding agents. It worked, but
most of its code was experiments, figures and checks that the final pipeline never ran. v2 is my rebuild of it. It
keeps only what the pipeline uses and gives the same outputs as v1 on every capture, apart from deliberate changes,
each listed with its reason under Tests.

## Layout

```
watchapp/         Xcode project: watch app that records Core Motion at 100 Hz, phone app that receives the CSV
data/
  raw/            41 watch captures (bench, squat, deadlift)
  video/          33 videos of those sets (not in the repo: about 600 MB)
  tracked/        bar path from video for 39 of the captures (6 of their videos are no longer on disk)
  non_gym_tests/  4 test recordings made outside the gym (not used by the pipeline)
  machine_raw/    2 m_row captures (not used by the pipeline)
pipeline/         watch data -> bar path per rep -> score against video
video_tracking/   video -> bar path (data/tracked/*.csv)
figures/          a figure for each step, and the windows python -m pipeline opens
tests/            parity with v1's outputs, and checks of single steps
```

## Pipeline

`python -m pipeline` runs every capture in `data/raw` and prints a summary of each.

1. `load.py`: read the CSV. Core Motion gives acceleration with gravity removed, in g, with the opposite sign.
2. `motion.py`: rotate into a world frame with z up, subtract the bias measured in the stillest second at the start,
   integrate twice.
3. `segment.py`: split the set into reps. Deadlifts use the floor impacts (only deadlifts are searched for them, as a
   bench re-rack can look like one). Otherwise it finds the upward lobes of the vertical velocity, drops those
   that move too much sideways, keeps the group that look alike and widens each into a full rep.
4. `correct.py`:
   - fit a slowly growing tilt of the attitude that makes the reps line up best, then integrate again. It is capped
     at 0.10°/s, and the summary warns if the cap is reached (no capture reaches half of it);
   - move from the watch to the bar;
   - remove drift from each rep, using the fact that each rep starts and ends in the same place. Bench and squat
     also assume the same horizontal velocity at both ends, which removes a parabola rather than a line from world x
     and y.
5. `project.py`: choose the fore-aft axis from the watch's attitude and project each rep onto (fore-aft, vertical).
   The set is marked low confidence if the reps spread more than 20 cm horizontally in any direction (drift), or if
   the axis had to fall back to PCA and the path is too round to pin it down.
6. `score.py`: sync the video and watch clocks, then compare each rep with the video.
   - Deadlifts: floor impacts matched to landings in the video, in order. A landing is where the bar stops falling
     after coming within 5 cm of the floor. Both clocks count real seconds, so only an offset is fitted. Refused if
     the landings and impacts disagree by more than 50 ms rms.
   - Bench and squat: cross-correlation of vertical velocity, checked against the steadiest moment of each rep
     (near the bottom, close enough to catch a sync a whole rep out).
   - A set isn't scored if the number of reps found differs from the filename.
   - It reports horizontal and vertical rms error per rep, and the same error for a null model with no fore-aft
     motion at all. Both paths are measured from the rep's start. A shape-only error compares them after sliding
     one to overlap the other best, so it leaves out where the path sits; it is about half the main error.

`lifts.py` holds the per-lift constants (wrist-to-bar offset, range of motion, fore-aft angle).

Other ways to run it (from this folder, not from inside `pipeline/`; on a Mac `python` may be `python3`):

```
python -m pipeline capture                  its summary and one window of figures (--no-plot: summary only)
python -m pipeline a b ...                  summaries only
python -m pipeline --in-depth [lift]        the same window for a random capture with video
python -m pipeline --compare [word ...]     one panel per set, watch path against video path, for the captures whose
                                            names contain every word; --n N picks a random N of them, --seed fixes it
```

A capture can be a path or just its name in `data/raw`, with or without `.csv`. The safety-bar squats (`ssb` in the
name) hold the wrist differently, so they are left out of the summary of every capture, `--in-depth` and `--compare`
unless named, or unless `ssb` is one of the words (`lifts.SET_ASIDE`). The one deadlift done with straps is left out
the same way (`lifts.SET_ASIDE_CAPTURES`). The window for one capture
(`figures/capture.py`) has the tracked path drawn on a frame of the video, the reps found on the bar's height
against time, each rep's path from the watch, the mean rep from the watch against the video's, and the
residuals (watch minus video) for each rep with their mean.

Comparisons put each rep on a 0-100% clock. Forwards is the way the lifter faces. The watch keeps its own sign and
the video's comes from the camera side; `--video-sign` gives the watch the sign the scorer took from the video
instead, as the summaries do. `--compare` draws each set's path and its residuals, single reps and their mean; sets are never averaged
together. It shows 6 sets to a page (`--per-page N`); turn pages with the buttons, the arrow keys, or n and p.

## Video tracking

Each plate has 8 white stickers on a circle. `python -m video_tracking [video.mov ...]` tracks the stickers and
writes `data/tracked/<name>.csv`. It skips clips that are already tracked unless you pass `--force`. The videos
aren't in the repo, but the tracks made from them are, so everything else runs without them.

1. `detect.py`: find small, bright, unsaturated spots in every frame (ffmpeg decodes the video).
2. `circles.py`: find circles of stickers in a frame, using a Hough transform plus a check that the stickers sit
   45 degrees apart.
3. `seed.py`: find circle sizes that recur across 48 sample frames and score the track each one gives.
4. `follow.py`: follow a circle frame by frame from several start frames, and search the whole frame again after a
   few misses.
5. `clean.py`: drop frames that jump faster than free fall or fit badly, and glitches: runs of up to 0.2 s more
   than 15 cm off a path that is smooth either side of them (the tracker briefly on another object). Then bridge
   short gaps and smooth.
6. `track.py`: convert pixels to metres using the known sticker-circle size, and write the CSV.

## Running

Needs Python 3.10 or later, the packages in `requirements.txt`, and ffmpeg for video tracking. matplotlib is only
for the figures. On Python 3.10.0 itself pytest crashes with an internal error (a dataclass bug in that release),
so use a newer Python to run the tests.

```
pip install -r requirements.txt
python -m pipeline
python -m pytest tests
```

## Tests

`tests/test_parity.py` runs the pipeline on all 41 captures and compares the results with v1's, saved in
`tests/reference/`. Rep boundaries must match exactly, and paths and scores to 1e-9. The largest difference is
about 1e-14 m.

The exception is bench and squat. v1 removed a parabola from world x, on bench only. v2 removes one from x and y,
because the direction of world x is arbitrary, and on squat too, because without it 4 of 9 squat sets came out
backwards. So bench world y, squat world x and y, and the numbers made from them (the horizontal scores, axis ratio,
and on squat the fore-aft sign) are not compared; everything else is. Confidence isn't compared on any lift: v1 also
marked sets whose PCA axis was uncertain when it wasn't the axis used, and sets that moved less than 5 cm.

The deadlift scores against video aren't compared either, because v2 syncs deadlifts differently. v1 took a landing
as the frame the bar passed 5 cm, about one frame before the plates hit, and fitted a clock-rate slope as well as an
offset. v2 takes the frame the bar stops falling and fits only the offset. It also compares a rep that runs past the
end of the video by up to one frame, which deadlift reps often do, since they end at the landing; v1 left out 1 of
the 51 deadlift reps for that. The median deadlift vertical error went from 2.95 to 2.44 cm, and horizontal from 2.86
to 2.91 cm.

v2 also finds different reps in three captures (`DELIBERATE` in the test, so not compared). It finds all 4 in
`squat_140x4_2_20260813`, where v1 found 2, and 1 in two singles where v1 found 2. That 1 is right for
`squat_170x1_20260820`, but for `deadlift_210x1_20260815` it is the rebound after the landing, not the lift, and the
pipeline warns that it has no floor impact inside it. v2 has no track for two captures whose tracks were of the wrong
video (`TRACK_REMOVED`), and reports the bench and squat clock offset as video minus watch, the same way round as
deadlift. v1 had it the other way round.

The other tests check single steps:

- `test_reps.py`: the number of reps found matches the filename on every capture.
- `test_correct.py`: the drift-tilt cap keeps the tilt's direction and warns, and no capture reaches it.
- `test_project.py`: the low-confidence label marks exactly the three sets that drifted more than 20 cm.
- `test_sync.py`: the deadlift sync puts a landing where the bar stops falling and refuses bad fits (on made-up
  events, as no capture trips the limits), and only the 2-rep bench set is synced without the bottoms check.
- `test_compare.py`: the comparison figures' helpers, which captures are set aside, and that only the two known
  captures come out backwards for the camera side.

`tests/test_tracking.py` re-tracks one clip from its video and checks it against the saved track (about two
minutes; skipped when the video isn't on disk). The tracker was also checked against v1's on six clips, two per
lift, including a variable-frame-rate squat and one filmed from the left: identical output on every frame.

`tests/test_clean.py` checks the glitch rule, which v1 didn't have. v1's jump rule caught only one-frame spikes; on
a longer glitch it dropped the first bad frame and the first good one after it, and bridging spread the rest. Three
saved tracks were re-cleaned from their raw columns with the rule, so they now differ from v1's, and the parity test
doesn't compare the numbers made from those tracks alone (`RECLEANED`):
`deadlift_160x5_2_20260815` (frame 1108), `deadlift_180x3_20260825` (364, 376) and `squat_170x1_20260813`
(419-421, 432). Their largest rep errors drop: rep 4 of `deadlift_160x5_2` vertical max 11.3 to 6.0 cm, rep 1 of
`deadlift_180x3` horizontal max 13.7 to 6.4 cm (the squat is a single, so it isn't scored). The deadlift medians
above don't change. The test also checks that the rule finds no other glitches in the saved tracks: in particular it
leaves deadlift landings alone, which are real corners up to about 12 cm off a smooth path.

## Figures

`python -m figures.steps [capture ...]` saves a figure for each step, by default for one capture per lift
(`bench_90x4_20260824_140300`, `squat_140x4_1_20260813_111843`, `deadlift_160x6_20260825_121430`), into
`figures/out/<capture>/`. Each title names the functions involved. Figures 1-10 follow the pipeline, 11-13 the
scoring against video, and 14 shows sticker detection on one video frame (it needs the video on disk).
`figures/capture.py` and `figures/compare.py` draw the windows `python -m pipeline` opens.

## Known issues

- Variable-frame-rate videos: ffmpeg pads them to the nominal frame rate by repeating frames. For example,
  `squat_135x4_1` has 3,446 repeats in 4,924 frames.
- The fore-aft sign is taken from the video for each set, so the horizontal scores are optimistic. The summary warns
  when that sign is the wrong one for the side the camera is on, on every lift. It fires on two captures today:
  `squat_ssb_110x4_1` and the strapped deadlift.
- Deadlift plate size: the tracker uses 0.425 m, but v1's capture notes said 0.445 m. Needs measuring.
- When two start frames track the same frame, the fit with more stickers wins, with no check that it continues the
  path. This causes some of the jitter in the tracks.
- The fit error compares each sticker with the mean of the ellipse's two semi-axes, so a plate seen at an angle
  counts as error.
- Four tracker problems, left for one re-track of every clip, since fixing any of them ends the match with v1's
  tracker:
  - `detect.py` keeps the 400 strongest spots per frame whatever the frame size, so on the 1280-high clips some real
    stickers are dropped when the bar moves fast.
  - Pixels are converted to metres with the radius of the circle the track started from, not the radius it then
    fitted. On four clips these differ by 2.7-5.2% (`deadlift_160x6_20260825`, `bench_spoto_95x5_1`,
    `bench_spoto_95x5_2`, `bench_90x4`). Which is right isn't settled until the plates are measured.
  - `follow.fit_ellipse` always fails with exactly 5 stickers (`np.linalg.svd` with `full_matrices=False` drops the
    solution), so those frames fall back to `lattice_centre`: 0.1% of bench frames, 4.6% on a fast deadlift.
  - `seed.ring_blob` measures sticker contrast on the circles found in the 48 sample frames, not on the circle that
    was tracked, so on bench it barely tells the stickers from other bright spots.
- 6 of the 39 tracks can't be regenerated because their videos aren't on disk.
- At 30 fps a 5-frame gap spans exactly the 0.2 s bridging limit, so whether it is filled comes down to rounding in
  the frame times. Re-cleaning `deadlift_160x6_20260825` from its CSV fills frames 641-645, which the saved track
  left blank.
- Two captures have no track: `deadlift_170x4_3_20260808` and `bench_spoto_80x5_2_20260820`. Their tracks were of
  another set's video, so they were removed.
