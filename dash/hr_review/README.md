# Heartbeat review

One page for adding and removing heartbeats on full-resolution ECG after step 05, with a small
model that learns from your edits, plus step 05's broad-bandpass and smoothed detection signals. This replaces the review parts of `dash/peak_detect_app/app_staged.py`
and Streamlit pages 6–8. Detection tuning stays in `dash/peak_detect_app/app.py`.

```bash
cd pyologger   # from the EcoViz_DiveDB checkout
../venv/bin/python dash/hr_review/hr_review_app.py            # then open http://127.0.0.1:8503
```

Pick a **dataset** and then a **deployment** in the top bar and press **Load**. Only deployments with
`outputs/data.pkl` are listed. The first load after a pipeline run reads data.pkl (minutes for a large
record such as Music, about 14 GB) and writes a fast cache next to it (`outputs/hr_review_cache.npz` +
`hr_review_cache_events.pkl`, about 0.5 GB for Music: ECG, depth, events). Later loads take seconds.
The cache is tied to data.pkl's size and timestamp, so it rebuilds itself whenever data.pkl changes.
Optional flags:

* `--dataset <id> --deployment <id>` preselects and auto-loads a deployment.
* `--model path/to/heartbeat_model_*.joblib` seeds the beat model from an earlier review.
* `--port 8503` sets the port.

Run it with the root `EcoViz_DiveDB/venv` and with `pyologger/` as the working directory.
The deployment must have completed step 05, so that heartbeat events exist.

## Layout

Four stacked rows: the **ECG** with beat markers, step 05's **broad bandpass**, the **smoothed detection signal** step 05 finds peaks on (`|narrow BP|` → spike removal →
Bartlett smoothing → sliding-window normalization, dotted line = `PEAK_HEIGHT`) and **HR**. The two
filter rows are recomputed for the visible window with this deployment's step-05 settings (including
per-chunk overrides) through `peak_detect.filter_stages`, the same code step 05 runs. They are shown
for windows of 3 min or less. The top three rows share one time axis; the HR row has its own (below).

The ECG row shows a zero-phase **1 Hz high-pass** of the ECG by default (it removes baseline wander);
untick **1 Hz high-pass ECG (display)** in the Review card for the raw signal.
**Markers in a lane above the ECG** (on by default) puts every ECG-row marker on one line, 10 % of
the visible ECG range above its highest point, which is easier to scan; untick it to put markers back
on the R peaks. The filter-row dots always sit on their signals. It is computed once at
load for the whole record and only changes what is drawn: the beat model, click snapping and the two
filter rows always use the raw ECG.

The two filter rows carry a small dot at every beat in view, on the signal at that time, in the
marker colours (● kept, × rejected / removed). A beat with both an auto and a manual mark gets two
dots, the manual one stacked just above the auto one.
A thin vertical line follows the cursor across all four rows. Grey shading marks ECG that was blanked
at import (corrupted raw pages); red shading marks ECG QC-unusable spans; light green marks reviewed
pages.

The **HR** row at the bottom (with **depth** on its right-hand axis, reversed, and dives shaded) has its own time axis, 5× wider than the rows above and centred on the
same moment, so you see the beats in view in the context of the beats around them. The shaded band
in the HR row is the stretch shown above it; dashed lines run from the edges of the view down to the
band, and the HR row has its own tinted background and time labels. The cursor line is drawn at the
same instant in both scales. Dives are found from depth relative to a rolling surface level (the 5th
percentile over 30 min, so a sensor that reads ~13 m at the surface, like Music's, still works): at
least 2 m below it for at least 10 s, using step 01's `find_dives`.

Behind the HR line, a thick **cyan manual-HR line** shows heart rate from verified intervals only:
RRs whose two beats are both manual (confirmed auto beats or beats you added). It breaks wherever an
unchecked beat sits between manual ones, so it grows as you confirm (click / K / A brush) or remove
beats, and shows what the manually derived HR will be built from. The HR row's y axis is scaled to
the bulk of the data (1.4 × the 95th percentile, capped at `MAX_HR_BPM`), so a few double-counted
beats don't flatten it; spikes above that are clipped.

Beat markers come in two layers so you can see where your review agrees with the detector: the
**auto** mark (green ○ accepted, teal ○ gap fill, red × rejected) and, on top, the **manual** mark
(larger blue ◯ kept, pink ✕ removed). A beat you confirmed that the detector also accepted shows the
blue ring around the green one; a manual-only beat shows the blue ring alone.

The depth overview at the top marks every 10 s stretch that holds a manually kept beat with a thick
**cyan dot** on the depth profile (updated after each edit), so you can see where the ECG has been
checked. The green bar along the top edge marks spans you marked reviewed (Space).

## Controls

The sidebar has five cards: **Review** (page through the record), **Changes**, **Keys** (the table
below in short, plus the marker legend), **Beat model** and **data.pkl**. The ⌨ badge in
the top bar turns yellow when a text field (e.g. a dropdown's search box) is taking your keystrokes;
**Esc** or a click on the plot gives them back.

Hover the ECG: the nearest beat gets a bold ring in its colour, and a hint next to the cursor says
what a click or key would do to it. Over empty ECG the ring shows the R peak a click would add.

**Editing beats** (applied in the browser at once, then synced to the server in the background)

| Key | Does |
|---|---|
| click a beat | cycles: auto-kept → **manual kept** (confirmed) → **removed** → manual kept … |
| click empty ECG | add a beat at the ringed R peak (best model score within ±0.25 s) |
| **K** | accept / confirm the hovered beat (rejected beat, unconfirmed auto beat, or model ◇) |
| **M** | remove the hovered beat |
| **J** / **L** | nudge the hovered beat to the previous / next peak (up to 0.3 s; it becomes a manual beat) |
| hold **A** | confirm brush: a green circle follows the cursor and every auto-accepted (green) beat it touches, on the ECG row or the filter rows, turns manual at once; releasing A saves the stroke as one edit (one undo). **[** / **]** shrink / grow the brush |
| **Z** | undo |

**Moving through the record**

| Key | Does |
|---|---|
| **Space** | confirm every unmarked kept beat on the page as a manual beat (they turn blue; beats inside ECG-unusable spans are skipped), mark the page reviewed and open the next one. The new page keeps a sliver of the old one at its left edge (15 % of the window, widened to show the last two kept beats, at most half) and a dashed **new ▸** line marks where unseen data starts |
| **Shift+Space** | previous page (nothing marked) |
| **G** / ⏭ button | pick up where I left off: from the view's left edge, follow the run of manual beats (ECG-unusable stretches count as done) to its end and open a page there |
| click the HR row | jump to that time, if it is off the current page |
| **← / →**, two-finger swipe | pan half a window |
| **1 / 2 / 3** | window 10 s / 30 s / 2 min; click the overview to jump |
| **=** / **-** | temporary zoom to 5 s centred on the cursor / back to exactly the previous view (zooms stack) |

**ECG you cannot score**

| Key | Does |
|---|---|
| **U** … **U** | mark ECG unusable from the first press to the second (a dashed red line holds the start; **Esc** cancels) |
| **U** on a suggested gap | accept step 05's suggested gap (light red, `QC_unusable_ecg`) as ECG unusable |
| **Shift+U** | remove the ECG-unusable span under the cursor |

ECG-unusable spans are saved as `heartbeat_manual_unusable` state events with the annotations, drawn
in red with a dotted border, break the cyan manual-HR line, and are skipped by Space and G.

**Saving**

| Key | Does |
|---|---|
| (automatic) | annotations autosave on every Space and G, and 30 s after any other change |
| **S** | save annotations now: writes `01_raw-data/{deployment}_01_GUI_Notes.xlsx` (small; data.pkl is not touched) |
| **C** / Copy button | copy the change list to the clipboard and save annotations |
| **Rewrite data.pkl with annotations** (button at the bottom) | copy the annotations into data.pkl's `event_data`, without a backup copy. Only needed before running pipeline steps on data.pkl (e.g. step 05's `manually_derived_hr`, step 06 export) |

The flag queue (N / P), whole-record model scan, Y and modebar box-select were removed; the beat model
still ranks peaks for click-to-add and draws ◇ / doubtful rings, and **Save model** keeps it.

## Changes list

The **Changes** card lists every beat you changed (newest first): when you edited it, the beat time,
and what happened, e.g. `added (click snapped +12 ms)`, `moved from 14:21:15.550 (+190 ms)`,
`accepted rejected beat`, `removed auto beat`. **C** copies it to the clipboard. The list is read
back from the GUI notes file each time the deployment is loaded.

## What gets saved

* Every edit is journalled to `outputs/heartbeat_review_journal.pkl` (debounced to once a second).
* **S** (and **C**) save the **annotations**: the full manual layer in
  `01_raw-data/{deployment}_01_GUI_Notes.xlsx`. It lives next to the raw data, not in `outputs/`, so
  it survives deleting `outputs/` and regenerating data.pkl: `DataReader.import_notes` re-attaches it
  in step 00, as it does for mini-dash edits.
  * `heartbeat_manual_ok`: every kept beat inside a reviewed span, plus every beat you added or confirmed
  * `heartbeat_manual_reject`: every beat you removed
  * `heartbeat_manual_reviewed`: reviewed spans (state events with a duration)
  * `heartbeat_manual_unusable`: ECG-unusable spans (state events with a duration)
  * Only the `heartbeat_manual_*` rows are rewritten; rows for other keys (e.g. mini-dash breaths) are kept.
    `short_description` is `HR review: <change>` and `long_description` is `edited <time>`.
  * Beats already in the hand-written `{deployment}_00_Notes.xlsx` are not repeated. A `00_Notes` beat
    that you removed or moved gets a `deleted=True` row, so a reprocess drops it.
* **Loading** takes the auto beats from data.pkl and the manual layer from the newest annotations:
  unsaved journal edits if the journal is newer than the annotations file, else the annotations file
  (read exactly as step 00 would), else data.pkl. Annotations therefore never need data.pkl rewritten,
  and re-running step 05 (new auto beats) keeps every manual mark.
* **After a step-05 re-run**, loading marks as removed (one undo step, reported in the status line) the
  auto beats that landed in ECG you had already checked: unmarked kept beats inside reviewed pages or between
  two manual beats one interval apart, and any auto beat closer than `MIN_RR_SEC` to a beat you placed
  (a re-detection that drifted off your confirmed beat). Without this they show up as HR spikes.
* **Rewrite data.pkl with annotations** replaces data.pkl's manual layer (temp file, then swapped in:
  the disk briefly needs room for a second data.pkl; no backup is kept). Step 05 never overwrites these
  keys. Its `manually_derived_hr` channel is HR between consecutive `heartbeat_manual_ok` beats in
  data.pkl; unlike the cyan manual-HR line it does not break at unchecked beats (any RR up to
  `60 / MIN_HR_BPM + 1` s).

## The beat model

`pyologger/process_data/beat_model.py` uses logistic regression on 5 features per candidate peak:
template correlation, prominence, RR before and after (relative to the local median), and amplitude
relative to nearby beats.

* **Labels.** Positives are your ok beats and the kept beats in reviewed spans. Negatives are your
  removed beats and the auto-rejected beats you left rejected in reviewed spans.
* **When it trains.** It retrains in the background every 5 edits and whenever you mark a view reviewed. Until there
  are 15 labels of each class, a fixed heuristic does the scoring instead.
* **How it is used:**
  1. It ranks candidate peaks when you click.
  2. It draws ◇ on missed beats it believes in (p > 0.8) and a yellow ring on kept beats it doubts (p < 0.2).
  3. **Scan whole record** adds those cases to the flag queue (N / P). It changes no beats, and the
     flags are not saved: rescan after reloading or after a lot of edits.
* **Save model** writes a `.joblib` file with the template, polarity, scaler, coefficients and
  training counts. Pass it with `--model` to seed review of another recording.
