/* Trackpad / keyboard navigation for the main timeseries (#graph) in the peak review app.
 *
 *   two-finger swipe left/right  -> pan time (vertical swipes keep scrolling the page)
 *   pinch (ctrl+wheel on macOS)  -> zoom time around the pointer; y-axes never change
 *   ArrowLeft / ArrowRight       -> pan 10% of the visible span (Shift: 50%)
 *   PageUp / PageDown            -> pan one full span left / right
 *   Shift held while releasing a settings slider -> snap to a round 1-2-3-5 value
 *
 * Plotly's own scrollZoom is off (app.py), so wheel input never rescales y. Every date x-axis
 * gets the same range (the subplots share x), the view stays inside the loaded run window
 * (use Prev/Next window to move on), and relayouts are throttled so plotly-resampler keeps up.
 */
(function () {
  const GRAPH_ID = "graph";
  const THROTTLE_MS = 70;
  let hovering = false;
  let pending = null;   // [lo, hi] in axis linear units (ms) waiting to be applied
  let timer = null;

  function plotDiv() {
    const host = document.getElementById(GRAPH_ID);
    return host ? host.querySelector(".js-plotly-plot") : null;
  }

  function dateAxes(gd) {
    const fl = gd && gd._fullLayout;
    if (!fl) return [];
    return Object.keys(fl).filter((k) => /^xaxis\d*$/.test(k) && fl[k].type === "date" && fl[k]._length > 0);
  }

  function currentRange(gd, ref) {
    const ax = gd._fullLayout[ref];
    return [ax.r2l(ax.range[0]), ax.r2l(ax.range[1])];
  }

  function apply(gd) {
    timer = null;
    if (!pending || !window.Plotly) return;
    const axes = dateAxes(gd);
    if (!axes.length) return;
    const ref = gd._fullLayout[axes[0]];
    const update = {};
    const lo = ref.l2r(pending[0]);
    const hi = ref.l2r(pending[1]);
    // Ranges only: an "xaxisN.autorange" key makes plotly-resampler skip the update, so the
    // view would move without loading the samples for the new range.
    axes.forEach((name) => {
      update[name + ".range[0]"] = lo;
      update[name + ".range[1]"] = hi;
    });
    pending = null;
    window.Plotly.relayout(gd, update);
  }

  // Loaded data extent: the range slider spans the whole run window.
  function bounds(gd) {
    const fl = gd._fullLayout;
    for (const name of dateAxes(gd)) {
      const rs = fl[name].rangeslider;
      if (rs && rs.visible && rs.range) return [fl[name].r2l(rs.range[0]), fl[name].r2l(rs.range[1])];
    }
    return null;
  }

  // Keep the view inside the loaded window: pans stop at the edges, zoom-out stops at the full window.
  function clampRange(gd, range) {
    const b = bounds(gd);
    if (!b) return range;
    let [lo, hi] = range;
    const full = b[1] - b[0];
    if (hi - lo >= full) return b.slice();
    if (lo < b[0]) { hi += b[0] - lo; lo = b[0]; }
    if (hi > b[1]) { lo -= hi - b[1]; hi = b[1]; }
    return [lo, hi];
  }

  function schedule(gd, range) {
    pending = clampRange(gd, range);
    if (!timer) timer = setTimeout(() => apply(gd), THROTTLE_MS);
  }

  function baseRange(gd, axes) {
    return pending ? pending.slice() : currentRange(gd, axes[0]);
  }

  function pan(gd, fraction) {
    const axes = dateAxes(gd);
    if (!axes.length) return;
    const [lo, hi] = baseRange(gd, axes);
    const shift = (hi - lo) * fraction;
    schedule(gd, [lo + shift, hi + shift]);
  }

  function onWheel(e) {
    const gd = plotDiv();
    if (!gd || !gd.contains(e.target)) return;
    const axes = dateAxes(gd);
    if (!axes.length) return;
    const ref = gd._fullLayout[axes[0]];
    const [lo, hi] = baseRange(gd, axes);
    if (e.ctrlKey) {
      // Pinch: zoom time only, anchored at the pointer.
      e.preventDefault();
      const px = e.clientX - gd.getBoundingClientRect().left - ref._offset;
      const anchor = lo + (hi - lo) * Math.min(Math.max(px / ref._length, 0), 1);
      const factor = Math.exp(e.deltaY * 0.01);
      schedule(gd, [anchor - (anchor - lo) * factor, anchor + (hi - anchor) * factor]);
      return;
    }
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      // Horizontal two-finger swipe: pan.
      e.preventDefault();
      const shift = (e.deltaX / ref._length) * (hi - lo);
      schedule(gd, [lo + shift, hi + shift]);
    }
    // Mostly-vertical swipes fall through and scroll the page.
  }

  function onKey(e) {
    if (!hovering) return;
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable)) return;
    const gd = plotDiv();
    if (!gd) return;
    const steps = {
      ArrowLeft: e.shiftKey ? -0.5 : -0.1,
      ArrowRight: e.shiftKey ? 0.5 : 0.1,
      PageUp: -1,
      PageDown: 1,
    };
    if (!(e.key in steps)) return;
    e.preventDefault();
    pan(gd, steps[e.key]);
  }

  // Shift state for the settings sliders: releasing a slider with Shift held snaps to a round
  // value (app.py _sync_setting reads the "shift-held" store).
  let shiftDown = false;
  function setShift(down) {
    if (down === shiftDown) return;
    shiftDown = down;
    if (window.dash_clientside && window.dash_clientside.set_props) {
      window.dash_clientside.set_props("shift-held", { data: down });
    }
  }
  document.addEventListener("keydown", (e) => { if (e.key === "Shift") setShift(true); }, true);
  document.addEventListener("keyup", (e) => { if (e.key === "Shift") setShift(false); }, true);
  document.addEventListener("pointerdown", (e) => setShift(e.shiftKey), true);
  window.addEventListener("blur", () => setShift(false));

  document.addEventListener("wheel", onWheel, { passive: false, capture: true });
  document.addEventListener("keydown", onKey, true);
  document.addEventListener("mouseover", (e) => {
    const host = document.getElementById(GRAPH_ID);
    hovering = !!(host && host.contains(e.target));
  }, true);
})();
