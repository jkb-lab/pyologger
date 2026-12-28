/* Heartbeat review, browser side (dash/hr_review/hr_review_app.py).
 *
 * The server sends "view data" with every view change: beats around the view, candidate R peaks with
 * model scores, model doubts / suggestions and the trace indices. Hover, click and J / K / L / M are
 * handled here: the edit is applied to that local copy and the marker + HR traces are restyled at once,
 * then the edit is queued to the server (edit-queue store) which applies it in the background.
 * Edits carry increasing ids; the server reports the last id it applied, so edits made while a view
 * update is in flight are re-applied on top of the new view data instead of being lost.
 *
 * Navigation keys (arrows, N/P, Space, Z, S, Y, R, 1/2/3) still click hidden Dash buttons, because
 * they need new ECG from plotly-resampler.
 */
(function () {
  const SERVER_KEYS = {
    ArrowLeft: "k-left", ArrowRight: "k-right",
    " ": "k-review", g: "k-resume",
    z: "k-undo", s: "k-save",
    "1": "k-w1", "2": "k-w2", "3": "k-w3",
  };
  const LABEL = {
    kept_auto: "kept · auto", kept_suggested: "kept · gap fill", kept_manual: "kept · manual",
    rej_auto: "rejected · auto", rej_manual: "removed · manual",
  };
  const AUTO_LAYER = { accepted: "kept_auto", suggested: "kept_suggested", rejected: "rej_auto" };
  const MANUAL_LAYER = { ok: "kept_manual", reject: "rej_manual" };
  const AUTO_NAME = { accepted: "accepted", suggested: "gap fill", rejected: "rejected" };
  const SAME_BEAT_MS = 2;          // server matches edits within 2 ms (EDIT_TOL_NS)
  const NEAR_BEAT_MS = 150;        // a suggestion this close to a beat is already covered
  const CLICK_PX = 4, CLICK_MS = 600, HOVER_PX = 8;

  let vd = null;          // view data; vd.B = beats [{t, y, auto, manual}] sorted by t (local ms)
  let pending = [];       // edits not yet acknowledged by the server
  let lastId = 0;
  let target = null;      // what a click / key would act on
  let ringKey = "";
  let down = null;
  let rerenderUntil = 0;

  // ── helpers ────────────────────────────────────────────────────────────
  function gd() {
    const g = document.getElementById("graph");
    return g && g.querySelector(".js-plotly-plot");
  }
  function clickBtn(id) {
    const el = document.getElementById(id);
    if (el) el.click();
  }
  function setStatus(msg) {
    window.dash_clientside.set_props("status", { children: msg });
  }
  function fmt(ms) { return new Date(ms).toISOString().slice(11, 23); }
  // plotly.js only places date strings on a date axis; local time is drawn as if it were UTC
  function xstr(ms) { return new Date(Math.round(ms)).toISOString().replace("T", " ").slice(0, 23); }
  function isKept(b) {
    return b.manual === "ok" || (b.manual === "" && (b.auto === "accepted" || b.auto === "suggested"));
  }
  function category(b) {
    if (b.manual === "ok") return "kept_manual";
    if (b.manual === "reject") return "rej_manual";
    if (b.auto === "accepted") return "kept_auto";
    if (b.auto === "suggested") return "kept_suggested";
    return "rej_auto";
  }
  function lowerBound(arr, t, key) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (key(arr[m]) < t) lo = m + 1; else hi = m; }
    return lo;
  }
  function nearest(arr, t, key) {       // index of the element nearest t, or -1
    if (!arr.length) return -1;
    const i = lowerBound(arr, t, key);
    if (i === 0) return 0;
    if (i === arr.length) return arr.length - 1;
    return (t - key(arr[i - 1]) <= key(arr[i]) - t) ? i - 1 : i;
  }
  const byT = (o) => o.t;
  function findBeat(t, tol) {
    const i = nearest(vd.B, t, byT);
    return (i >= 0 && Math.abs(vd.B[i].t - t) <= tol) ? i : -1;
  }

  // ── local edits (mirror of apply_edit in hr_review_app.py) ───────────────
  function removeAt(i) {
    if (vd.B[i].auto === "") vd.B.splice(i, 1); else vd.B[i].manual = "reject";
  }
  function keepAt(t, y) {
    const i = findBeat(t, SAME_BEAT_MS);
    if (i >= 0) { vd.B[i].manual = "ok"; return; }
    // a new beat sits on a candidate peak: take its filter-row values from there for the row dots
    const ci = nearest(vd.C, t, byT);
    const c = ci >= 0 && Math.abs(vd.C[ci].t - t) <= SAME_BEAT_MS ? vd.C[ci] : { broad: null, detect: null };
    vd.B.splice(lowerBound(vd.B, t, byT), 0, { t: t, y: y, auto: "", manual: "ok", broad: c.broad, detect: c.detect });
  }
  function applyEdit(e) {
    if (!vd || !vd.active) return;
    if (e.op === "add") { keepAt(e.t, e.y); return; }
    if (e.op === "confirm") {
      for (const t of e.ts) {
        const i = findBeat(t, SAME_BEAT_MS);
        if (i >= 0 && vd.B[i].manual === "" && vd.B[i].auto === "accepted") vd.B[i].manual = "ok";
      }
      return;
    }
    const i = findBeat(e.t, SAME_BEAT_MS);
    if (i < 0) return;
    const op = e.op === "toggle" ? toggleOp(vd.B[i]) : e.op;
    if (op === "remove") removeAt(i);
    else if (op === "accept") vd.B[i].manual = "ok";
    else if (op === "move") { removeAt(i); keepAt(e.t2, e.y2); }
  }
  // click cycle (mirrors apply_edit): auto-kept -> manual ok -> removed -> manual ok ...
  function toggleOp(b) { return (isKept(b) && b.manual === "") || !isKept(b) ? "accept" : "remove"; }
  function makeEdit(e) {
    e.id = Math.max(lastId + 1, Date.now() * 1000);
    lastId = e.id;
    pending.push(e);
    applyEdit(e);
    render();
    window.dash_clientside.set_props("edit-queue", { data: { edits: pending.slice() } });
  }

  // ── drawing ─────────────────────────────────────────────────────────────
  // ECG-row marker height: the shared lane above the trace when "Markers in a lane" is on, else the peak itself
  function yOf(o) { return vd.lane_y === null || vd.lane_y === undefined ? o.y : vd.lane_y; }
  function desired() {
    const [t0, t1] = vd.view;
    const out = {};
    for (const k of vd.markers) out[k] = { x: [], y: [] };
    const kept = [], keptOk = [];
    for (const b of vd.B) {          // auto and manual marks are separate layers (as _marker_groups)
      if (isKept(b)) { kept.push(b.t); keptOk.push(b.manual === "ok"); }
      if (b.t < t0 || b.t > t1) continue;
      for (const layer of [AUTO_LAYER[b.auto], MANUAL_LAYER[b.manual]]) {
        if (layer) { out[layer].x.push(xstr(b.t)); out[layer].y.push(yOf(b)); }
      }
    }
    for (const t of vd.doubt) {
      const i = findBeat(t, SAME_BEAT_MS);
      if (i >= 0 && isKept(vd.B[i])) { out.doubt.x.push(xstr(t)); out.doubt.y.push(yOf(vd.B[i])); }
    }
    for (const s of vd.S) {
      const i = nearest(vd.B, s.t, byT);
      if (i < 0 || Math.abs(vd.B[i].t - s.t) > NEAR_BEAT_MS) { out.suggest.x.push(xstr(s.t)); out.suggest.y.push(yOf(s)); }
    }
    const hr = { x: [], y: [] };            // HR row spans vd.hr_view (HR_CONTEXT x the view)
    const [h0, h1] = vd.hr_view;
    for (let i = 1; i < kept.length; i++) {
      if (kept[i] < h0 || kept[i] > h1) continue;
      hr.x.push(xstr(kept[i])); hr.y.push(Math.round(600000 / (kept[i] - kept[i - 1])) / 10);
    }
    out.hr = hr;
    // manual HR (mirrors beat_review.manual_hr): only RRs between two manual beats; null splits the line
    const hm = { x: [], y: [] };
    for (let i = 1; i < kept.length; i++) {
      if (kept[i] < h0 || kept[i] > h1) continue;
      const both = keptOk[i] && keptOk[i - 1];
      if (both) { hm.x.push(xstr(kept[i])); hm.y.push(Math.round(600000 / (kept[i] - kept[i - 1])) / 10); }
      else if (hm.y.length && hm.y[hm.y.length - 1] !== null) { hm.x.push(xstr(kept[i])); hm.y.push(null); }
    }
    out.hr_manual = hm;
    // beat dots on the filter rows (mirrors dots_from_view_data): auto mark, then manual mark stacked above
    for (const [tr, row] of Object.entries(vd.dot_rows)) {
      const d = { x: [], y: [], color: [], symbol: [] };
      for (const b of vd.B) {
        if (b.t < t0 || b.t > t1 || b[row] === null || b[row] === undefined) continue;
        const layers = [AUTO_LAYER[b.auto], MANUAL_LAYER[b.manual]].filter(Boolean);
        layers.forEach((layer, k) => {
          d.x.push(xstr(b.t)); d.y.push(b[row] + k * vd.stack[row]);
          d.color.push(vd.colors[layer]); d.symbol.push(layer.startsWith("kept") ? "circle" : "x");
        });
      }
      out[tr] = d;
    }
    return out;
  }
  function render() {
    const g = gd();
    if (!g || !vd || !vd.active) return;
    const d = desired();
    const keys = vd.markers.concat(["hr", "hr_manual"]);
    Plotly.restyle(g, { x: keys.map((k) => d[k].x), y: keys.map((k) => d[k].y) }, keys.map((k) => vd.traces[k]));
    const dots = Object.keys(vd.dot_rows);
    Plotly.restyle(g, { x: dots.map((k) => d[k].x), y: dots.map((k) => d[k].y),
                        "marker.color": dots.map((k) => d[k].color), "marker.symbol": dots.map((k) => d[k].symbol) },
                   dots.map((k) => vd.traces[k]));
  }
  function inSync() {          // trace lengths match the local state (after a server redraw)
    const g = gd(), d = desired();
    return vd.markers.concat(["hr", "hr_manual"], Object.keys(vd.dot_rows)).every((k) => (g.data[vd.traces[k]].x || []).length === d[k].x.length);
  }
  function setRing(t) {
    const g = gd();
    const key = t ? `${t.kind}:${t.t}:${t.y}` : "";
    if (!g || key === ringKey) return;
    ringKey = key;
    const color = !t ? "#fff" : t.kind === "beat" ? vd.colors[category(vd.B[t.i])]
      : t.kind === "suggest" ? vd.colors.suggest : "#ffffff";
    Plotly.restyle(g, { x: [t ? [xstr(t.t)] : []], y: [t ? [yOf(t)] : []], "marker.color": color,
                        "marker.line.width": t && t.kind === "add" ? 2 : 4 }, [vd.traces.ring]);
  }

  // ── hover → target ──────────────────────────────────────────────────────
  function locate(ev) {
    const g = gd();
    const fl = g && g._fullLayout;
    if (!fl || !fl.xaxis || !vd) return null;
    const r = g.getBoundingClientRect();
    const px = ev.clientX - r.left, py = ev.clientY - r.top;
    let row = 0;
    for (let k = 1; k <= vd.rows + 2; k++) {
      const ya = fl["yaxis" + (k > 1 ? k : "")];
      if (ya && py >= ya._offset && py <= ya._offset + ya._length) { row = k; break; }
    }
    const xa = row > vd.rows ? fl["xaxis" + (vd.rows + 1)] : fl.xaxis;   // the HR row (+ depth y axis) has a wider axis
    if (px < xa._offset || px > xa._offset + xa._length) return null;
    const ya = row ? fl["yaxis" + (row > 1 ? row : "")] : null;
    return { x: xa.p2l(px - xa._offset), y: ya ? ya.p2l(py - ya._offset) : null, row: row,
             msPerPx: 1 / xa._m, px: px, py: py };
  }
  function pickTarget(loc) {
    if (!loc || !vd || !vd.active || loc.row < 1 || loc.row > vd.rows) return null;
    const tol = Math.max(vd.tol.click_ms, HOVER_PX * loc.msPerPx);
    const bi = nearest(vd.B, loc.x, byT);
    const db = bi >= 0 ? Math.abs(vd.B[bi].t - loc.x) : Infinity;
    const si = nearest(vd.S, loc.x, byT);
    const ds = si >= 0 ? Math.abs(vd.S[si].t - loc.x) : Infinity;
    if (Math.min(db, ds) <= tol) {
      if (db <= ds) return { kind: "beat", i: bi, t: vd.B[bi].t, y: vd.B[bi].y };
      return { kind: "suggest", t: vd.S[si].t, y: vd.S[si].y, p: vd.S[si].p };
    }
    let best = null, bestScore = -Infinity;
    const snap = vd.tol.snap_ms;
    for (let i = lowerBound(vd.C, loc.x - snap, byT); i < vd.C.length && vd.C[i].t <= loc.x + snap; i++) {
      const c = vd.C[i];
      const score = c.p - 0.15 * Math.abs(c.t - loc.x) / snap;
      if (score > bestScore) { bestScore = score; best = c; }
    }
    if (!best) return { kind: "none", t: null, click: loc.x };
    return { kind: "add", t: best.t, y: best.y, p: best.p, click: loc.x };
  }
  function hintHtml(t) {
    if (t.kind === "beat") {
      const b = vd.B[t.i];
      const act = !isKept(b) ? "click / <b>K</b> accept · <b>J</b> / <b>L</b> nudge + accept"
        : b.manual === "" ? "click / <b>K</b> confirm as manual · <b>M</b> remove · <b>J</b> / <b>L</b> nudge"
        : "click / <b>M</b> remove · <b>J</b> / <b>L</b> nudge";
      const auto = b.manual && b.auto ? ` <span style="color:${vd.colors[AUTO_LAYER[b.auto]]}">(auto: ${AUTO_NAME[b.auto]})</span>` : "";
      return `<b style="color:${vd.colors[category(b)]}">${LABEL[category(b)]}</b>${auto} ${fmt(b.t)}<br>${act}`;
    }
    if (t.kind === "suggest") return `<b style="color:${vd.colors.suggest}">model: missed beat?</b> ${fmt(t.t)}<br>click / <b>K</b> add`;
    if (t.kind === "add") return `click: add beat at ${fmt(t.t)} (p ${t.p.toFixed(2)})`;
    return `no R peak within ±${Math.round(vd.tol.snap_ms)} ms`;
  }
  function wrapOffset() {          // graph position inside .graph-wrap (hint and line are positioned there)
    const g = gd(), w = g && g.closest(".graph-wrap");
    if (!w) return { x: 0, y: 0 };
    const gr = g.getBoundingClientRect(), wr = w.getBoundingClientRect();
    return { x: gr.left - wr.left, y: gr.top - wr.top };
  }
  function gapHint(x) {
    if (gapStart !== null) return `<br><b>U</b> end ECG-unusable span here (started ${fmt(gapStart)}) · Esc cancels`;
    if (spanAt(vd.unusable, x)) return "<br>in ECG-unusable span: <b>Shift+U</b> removes it";
    if (spanAt(vd.qc, x)) return "<br>suggested ECG gap: <b>U</b> accepts it as unusable";
    return "";
  }
  function showHint(t, loc) {
    const h = document.getElementById("hover-hint");
    if (!h) return;
    if (!t) { h.style.display = "none"; return; }
    const o = wrapOffset();
    h.innerHTML = hintHtml(t) + gapHint(loc.x);
    h.style.display = "block";
    h.style.left = (o.x + loc.px + 16) + "px";
    h.style.top = (o.y + loc.py + 12) + "px";
  }
  // Fine vertical cursor line at the hovered time: one segment over the signal rows (view axis) and one
  // over the HR row, which has its own 5x wider axis, so the same instant sits at a different pixel there.
  function placeLine(el, fl, xa, rows, x) {
    if (!el) return;
    const px = xa ? xa.l2p(x) : NaN;
    if (!fl || !xa || !(px >= 0 && px <= xa._length)) { el.style.display = "none"; return; }
    let top = Infinity, bottom = -Infinity;
    for (const k of rows) {
      const ya = fl["yaxis" + (k > 1 ? k : "")];
      if (ya) { top = Math.min(top, ya._offset); bottom = Math.max(bottom, ya._offset + ya._length); }
    }
    const o = wrapOffset();
    el.style.display = "block";
    el.style.left = (o.x + xa._offset + px) + "px";
    el.style.top = (o.y + top) + "px";
    el.style.height = (bottom - top) + "px";
  }
  function showLine(loc) {
    const fl = gd() && gd()._fullLayout;
    const main = document.getElementById("hover-line"), hrLine = document.getElementById("hover-line-hr");
    if (!loc || !fl) { for (const el of [main, hrLine]) if (el) el.style.display = "none"; return; }
    const sig = [];
    for (let k = 1; k <= vd.rows; k++) sig.push(k);
    placeLine(main, fl, fl.xaxis, sig, loc.x);
    placeLine(hrLine, fl, fl["xaxis" + (vd.rows + 1)], [vd.rows + 1, vd.rows + 2], loc.x);
    placeGapStart();
  }
  let lastLoc = null;
  function updateHover(loc) {
    lastLoc = loc;
    target = pickTarget(loc);
    setRing(target && target.t !== null ? target : null);
    showHint(target, loc);
  }
  function refreshTarget() { if (lastLoc) updateHover(lastLoc); }

  // ── actions ─────────────────────────────────────────────────────────────
  function actClick(t) {
    if (!t) return;
    if (t.kind === "beat") {
      const b = vd.B[t.i];
      const op = toggleOp(b), was = isKept(b);
      makeEdit({ op: "toggle", t: b.t });
      setStatus(`${op === "remove" ? "removed" : was ? "confirmed" : "accepted"} beat at ${fmt(b.t)}`);
    } else if (t.kind === "suggest" || t.kind === "add") {
      makeEdit({ op: "add", t: t.t, y: t.y, click: t.kind === "add" ? t.click : t.t });
      setStatus(`added beat at ${fmt(t.t)}`);
    } else {
      setStatus(hintHtml(t));
    }
    refreshTarget();
  }
  function nudge(dir) {
    if (!target || target.kind !== "beat") { setStatus("hover a beat to nudge it"); return; }
    const b = vd.B[target.i];
    const cands = vd.C;
    let c = null;
    if (dir < 0) {
      const i = lowerBound(cands, b.t - 0.5, byT) - 1;
      if (i >= 0 && b.t - cands[i].t <= vd.tol.nudge_ms) c = cands[i];
    } else {
      const i = lowerBound(cands, b.t + 0.5, byT);
      if (i < cands.length && cands[i].t - b.t <= vd.tol.nudge_ms) c = cands[i];
    }
    if (!c) { setStatus(`no peak within ${Math.round(vd.tol.nudge_ms)} ms to the ${dir < 0 ? "left" : "right"}`); return; }
    makeEdit({ op: "move", t: b.t, t2: c.t, y2: c.y });
    setStatus(`moved beat ${fmt(b.t)} → ${fmt(c.t)} (${(c.t - b.t).toFixed(0)} ms)`);
    const i = findBeat(c.t, SAME_BEAT_MS);       // keep acting on the moved beat
    target = { kind: "beat", i: i, t: c.t, y: c.y };
    setRing(target);
    if (lastLoc) showHint(target, lastLoc);
  }
  function accept() {
    if (!target) return;
    if (target.kind === "suggest") { actClick(target); return; }
    if (target.kind !== "beat") { setStatus("hover a beat to accept it"); return; }
    const b = vd.B[target.i];
    if (b.manual === "ok") { setStatus(`beat at ${fmt(b.t)} is already a manual beat`); return; }
    makeEdit({ op: "accept", t: b.t });
    setStatus(`accepted beat at ${fmt(b.t)}`);
    refreshTarget();
  }
  function remove() {
    if (!target || target.kind !== "beat") { setStatus("hover a beat to remove it"); return; }
    const b = vd.B[target.i];
    if (!isKept(b)) { setStatus(`beat at ${fmt(b.t)} is already removed`); return; }
    makeEdit({ op: "remove", t: b.t });
    setStatus(`removed beat at ${fmt(b.t)}`);
    refreshTarget();
  }
  function copyText() {
    const pre = document.getElementById("change-log");
    return navigator.clipboard.writeText(pre ? pre.innerText : "");
  }
  function copyChanges() {            // C: copy, then the server writes the GUI notes file
    copyText().then(() => clickBtn("k-log"),
                    (err) => { setStatus(`clipboard copy failed: ${err}`); clickBtn("k-log"); });
  }
  // the sidebar button writes the GUI notes through its own callback; copy alongside it
  document.addEventListener("click", function (e) {
    if (e.target && e.target.closest && e.target.closest("#b-log")) copyText().catch((err) => setStatus(`clipboard copy failed: ${err}`));
  });

  // ── ECG-unusable spans: U … U marks one, U on a suggested gap accepts it, Shift+U removes one ──
  let gapStart = null;              // local ms of a pending span start
  function spanAt(spans, x) { return (spans || []).find((sp) => sp[0] <= x && x <= sp[1]) || null; }
  function sendGap(req) {
    req.id = Math.max(Date.now(), (sendGap.last || 0) + 1);
    sendGap.last = req.id;
    window.dash_clientside.set_props("gap-req", { data: req });
  }
  function placeGapStart() {
    const el = document.getElementById("gap-start"), fl = gd() && gd()._fullLayout;
    if (!el) return;
    if (gapStart === null || !fl || !vd) { el.style.display = "none"; return; }
    const sig = [];
    for (let k = 1; k <= vd.rows; k++) sig.push(k);
    placeLine(el, fl, fl.xaxis, sig, gapStart);
  }
  function gapKey(shift) {
    if (!vd || !lastLoc) { setStatus("hover the plot to place an ECG-unusable span"); return; }
    const x = lastLoc.x;
    if (shift) { sendGap({ op: "remove", t: x }); return; }
    if (gapStart !== null) {
      sendGap({ op: "add", t0: gapStart, t1: x });
      gapStart = null; placeGapStart();
      return;
    }
    if (spanAt(vd.unusable, x)) { setStatus("already marked unusable here: Shift+U removes it"); return; }
    if (spanAt(vd.qc, x)) { sendGap({ op: "accept", t: x }); return; }
    gapStart = x; placeGapStart();
    setStatus(`ECG-unusable span starts at ${fmt(x)}: hover its end and press U (Esc cancels)`);
  }

  // ── events ──────────────────────────────────────────────────────────────
  // ── keyboard focus: keys drive the review unless a text field (e.g. a dropdown's search box) has focus.
  function isTyping(el) {
    if (!el) return false;
    const tag = el.tagName || "";
    if (tag === "TEXTAREA" || el.isContentEditable) return true;
    return tag === "INPUT" && !["radio", "checkbox", "button", "submit", "range"].includes((el.type || "").toLowerCase());
  }
  function releaseFocus() {
    const el = document.activeElement;
    if (el && el !== document.body && el.blur) el.blur();
    updateKeysBadge();
  }
  function updateKeysBadge() {
    const badge = document.getElementById("keys-state");
    if (!badge) return;
    const typing = isTyping(document.activeElement);
    badge.textContent = typing ? "⌨ typing in a field: Esc returns keys to the review" : "⌨ review keys active";
    badge.className = "keys-state" + (typing ? " typing" : "");
  }
  document.addEventListener("focusin", updateKeysBadge);
  document.addEventListener("focusout", () => setTimeout(updateKeysBadge, 0));
  // buttons, checkboxes and radios give focus back as soon as they have done their job
  document.addEventListener("click", function (e) {
    const el = e.target && e.target.closest && e.target.closest("button, input[type=radio], input[type=checkbox], label");
    if (el) setTimeout(releaseFocus, 0);
  });

  // ── hold A: confirm brush. A circle follows the cursor; every green (auto-accepted, unmarked) beat whose
  // ECG-row marker or filter-row dot it touches turns manual at once. Releasing A sends the stroke as one
  // edit (one undo step). [ / ] resize the brush.
  let aHeld = false, lastClient = null, brushR = 36, stroke = new Set(), renderQueued = false;
  function brushEl() { return document.getElementById("a-brush"); }
  function queueRender() {
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(() => { renderQueued = false; render(); });
  }
  function drawBrush() {
    const el = brushEl(), g = gd(), w = g && g.closest(".graph-wrap");
    if (!el || !w || !aHeld || !lastClient) { if (el) el.style.display = "none"; return; }
    const r = w.getBoundingClientRect();
    Object.assign(el.style, { display: "block", width: 2 * brushR + "px", height: 2 * brushR + "px",
                              left: (lastClient.x - r.left - brushR) + "px", top: (lastClient.y - r.top - brushR) + "px" });
  }
  function brushAt() {
    const g = gd(), fl = g && g._fullLayout;
    if (!fl || !vd || !vd.active || !lastClient) return;
    const r = g.getBoundingClientRect();
    const mx = lastClient.x - r.left, my = lastClient.y - r.top, r2 = brushR * brushR;
    const xa = fl.xaxis, [t0, t1] = vd.view;
    const rows = [[fl.yaxis, (b) => yOf(b)], [fl.yaxis2, (b) => b.broad], [fl.yaxis3, (b) => b.detect]];
    let n = 0;
    for (const b of vd.B) {
      if (b.auto !== "accepted" || b.manual !== "" || b.t < t0 || b.t > t1) continue;
      const px = xa._offset + xa.l2p(b.t);
      if (Math.abs(px - mx) > brushR) continue;
      for (const [ya, yv] of rows) {
        const y = yv(b);
        if (!ya || y === null || y === undefined) continue;
        const py = ya._offset + ya.l2p(y), dx = px - mx, dy = py - my;
        if (dx * dx + dy * dy <= r2) { b.manual = "ok"; stroke.add(b.t); n++; break; }
      }
    }
    if (n) { queueRender(); setStatus(`brushing: ${stroke.size} beats confirmed (release A to save)`); }
  }
  function setAHeld(on) {
    aHeld = on;
    const w = gd() && gd().closest(".graph-wrap");
    if (w) w.classList.toggle("a-mode", on);
    drawBrush();
    if (on) { brushAt(); return; }
    if (stroke.size) {                              // one edit (and one undo step) per stroke
      makeEdit({ op: "confirm", ts: Array.from(stroke) });
      setStatus(`confirmed ${stroke.size} auto-accepted beats as manual (Z undoes the stroke)`);
      stroke = new Set();
      refreshTarget();
    }
  }
  function resizeBrush(f) {
    brushR = Math.max(10, Math.min(160, Math.round(brushR * f)));
    drawBrush();
    setStatus(`brush radius ${brushR} px`);
  }
  window.addEventListener("blur", () => { if (aHeld) setAHeld(false); });
  document.addEventListener("keyup", function (e) {
    if (e.key.toLowerCase() !== "a" || !aHeld) return;
    setAHeld(false);
  });

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      if (gapStart !== null) { gapStart = null; placeGapStart(); setStatus("ECG-unusable span cancelled"); return; }
      releaseFocus(); setStatus("keys returned to the review"); return;
    }
    if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (key === "a") {
      e.preventDefault();
      if (!e.repeat && !aHeld) setAHeld(true);
      return;
    }
    if (key === "u") { e.preventDefault(); gapKey(e.shiftKey); return; }
    if (key === "[" || key === "]") { e.preventDefault(); resizeBrush(key === "]" ? 1.25 : 0.8); return; }
    if (key === "=" || key === "+" || key === "-" || key === "_") {   // temporary zoom at the cursor / back
      e.preventDefault();
      const zin = key === "=" || key === "+";
      const t = lastLoc ? lastLoc.x : (vd ? (vd.view[0] + vd.view[1]) / 2 : null);
      if (zin && t === null) return;
      window.dash_clientside.set_props("zoom-req", { data: { op: zin ? "in" : "out", t: t, id: Date.now() } });
      return;
    }
    const local = { j: () => nudge(-1), l: () => nudge(+1), k: accept, m: remove, c: copyChanges }[key];
    if (local) { e.preventDefault(); if (vd && vd.active || key === "c") local(); return; }
    const id = key === " " && e.shiftKey ? "k-back" : SERVER_KEYS[key];   // Shift+Space: previous page
    if (!id) return;
    e.preventDefault();
    clickBtn(id);
  });

  document.addEventListener("mousemove", function (e) {
    const g = gd();
    if (!g || !vd) return;
    bindAfterPlot(g);
    lastClient = { x: e.clientX, y: e.clientY };
    if (aHeld) { drawBrush(); brushAt(); }
    if (!g.contains(e.target) && !down) {
      showLine(null);
      if (target) { target = null; setRing(null); showHint(null); }
      return;
    }
    const loc = locate(e);
    showLine(loc);
    updateHover(loc);
  });

  document.addEventListener("mousedown", function (e) {
    const g = gd();
    if (!g || !g.contains(e.target) || e.button !== 0) return;
    if (e.target.closest && e.target.closest(".modebar")) return;
    releaseFocus();
    if (aHeld) { e.stopPropagation(); e.preventDefault(); return; }   // no zoom drag while brushing
    down = { x: e.clientX, y: e.clientY, at: Date.now(), loc: locate(e) };
  }, true);

  document.addEventListener("mouseup", function (e) {
    const d = down;
    down = null;
    const g = gd();
    if (!d || !g || !vd) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > CLICK_PX || Date.now() - d.at > CLICK_MS) return;
    if (d.loc && d.loc.row > vd.rows) {          // a click on the HR row: jump there if it is off this page
      window.dash_clientside.set_props("jump-req", { data: { t: d.loc.x, id: Date.now() } });
      return;
    }
    if (!vd.active) return;
    const mode = g._fullLayout && g._fullLayout.dragmode;
    if (mode === "select" || mode === "lasso") return;
    actClick(pickTarget(d.loc));
  }, true);

  let lastSwipe = 0;
  document.addEventListener("wheel", function (e) {
    const graph = document.getElementById("graph");
    if (!graph || !graph.contains(e.target)) return;
    if (Math.abs(e.deltaX) <= Math.abs(e.deltaY) || Math.abs(e.deltaX) < 8) return;
    e.preventDefault();
    const now = Date.now();
    if (now - lastSwipe < 250) return;
    lastSwipe = now;
    clickBtn(e.deltaX > 0 ? "k-right" : "k-left");
  }, { passive: false });

  // After a server redraw (Plotly.react from a figure patch) re-apply edits the server had not seen yet.
  function bindAfterPlot(g) {
    if (g._hrvBound) return;
    g._hrvBound = true;
    g.on("plotly_afterplot", function () {
      ringKey = "";
      placeGapStart();
      if (vd && vd.active && pending.length && Date.now() < rerenderUntil && !inSync()) render();
    });
  }

  // ── Dash clientside callbacks ───────────────────────────────────────────
  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    hrv: {
      onViewData: function (data) {
        if (!data) return window.dash_clientside.no_update;
        vd = data;
        if (data.active) {
          const b = data.beats;
          vd.B = b.t.map((t, i) => ({ t: t, y: b.y[i], auto: b.auto[i], manual: b.manual[i],
                                      broad: b.broad[i], detect: b.detect[i] }));
          const c = data.cands;
          vd.C = c.t.map((t, i) => ({ t: t, y: c.y[i], p: c.p[i], broad: c.broad[i], detect: c.detect[i] }));
          vd.S = data.suggest.t.map((t, i) => {
            const j = nearest(vd.C, t, byT);
            return { t: t, y: data.suggest.y[i], p: j >= 0 ? vd.C[j].p : NaN };
          });
        }
        pending = pending.filter((e) => e.id > data.applied_id);
        pending.forEach(applyEdit);
        target = null;
        ringKey = "";
        showHint(null);
        if (pending.length) { rerenderUntil = Date.now() + 2000; render(); }
        const g = gd();
        if (g) bindAfterPlot(g);
        return window.dash_clientside.no_update;
      },
      onAck: function (ack) {
        pending = pending.filter((e) => e.id > ack);
        return window.dash_clientside.no_update;
      },
    },
  });
})();
