"""Figures for step V2: video-vs-tag heading/pitch/roll plot and a self-contained 3D comparison viewer."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

# categorical slots 1 and 2 of the reference data-viz palette (validated pair, light / dark surface)
VIDEO_COLOUR, TAG_COLOUR = "#2a78d6", "#eb6834"
VIDEO_COLOUR_DARK, TAG_COLOUR_DARK = "#3987e5", "#d95926"
LEVEL_PITCH_DEG = 60.0  # heading/roll are only meaningful where |pitch| is below this


def _break_wraps(y: np.ndarray, jump: float = 180.0) -> np.ndarray:
    """Insert NaN where a circular angle wraps, so lines don't draw across the plot."""
    y = np.asarray(y, dtype=float).copy()
    wraps = np.abs(np.diff(y)) > jump
    y[1:][wraps] = np.nan
    return y


def plot_prh_comparison(merged: pd.DataFrame, path: Path, title: str, subtitle: str) -> None:
    """Three stacked panels (pitch, roll, heading) of video vs tag over the video's time axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, constrained_layout=True)
    t = merged.time_s.to_numpy()
    unlevel = ((merged.video_pitch_deg.abs() >= LEVEL_PITCH_DEG) | (merged.tag_pitch_deg.abs() >= LEVEL_PITCH_DEG)
               | merged.video_pitch_deg.isna()).to_numpy()
    for ax, (name, lim, wrap) in zip(axes, [("pitch", (-90, 90), False), ("roll", (-180, 180), True),
                                            ("heading", (-180, 180), True)]):
        if wrap:  # shade where this angle is ill-defined (gimbal lock)
            ax.fill_between(t, lim[0], lim[1], where=unlevel, color=grid, alpha=0.6, linewidth=0, step="mid")
        for col, colour, label in ((f"tag_{name}_deg", TAG_COLOUR, "Tag (Manitty)"),
                                   (f"video_{name}_deg", VIDEO_COLOUR, "Video (MediaPipe)")):
            y = merged[col].to_numpy()
            ax.plot(t, _break_wraps(y) if wrap else y, color=colour, linewidth=2, label=label)
        ax.set_ylim(*lim)
        ax.set_yticks(np.linspace(lim[0], lim[1], 5))
        ax.set_ylabel(f"{name} (deg)", color=ink)
        ax.grid(True, color=grid, linewidth=0.8)
        ax.tick_params(colors=muted)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    axes[0].legend(loc="upper right", frameon=False, ncol=2, labelcolor=ink)
    axes[1].text(0.005, 0.03, f"shaded: |pitch| >= {LEVEL_PITCH_DEG:.0f} deg (roll/heading ill-defined)",
                 transform=axes[1].transAxes, color=muted, fontsize=8)
    axes[-1].set_xlabel("video time (s)", color=ink)
    fig.suptitle(f"{title}\n{subtitle}", color=ink, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_3d_viewer(path: Path, payload: dict, glb_path: Path, video_src: str) -> None:
    """Self-contained HTML: video + two posed 3D models (video pose, tag) + synced PRH strips.

    ``payload``: {"title", "subtitle", "fps", "time_offset_s", "max_offset_s", "offset_note",
                  "video": {"t","h","p","r","q"}, "tag": {"t","h","p","r","q"}}; ``q`` = Three.js quaternions.
    The GLB is embedded (file:// pages cannot fetch it); the video is referenced by relative path.
    """
    glb_b64 = base64.b64encode(glb_path.read_bytes()).decode()
    html = (VIEWER_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"), allow_nan=False))
            .replace("__GLB_B64__", glb_b64).replace("__VIDEO_SRC__", video_src)
            .replace("__TITLE__", payload["title"]))
    path.write_text(html)


VIEWER_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --surface: #fcfcfb; --surface-2: #f3f2ef; --border: #e4e3df;
  --text: #0b0b0b; --text-2: #52514e; --muted: #8a8984;
  --video: #2a78d6; --tag: #eb6834;
  --fwd: #e34948; --left: #1baf7a; --up: #2a78d6;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #1a1a19; --surface-2: #232322; --border: #34332f;
    --text: #ffffff; --text-2: #c3c2b7; --muted: #8f8e86;
    --video: #3987e5; --tag: #d95926;
    --fwd: #e66767; --left: #199e70; --up: #3987e5;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #1a1a19; --surface-2: #232322; --border: #34332f;
  --text: #ffffff; --text-2: #c3c2b7; --muted: #8f8e86;
  --video: #3987e5; --tag: #d95926;
  --fwd: #e66767; --left: #199e70; --up: #3987e5;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text);
       font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
main { max-width: 1500px; margin: 0 auto; padding: 16px; }
h1 { font-size: 18px; margin: 0 0 2px; }
.sub { color: var(--text-2); margin: 0 0 12px; font-size: 13px; }
.stage { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 900px) { .stage { grid-template-columns: 1fr; } }
.panel { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
         position: relative; }
video { width: 100%; display: block; background: #000; }
#three { width: 100%; aspect-ratio: 16 / 9; display: block; }
.tags { position: absolute; top: 8px; left: 0; right: 0; display: flex; justify-content: space-around;
        pointer-events: none; font-weight: 600; font-size: 13px; }
.tags span { background: var(--surface); padding: 2px 8px; border-radius: 4px; border: 1px solid var(--border); }
.key { position: absolute; bottom: 8px; left: 10px; font-size: 12px; color: var(--text-2); }
.key b { font-weight: 600; }
.readout { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 12px 0; }
.readout > div { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
.readout .lbl { color: var(--text-2); font-size: 12px; }
.readout .val { font-variant-numeric: tabular-nums; font-size: 15px; }
.controls { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: center; margin: 8px 0 12px;
            color: var(--text-2); font-size: 13px; }
.controls input[type=range] { width: 260px; max-width: 60vw; }
.controls input[type=number] { width: 80px; }
button, select, input[type=number] { font: inherit; color: var(--text); background: var(--surface);
  border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }
button { cursor: pointer; }
.charts canvas { width: 100%; height: 120px; display: block; }
.legend { display: flex; gap: 16px; font-size: 13px; color: var(--text-2); margin-bottom: 4px; }
.sw { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 5px; }
.note { color: var(--muted); font-size: 12px; margin-top: 8px; }
</style>
<script type="importmap">
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
} }
</script>
</head>
<body>
<main>
  <h1 id="title"></h1>
  <p class="sub" id="subtitle"></p>
  <div class="stage">
    <div class="panel"><video id="vid" src="__VIDEO_SRC__" controls muted playsinline preload="auto"></video></div>
    <div class="panel">
      <canvas id="three"></canvas>
      <div class="tags"><span style="color:var(--video)">Video pose</span><span style="color:var(--tag)">Tag</span></div>
      <div class="key">arrows: <b style="color:var(--fwd)">forward (head)</b> · <b style="color:var(--left)">left</b> ·
        <b style="color:var(--up)">up (back)</b> · drag to orbit</div>
    </div>
  </div>
  <div class="readout">
    <div><div class="lbl">Pitch (video · tag)</div><div class="val" id="ro-p"></div></div>
    <div><div class="lbl">Roll (video · tag)</div><div class="val" id="ro-r"></div></div>
    <div><div class="lbl">Heading (video · tag)</div><div class="val" id="ro-h"></div></div>
  </div>
  <div class="controls">
    <label>Tag time offset (s)
      <input type="range" id="off-range"> <input type="number" id="off-num" step="0.05"></label>
    <button id="off-reset">Reset to fitted</button>
    <label>Review time (s from clip start) <input id="review-time" type="range" step="0.03125"><span id="review-label"></span></label>
    <label>Speed <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option></select></label>
  </div>
  <div class="charts">
    <div class="legend"><span><span class="sw" style="background:var(--video)"></span>Video (MediaPipe)</span>
      <span><span class="sw" style="background:var(--tag)"></span>Tag (Manitty)</span>
      <span>click a chart to seek</span></div>
    <canvas id="c-p"></canvas><canvas id="c-r"></canvas><canvas id="c-h"></canvas>
  </div>
  <p class="note" id="note"></p>
</main>
<script type="module">
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const D = __PAYLOAD__;
const GLB = "__GLB_B64__";
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
document.getElementById("title").textContent = D.title;
document.getElementById("subtitle").textContent = D.subtitle;
document.getElementById("note").textContent = D.offset_note;

const vid = document.getElementById("vid");
let offset = D.time_offset_s;
const range = document.getElementById("off-range"), num = document.getElementById("off-num");
range.min = -D.max_offset_s; range.max = D.max_offset_s; range.step = 0.05;
function setOffset(v) { offset = +v; range.value = offset; num.value = offset.toFixed(2); drawCharts(); }
range.oninput = (e) => setOffset(e.target.value);
num.onchange = (e) => setOffset(e.target.value);
document.getElementById("off-reset").onclick = () => setOffset(D.time_offset_s);
document.getElementById("speed").onchange = (e) => { vid.playbackRate = +e.target.value; };

// ---------- data lookup
function lowerIdx(ts, t) { let lo = 0, hi = ts.length - 1;
  if (t <= ts[0]) return 0; if (t >= ts[hi]) return hi;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m; else hi = m; } return lo; }
function videoAt(t) { if (t < D.video.t[0] || t > D.video.t[D.video.t.length - 1]) return {h:null,p:null,r:null,q:null}; const i = Math.min(D.video.t.length - 1, Math.max(0, Math.round(t * D.fps)));
  return { i, h: D.video.h[i], p: D.video.p[i], r: D.video.r[i], q: D.video.q[i] }; }
function tagAt(t) { const tt = t + offset, ts = D.tag.t;
  if (tt < ts[0] || tt > ts[ts.length - 1]) return null;
  const i = lowerIdx(ts, tt), j = Math.min(i + 1, ts.length - 1);
  const a = ts[j] > ts[i] ? (tt - ts[i]) / (ts[j] - ts[i]) : 0;
  const q = new THREE.Quaternion().slerpQuaternions(new THREE.Quaternion(...D.tag.q[i]), new THREE.Quaternion(...D.tag.q[j]), a);
  const k = a < 0.5 ? i : j;
  return { h: D.tag.h[k], p: D.tag.p[k], r: D.tag.r[k], q }; }

// ---------- 3D scene
const canvas = document.getElementById("three");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(devicePixelRatio);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 16 / 9, 0.1, 100);
camera.position.set(0, 0.6, 6.2);
const controls = new OrbitControls(camera, canvas); controls.target.set(0, 0, 0); controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x666666, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, 4, 5); scene.add(sun);
const grid = new THREE.GridHelper(6, 12, 0x999999, 0xcccccc); grid.position.y = -1.25; scene.add(grid);
const camMarker = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.2, 4), new THREE.MeshBasicMaterial({ color: 0x888888 }));
camMarker.rotation.x = Math.PI / 2; camMarker.position.set(0, 0, 2.6); scene.add(camMarker);  // the real camera is toward +z

function axisArrows() { const g = new THREE.Group();
  const mk = (dir, col) => g.add(new THREE.ArrowHelper(new THREE.Vector3(...dir), new THREE.Vector3(), 1.25, col, 0.18, 0.1));
  mk([0, 1, 0], css("--fwd")); mk([1, 0, 0], css("--left")); mk([0, 0, -1], css("--up")); return g; }
function makeRig(x, colour) { const rig = new THREE.Group(); rig.position.x = x; scene.add(rig);
  rig.add(axisArrows()); rig.userData.colour = colour; return rig; }
const rigs = { video: makeRig(-1.2, css("--video")), tag: makeRig(1.2, css("--tag")) };

const bytes = Uint8Array.from(atob(GLB), (c) => c.charCodeAt(0));
new GLTFLoader().parse(bytes.buffer, "", (gltf) => {
  const src = gltf.scene; src.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(src), size = box.getSize(new THREE.Vector3());
  const s = 1.8 / size.y, centre = box.getCenter(new THREE.Vector3());
  for (const [name, rig] of Object.entries(rigs)) {
    const m = src.clone(true);
    m.traverse((o) => { if (o.isCamera || o.isLight) o.visible = false;
      if (o.isMesh) o.material = new THREE.MeshStandardMaterial({ color: rig.userData.colour, roughness: 0.7,
        transparent: true, opacity: 0.85 }); });
    m.scale.setScalar(s);
    // pivot at the trunk centre (~65% of height above the feet), so the body rotates about its middle
    m.position.set(-centre.x * s, -(box.min.y + 0.65 * size.y) * s, -centre.z * s);
    rig.add(m); rig.userData.model = m;
  }
}, (err) => { document.getElementById("note").textContent = "Could not load the 3D model: " + err; });

function resize() { const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(canvas);

// ---------- charts
const charts = [["c-p", "p", -90, 90], ["c-r", "r", -180, 180], ["c-h", "h", -180, 180]].map(([id, key, lo, hi]) =>
  ({ el: document.getElementById(id), key, lo, hi, name: { p: "pitch", r: "roll", h: "heading" }[key] }));
const T = D.video.t[D.video.t.length - 1];
const reviewMin = Math.min(0, D.tag.t[0] - D.max_offset_s);
const reviewMax = Math.max(T, D.tag.t[D.tag.t.length - 1] + D.max_offset_s);
let reviewTime = null;
const review = document.getElementById("review-time");
review.min = reviewMin; review.max = reviewMax;
function currentTime() { return reviewTime ?? vid.currentTime; }
function seekReview(t) {
  vid.pause();
  reviewTime = t;
  if (t >= 0 && t <= T) vid.currentTime = t;
  showReadout(t); drawCharts(t);
}
review.oninput = () => seekReview(+review.value);
vid.addEventListener("play", () => { reviewTime = null; });
let hoverT = null;
function drawCharts(now) {
  for (const c of charts) {
    const dpr = devicePixelRatio, W = c.el.clientWidth, H = c.el.clientHeight;
    c.el.width = W * dpr; c.el.height = H * dpr;
    const g = c.el.getContext("2d"); g.scale(dpr, dpr);
    const L = 64, R = 8, Tp = 6, B = 18, x = (t) => L + ((t - reviewMin) / (reviewMax - reviewMin)) * (W - L - R),
          y = (v) => Tp + (1 - (v - c.lo) / (c.hi - c.lo)) * (H - Tp - B);
    g.font = "11px -apple-system, sans-serif"; g.fillStyle = css("--text-2"); g.strokeStyle = css("--border");
    g.lineWidth = 1;
    for (const v of [c.lo, 0, c.hi]) { g.beginPath(); g.moveTo(L, y(v)); g.lineTo(W - R, y(v)); g.stroke();
      g.fillText(String(v), L - 30, y(v) + 4); }
    g.save(); g.translate(12, (H - B) / 2 + 20); g.rotate(-Math.PI / 2); g.fillText(c.name + " (deg)", 0, 0); g.restore();
    const line = (ts, vs, colour, shift) => { g.strokeStyle = colour; g.lineWidth = 2; g.beginPath(); let pen = false, prev = null;
      for (let i = 0; i < ts.length; i++) { const t = ts[i] - shift, v = vs[i];
        if (t < reviewMin || t > reviewMax || v === null) { pen = false; prev = null; continue; }
        if (prev !== null && c.key !== "p" && Math.abs(v - prev) > 180) pen = false;
        if (pen) g.lineTo(x(t), y(v)); else g.moveTo(x(t), y(v)); pen = true; prev = v; }
      g.stroke(); };
    line(D.tag.t, D.tag[c.key], css("--tag"), offset);
    line(D.video.t, D.video[c.key], css("--video"), 0);
    const cur = now ?? currentTime();
    g.strokeStyle = css("--text"); g.lineWidth = 1; g.beginPath(); g.moveTo(x(cur), Tp); g.lineTo(x(cur), H - B); g.stroke();
    if (hoverT !== null) { g.strokeStyle = css("--muted"); g.setLineDash([3, 3]); g.beginPath();
      g.moveTo(x(hoverT), Tp); g.lineTo(x(hoverT), H - B); g.stroke(); g.setLineDash([]); }
    if (c.key === "h") { g.fillStyle = css("--text-2"); g.fillText(reviewMin.toFixed(0), L, H - 4); g.fillText(reviewMax.toFixed(0) + " s", W - R - 24, H - 4); }
    c.el.onmousemove = (e) => { hoverT = Math.max(reviewMin, Math.min(reviewMax, reviewMin + (e.offsetX - L) / (W - L - R) * (reviewMax - reviewMin))); showReadout(hoverT); drawCharts(); };
    c.el.onmouseleave = () => { hoverT = null; drawCharts(); };
    c.el.onclick = (e) => { seekReview(Math.max(reviewMin, Math.min(reviewMax, reviewMin + (e.offsetX - L) / (W - L - R) * (reviewMax - reviewMin)))); };
  }
}
const fmt = (v) => (v === null || v === undefined || Number.isNaN(v)) ? "—" : (v >= 0 ? "+" : "") + v.toFixed(0) + "°";
function showReadout(t) { const v = videoAt(t), tg = tagAt(t);
  document.getElementById("ro-p").textContent = `${fmt(v.p)} · ${fmt(tg?.p)}`;
  document.getElementById("ro-r").textContent = `${fmt(v.r)} · ${fmt(tg?.r)}`;
  document.getElementById("ro-h").textContent = `${fmt(v.h)} · ${fmt(tg?.h)}`; }

// ---------- loop
setOffset(D.time_offset_s);
const startT = parseFloat((location.hash.match(/t=([\d.]+)/) || [])[1]);  // e.g. viewer.html#t=6.5
if (!Number.isNaN(startT)) vid.addEventListener("loadedmetadata", () => { vid.currentTime = startT; }, { once: true });
let lastT = -1;
function frame() {
  const t = currentTime(), v = videoAt(t), tg = tagAt(t);
  review.value = t;
  document.getElementById("review-label").textContent = t.toFixed(2) + (t < 0 || t > T ? " s (tag only)" : " s");
  const vm = rigs.video.userData.model, tm = rigs.tag.userData.model;
  rigs.video.visible = v.q !== null;
  if (v.q) rigs.video.quaternion.set(...v.q);
  rigs.tag.visible = tg !== null;
  if (tg) rigs.tag.quaternion.copy(tg.q);
  if (t !== lastT) { if (hoverT === null) showReadout(t); drawCharts(t); lastT = t; }
  renderer.render(scene, camera); requestAnimationFrame(frame);
}
resize(); frame();
</script>
</body>
</html>
"""
