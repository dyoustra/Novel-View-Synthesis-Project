import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

// ---------- data (written by scripts/10_export_web.py) ----------
type Mat = number[][]; // row-major 4x4
interface NovelView { offset: number[]; c2w: Mat; zeronvs?: string }
interface Cam {
  name: string; frame: number; episode: number; time_s: number;
  role: "train" | "heldout" | "ref";
  image: string; width: number; height: number; fov_y_deg: number;
  c2w: Mat; // three.js camera-to-world in the viewer frame (floor level, +Y up)
  look_at_distance?: number; novel?: NovelView[];
}
interface Meta {
  splat: string; align: Mat; median_look_at_distance: number;
  n_gaussians: number; episodes: number[]; cameras: Cam[];
}

const PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#edc948", "#76b7b2", "#ff9da7", "#9c755f"];
const NOVEL_COLOR = "#8ab4f8";
const COVERAGE_EDGE = 0.1;   // x median look-at distance from the nearest recorded camera
const COVERAGE_OUT = 0.2;

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const DATA = "data/"; // asset paths in cameras.json are relative to the data folder
const asset = (path: string) => DATA + path;

function mat4(rows: Mat): THREE.Matrix4 {
  return new THREE.Matrix4().fromArray(rows.flat()).transpose(); // fromArray is column-major
}

function offsetLabel(o: number[]): string {
  const [r, d, f] = [o[0] ?? 0, o[1] ?? 0, o[2] ?? 0];
  const parts: string[] = [];
  if (f) parts.push(`${f > 0 ? "forward" : "back"} ${Math.abs(f).toFixed(2)}`);
  if (r) parts.push(`${r > 0 ? "right" : "left"} ${Math.abs(r).toFixed(2)}`);
  if (d) parts.push(`${d > 0 ? "down" : "up"} ${Math.abs(d).toFixed(2)}`);
  return parts.join(" + ") || "reference pose";
}

// ---------- renderer / scene ----------
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
$("#app").appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0f12);
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.01, 1000);
const spark = new SparkRenderer({ renderer });
scene.add(spark);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false; // update() re-runs lookAt; only let it run on user input

const meta: Meta = await (await fetch(asset("cameras.json"))).json();
const unit = meta.median_look_at_distance;
const cams = meta.cameras.slice().sort((a, b) => a.frame - b.frame);

// ---------- splat ----------
const splatRoot = new THREE.Group();
mat4(meta.align).decompose(splatRoot.position, splatRoot.quaternion, splatRoot.scale);
scene.add(splatRoot);
const splat = new SplatMesh({
  // ?splat=<file> loads a different file from data/ (local comparison, e.g. the uncompressed .ply).
  url: asset(new URLSearchParams(location.search).get("splat") ?? meta.splat),
  onProgress: (e: ProgressEvent) => {
    if (e.lengthComputable) {
      $("#loading .bar-fill").style.width = `${(100 * e.loaded) / e.total}%`;
      $("#loading .loading-detail").textContent =
        `${(e.loaded / 1e6).toFixed(1)} / ${(e.total / 1e6).toFixed(1)} MB · ${(meta.n_gaussians / 1e3).toFixed(0)}k gaussians`;
    }
  },
});
splatRoot.add(splat);
splat.initialized.then(() => $("#loading").classList.add("done"));

// ---------- camera markers ----------
function frustumGeometry(size: number, fovDeg: number, aspect: number): THREE.BufferGeometry {
  const h = size * Math.tan(THREE.MathUtils.degToRad(fovDeg) / 2);
  const w = h * aspect;
  const z = -size; // three.js cameras look down -Z
  const c = [[-w, -h, z], [w, -h, z], [w, h, z], [-w, h, z]];
  const pts: number[] = [];
  for (const p of c) pts.push(0, 0, 0, ...p);
  for (let i = 0; i < 4; i++) pts.push(...c[i], ...c[(i + 1) % 4]);
  pts.push(-w * 0.5, h * 1.1, z, 0, h * 1.6, z, 0, h * 1.6, z, w * 0.5, h * 1.1, z); // "up" tick
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  return g;
}

interface Pick { kind: "cam" | "novel"; cam: Cam; k?: number }
const pickables: THREE.Mesh[] = [];
// Markers whose camera sits near the viewpoint are hidden: from (almost) the same spot,
// a neighbor's pyramid fills the screen and hides the scene.
const markerParts: { center: THREE.Vector3; objs: THREE.Object3D[] }[] = [];
const MARKER_HIDE_RADIUS = 0.12; // x median look-at distance
const episodeGroups = new Map<number, THREE.Group>();
const novelGroups = new Map<string, THREE.Group>();
const markersRoot = new THREE.Group();
scene.add(markersRoot);
const sphereGeo = new THREE.SphereGeometry(1, 12, 8);

function addMarker(parent: THREE.Object3D, c2w: Mat, color: string, size: number, dashed: boolean,
                   pick: Pick, fov: number, aspect: number) {
  const m = mat4(c2w);
  const geo = frustumGeometry(size, fov, aspect);
  const mat = dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: size * 0.08, gapSize: size * 0.06, transparent: true, opacity: 0.9 })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 });
  const lines = new THREE.LineSegments(geo, mat);
  if (dashed) lines.computeLineDistances();
  lines.applyMatrix4(m);
  const head = new THREE.Mesh(sphereGeo, new THREE.MeshBasicMaterial({ color: pick.cam.role === "ref" && pick.kind === "cam" ? "#ffffff" : color }));
  head.scale.setScalar(size * (pick.kind === "cam" && pick.cam.role === "ref" ? 0.22 : 0.14));
  head.position.setFromMatrixPosition(m);
  head.userData.pick = pick;
  parent.add(lines, head);
  pickables.push(head);
  markerParts.push({ center: head.position.clone(), objs: [lines, head] });
}

for (const cam of cams) {
  let g = episodeGroups.get(cam.episode);
  if (!g) { g = new THREE.Group(); episodeGroups.set(cam.episode, g); markersRoot.add(g); }
  const aspect = cam.width / cam.height;
  const size = unit * (cam.role === "ref" ? 0.09 : 0.06);
  addMarker(g, cam.c2w, PALETTE[cam.episode % PALETTE.length], size, cam.role === "heldout",
            { kind: "cam", cam }, cam.fov_y_deg, aspect);
  if (cam.novel) {
    const ng = new THREE.Group();
    ng.visible = false;
    cam.novel.forEach((v, k) => addMarker(ng, v.c2w, NOVEL_COLOR, unit * 0.07, true,
                                          { kind: "novel", cam, k }, cam.fov_y_deg, aspect));
    novelGroups.set(cam.name, ng);
    scene.add(ng);
  }
}
const recordedCenters = cams.map((c) => new THREE.Vector3().setFromMatrixPosition(mat4(c.c2w)));

// ---------- legend ----------
const epBox = $("#episodes");
for (const ep of meta.episodes) {
  const label = document.createElement("label");
  label.innerHTML = `<input type="checkbox" checked data-ep="${ep}"><span class="swatch" style="background:${PALETTE[ep % PALETTE.length]}"></span>ep ${ep}`;
  label.querySelector("input")!.addEventListener("change", (e) => {
    episodeGroups.get(ep)!.visible = (e.target as HTMLInputElement).checked;
  });
  epBox.appendChild(label);
}
const markersToggle = $<HTMLInputElement>("#markers-toggle");
markersToggle.addEventListener("change", () => { markersRoot.visible = markersToggle.checked; });

// ---------- fly-to animation ----------
interface Tween { p0: THREE.Vector3; p1: THREE.Vector3; q0: THREE.Quaternion; q1: THREE.Quaternion;
                  f0: number; f1: number; t0: number; dur: number; done: () => void }
let tween: Tween | null = null;

function flyTo(c2w: Mat, fov: number, lookDist: number, done: () => void, instant = false) {
  const p1 = new THREE.Vector3(), q1 = new THREE.Quaternion(), s = new THREE.Vector3();
  mat4(c2w).decompose(p1, q1, s);
  const finish = () => {
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(q1);
    controls.target.copy(p1).addScaledVector(fwd, lookDist);
    controls.enabled = true;
    done();
  };
  if (instant) {
    camera.position.copy(p1); camera.quaternion.copy(q1); camera.fov = fov; camera.updateProjectionMatrix();
    finish();
    return;
  }
  controls.enabled = false;
  const dist = camera.position.distanceTo(p1);
  tween = { p0: camera.position.clone(), p1, q0: camera.quaternion.clone(), q1, f0: camera.fov, f1: fov,
            t0: performance.now(), dur: THREE.MathUtils.clamp(500 + 400 * (dist / unit), 500, 1400), done: finish };
}

// ---------- selection + panel ----------
let atRecorded: Cam | null = null; // camera sits exactly on this recorded pose (photo overlay valid)
let selectedRef: Cam | null = null;
const overlay = $("#photo-overlay");
const overlayImg = overlay.querySelector("img") as HTMLImageElement;
let overlayOpacity = 0;

function setOverlay(cam: Cam | null) {
  atRecorded = cam;
  overlay.hidden = !cam;
  if (cam) { overlayImg.src = asset(cam.image); overlayImg.style.opacity = String(overlayOpacity); }
}

function showGhosts(cam: Cam | null) {
  novelGroups.forEach((g, name) => { g.visible = !!cam && name === cam.name; });
}

function selectCam(cam: Cam, instant = false) {
  selectedRef = cam.role === "ref" ? cam : null;
  showGhosts(selectedRef);
  setOverlay(null);
  renderCamPanel(cam);
  flyTo(cam.c2w, cam.fov_y_deg, cam.look_at_distance ?? unit, () => setOverlay(cam), instant);
}

function selectNovel(cam: Cam, k: number) {
  const v = cam.novel![k];
  selectedRef = cam;
  showGhosts(cam);
  setOverlay(null);
  renderNovelPanel(cam, k);
  flyTo(v.c2w, cam.fov_y_deg, cam.look_at_distance ?? unit, () => {});
}

function deselect() {
  selectedRef = null;
  showGhosts(null);
  setOverlay(null);
  $("#panel").hidden = true;
}

function roleText(c: Cam) {
  return c.role === "ref" ? "reference frame" : c.role === "heldout" ? "held out of training" : "training frame";
}

function renderCamPanel(cam: Cam) {
  const body = $("#panel-body");
  body.innerHTML = `
    <h2>Frame ${cam.frame}</h2>
    <div class="sub">episode ${cam.episode} · t = ${cam.time_s.toFixed(1)} s · ${roleText(cam)}</div>
    <img src="${asset(cam.image)}" alt="Real frame ${cam.frame}">
    <div class="caption">Real video frame (undistorted). The main view is the live 3DGS render from the same camera${cam.role === "heldout" ? ", which never saw this frame in training" : ""}.</div>
    <div class="row"><span>overlay photo</span><input type="range" id="ov" min="0" max="1" step="0.01" value="${overlayOpacity}"></div>
    ${cam.novel ? `<div class="sub" style="margin-top:10px">Novel viewpoints (blue)</div>
      <div class="novel-grid">${cam.novel.map((v, k) => `<button data-k="${k}">${offsetLabel(v.offset)}</button>`).join("")}</div>` : ""}`;
  body.querySelector<HTMLInputElement>("#ov")!.addEventListener("input", (e) => {
    overlayOpacity = Number((e.target as HTMLInputElement).value);
    overlayImg.style.opacity = String(overlayOpacity);
  });
  body.querySelectorAll<HTMLButtonElement>(".novel-grid button").forEach((b) =>
    b.addEventListener("click", () => selectNovel(cam, Number(b.dataset.k))));
  $("#panel").hidden = false;
}

function renderNovelPanel(cam: Cam, k: number) {
  const v = cam.novel![k];
  const body = $("#panel-body");
  body.innerHTML = `
    <h2>Novel view: ${offsetLabel(v.offset)}</h2>
    <div class="sub">from frame ${cam.frame} (episode ${cam.episode}); offsets are fractions of the viewing distance</div>
    <div class="caption">The main view is the live 3DGS render from this new camera. No real photo exists for it.</div>
    ${v.zeronvs ? `<img src="${asset(v.zeronvs)}" alt="ZeroNVS sample">
      <div class="caption">What a diffusion model (ZeroNVS) imagines for the same camera from the reference photo alone: plausible, but it keeps the robot arm, invents details, and isn't consistent across views.</div>` : ""}
    <div class="novel-grid">
      <button data-back>← reference</button>
      ${cam.novel!.map((n, j) => `<button data-k="${j}" class="${j === k ? "active" : ""}">${offsetLabel(n.offset)}</button>`).join("")}
    </div>`;
  body.querySelector<HTMLButtonElement>("[data-back]")!.addEventListener("click", () => selectCam(cam));
  body.querySelectorAll<HTMLButtonElement>("[data-k]").forEach((b) =>
    b.addEventListener("click", () => selectNovel(cam, Number(b.dataset.k))));
  $("#panel").hidden = false;
}

$("#panel-close").addEventListener("click", deselect);
$("#about-btn").addEventListener("click", () => ($("#about") as HTMLDialogElement).showModal());

// ---------- picking (click to jump, hover tooltip) ----------
const raycaster = new THREE.Raycaster();
const ndc = new THREE.Vector2();
const tooltip = document.createElement("div");
tooltip.id = "tooltip";
tooltip.hidden = true;
document.body.appendChild(tooltip);

function visibleChain(o: THREE.Object3D | null): boolean {
  for (; o; o = o.parent) if (!o.visible) return false;
  return true;
}

function pickAt(x: number, y: number): Pick | null {
  ndc.set((x / window.innerWidth) * 2 - 1, -(y / window.innerHeight) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
  const hits = raycaster.intersectObjects(pickables.filter(visibleChain), false);
  return hits.length ? (hits[0].object.userData.pick as Pick) : null;
}

let down: { x: number; y: number } | null = null;
renderer.domElement.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY }; });
renderer.domElement.addEventListener("pointerup", (e) => {
  if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
  const p = pickAt(e.clientX, e.clientY);
  if (p?.kind === "cam") selectCam(p.cam);
  else if (p?.kind === "novel") selectNovel(p.cam, p.k!);
});
renderer.domElement.addEventListener("pointermove", (e) => {
  const p = e.buttons ? null : pickAt(e.clientX, e.clientY);
  tooltip.hidden = !p;
  renderer.domElement.style.cursor = p ? "pointer" : "";
  if (p) {
    tooltip.textContent = p.kind === "cam"
      ? `frame ${p.cam.frame} · ep ${p.cam.episode} · ${roleText(p.cam)}`
      : `novel view: ${offsetLabel(p.cam.novel![p.k!].offset)}`;
    tooltip.style.left = `${e.clientX + 12}px`;
    tooltip.style.top = `${e.clientY + 12}px`;
  }
});
controls.addEventListener("start", () => { if (atRecorded) setOverlay(null); });

// ---------- keyboard ----------
const keys = new Set<string>();
window.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "escape") deselect();
  else if (k === "m") { markersToggle.checked = !markersToggle.checked; markersRoot.visible = markersToggle.checked; }
  else if (/^[1-9]$/.test(k)) {
    const box = document.querySelector<HTMLInputElement>(`#episodes input[data-ep="${Number(k) - 1}"]`);
    if (box) { box.checked = !box.checked; box.dispatchEvent(new Event("change")); }
  } else keys.add(k);
});
window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));
window.addEventListener("blur", () => keys.clear());

const move = new THREE.Vector3();
function applyKeys(dt: number) {
  if (!keys.size || tween) return;
  const fwd = new THREE.Vector3(); camera.getWorldDirection(fwd);
  const right = new THREE.Vector3().crossVectors(fwd, camera.up).normalize();
  move.set(0, 0, 0);
  if (keys.has("w")) move.add(fwd);
  if (keys.has("s")) move.sub(fwd);
  if (keys.has("d")) move.add(right);
  if (keys.has("a")) move.sub(right);
  if (keys.has("e")) move.y += 1;
  if (keys.has("q")) move.y -= 1;
  if (move.lengthSq() === 0) return;
  move.normalize().multiplyScalar(unit * 0.6 * dt * (keys.has("shift") ? 3 : 1));
  camera.position.add(move);
  controls.target.add(move);
  if (atRecorded) setOverlay(null);
}

// ---------- coverage badge ----------
const coverage = $("#coverage");
function updateCoverage() {
  let best = Infinity;
  for (const c of recordedCenters) best = Math.min(best, c.distanceToSquared(camera.position));
  const d = Math.sqrt(best) / unit;
  const state = d < COVERAGE_EDGE ? "observed" : d < COVERAGE_OUT ? "edge" : "unobserved";
  coverage.className = state;
  coverage.querySelector(".label")!.textContent =
    state === "observed" ? "near a recorded view" : state === "edge" ? "edge of observed region" : "unobserved: expect artifacts";
}

// ---------- views: overview (all cameras, toward the table) and the start view ----------
function overviewPose(): { c2w: Mat; target: THREE.Vector3 } {
  const focus = new THREE.Vector3();
  const refs = cams.filter((c) => c.role === "ref");
  for (const c of refs) {
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
    mat4(c.c2w).decompose(p, q, s);
    focus.add(p.addScaledVector(new THREE.Vector3(0, 0, -1).applyQuaternion(q), c.look_at_distance ?? unit));
  }
  focus.divideScalar(Math.max(refs.length, 1));
  const back = new THREE.Vector3(-focus.x, 0, -focus.z); // toward the camera centroid (origin)
  if (back.lengthSq() < 1e-6) back.set(0, 0, 1);
  back.normalize();
  const eye = focus.clone().addScaledVector(back, 2.2 * unit).add(new THREE.Vector3(0, 1.1 * unit, 0));
  const m = new THREE.Matrix4().lookAt(eye, focus, new THREE.Vector3(0, 1, 0)).setPosition(eye);
  const rows: Mat = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => m.elements[c * 4 + r]));
  return { c2w: rows, target: focus };
}

$("#overview-btn").addEventListener("click", () => {
  deselect();
  const o = overviewPose();
  flyTo(o.c2w, 50, camera.position.distanceTo(o.target), () => controls.target.copy(o.target));
});

// Start at a clean recorded view (frame 19, episode 0) rather than the overview: the overview
// sits outside every recorded viewpoint, so the first thing you'd see is the floater cloud.
{
  const start = cams.find((c) => c.frame === 19) ?? cams.find((c) => c.role === "ref")!;
  flyTo(start.c2w, start.fov_y_deg, start.look_at_distance ?? unit, () => {}, true);
}

// ---------- loop ----------
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
let last = performance.now();
renderer.setAnimationLoop((now: number) => {
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  if (tween) {
    const t = Math.min((now - tween.t0) / tween.dur, 1);
    const e = ease(t);
    camera.position.lerpVectors(tween.p0, tween.p1, e);
    camera.quaternion.slerpQuaternions(tween.q0, tween.q1, e);
    camera.fov = THREE.MathUtils.lerp(tween.f0, tween.f1, e);
    camera.updateProjectionMatrix();
    if (t >= 1) { const done = tween.done; tween = null; done(); }
  }
  applyKeys(dt);
  updateCoverage();
  const hideR2 = (MARKER_HIDE_RADIUS * unit) ** 2;
  for (const m of markerParts) {
    const show = m.center.distanceToSquared(camera.position) > hideR2;
    for (const o of m.objs) o.visible = show;
  }
  renderer.render(scene, camera);
});

// Deep link: #frame=19 jumps straight to that recorded camera.
const deep = /frame=(\d+)/.exec(location.hash);
if (deep) {
  const c = cams.find((x) => x.frame === Number(deep[1]));
  if (c) selectCam(c, true);
}
