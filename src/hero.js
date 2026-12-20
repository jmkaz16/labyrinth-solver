// 3D labyrinth of the first screen: it replays a real run, or lets the visitor tilt the board.
// Build: esbuild src/hero.js --bundle --minify --format=iife --outfile=assets/hero.js
// data.json: the recorded run, the marble physics and the 3D model, exported from labyrinth-solver.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import DATA from "./data.json";

const $ = (q) => document.querySelector(q);
const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const MAX_DEG = 5, KEY_RATE = 14, RELEASE_RATE = 34;

// ---------------------------------------------------------------- platform geometry, mm (same as the interface)
const SERVO_DEG = [300, 0, 60, 120, 180, 240], SIDE = [-1, 1, -1, 1, -1, 1], UP = [1, -1, 1, -1, 1, -1];
const HORN_R = 62, HORN_L = 16, HORN_Y = 95, JOINT_Y = 195, JOINT_R = 84, JOINT_W = 8.4;
const rad = (d) => d * Math.PI / 180;
const side = SERVO_DEG.map((a, i) => new THREE.Vector3(Math.sin(rad(a)), 0, Math.cos(rad(a))).multiplyScalar(SIDE[i]));
const shaft = SERVO_DEG.map((a) => new THREE.Vector3(-Math.cos(rad(a)) * HORN_R, HORN_Y, Math.sin(rad(a)) * HORN_R));
const joint = [-30, -30, 90, 90, 210, 210].map((a, i) => {
  const s = SIDE[i] * JOINT_W, c = Math.cos(rad(a)), n = Math.sin(rad(a));
  return new THREE.Vector3(-(JOINT_R * c - s * n), 0, JOINT_R * n + s * c);
});
const hornTip = (i, deg) => {
  const h = rad((deg - 90) * UP[i]);
  return shaft[i].clone().addScaledVector(side[i], HORN_L * Math.cos(h)).setY(HORN_Y + HORN_L * Math.sin(h));
};
const ROD = joint.map((p, i) => p.clone().setY(JOINT_Y).distanceTo(hornTip(i, 90)));

function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
/** Pose of the plate whose six rods keep their length. */
function platePose(deg, q) {
  const tips = deg.map((a, i) => hornTip(i, a)), eu = new THREE.Euler(), v = new THREE.Vector3();
  const err = (p) => { eu.set(p[3], p[4], p[5], "YXZ"); return joint.map((j, i) => v.copy(j).applyEuler(eu).add({ x: p[0], y: p[1] + JOINT_Y, z: p[2] }).distanceTo(tips[i]) - ROD[i]); };
  for (let it = 0; it < 12; it++) {
    const e = err(q);
    if (Math.hypot(...e) < 1e-3) break;
    const J = e.map(() => []);
    for (let k = 0; k < 6; k++) { const h = k < 3 ? 1e-2 : 1e-4, p = [...q]; p[k] += h; err(p).forEach((x, i) => { J[i][k] = (x - e[i]) / h; }); }
    const A = [], b = [];
    for (let r = 0; r < 6; r++) {
      A.push(Array.from({ length: 6 }, (_, c) => J.reduce((s, w) => s + w[r] * w[c], 0) + (r === c ? (r < 3 ? 1e-3 : 3.6) : 0)));
      b.push(-J.reduce((s, w, i) => s + w[r] * e[i], 0));
    }
    q = solve(A, b).map((d, i) => q[i] + d);
  }
  return q;
}
/** Tilt in degrees -> six servo angles, with the mixing of the firmware. tx, ty push the marble right and down. */
function servos(tx, ty) {
  const unit = (v) => clamp(Math.round(v), -90, 90) * 40 / 90, p = unit(ty * 10), r = unit(tx * 7.2);
  return [p + r, p - r, -p + r, p + r, -p - r, -p + r].map((d) => 90 + clamp(d, -40, 40));
}

// ---------------------------------------------------------------- the marble, as in the simulation of the interface
const G = { ...DATA.grid, d: bytes(DATA.grid.d) }, B = { ...DATA.bump, x: new Int8Array(bytes(DATA.bump.x).buffer), y: new Int8Array(bytes(DATA.bump.y).buffer) };
function dist(x, y) {
  const u = clamp(x / G.step, 0, G.w - 1.01), v = clamp(y / G.step, 0, G.h - 1.01), i = u | 0, j = v | 0, a = u - i, b = v - j, k = j * G.w + i;
  return ((G.d[k] * (1 - a) + G.d[k + 1] * a) * (1 - b) + (G.d[k + G.w] * (1 - a) + G.d[k + G.w + 1] * a) * b) / 8;
}
const normal = (x, y) => { const gx = dist(x + 2, y) - dist(x - 2, y), gy = dist(x, y + 2) - dist(x, y - 2), k = Math.hypot(gx, gy) || 1; return [gx / k, gy / k]; };
class Marble {
  constructor([x, y]) { this.p = [x, y]; this.v = [0, 0]; this.tilt = [0, 0]; this.queue = []; this.t = 0; for (let i = 0; i < 60; i++) this.out(); }
  out() {
    const d = dist(...this.p);
    if (d >= DATA.radius) return;
    const n = normal(...this.p), k = Math.min(3, DATA.radius - d), vn = this.v[0] * n[0] + this.v[1] * n[1];
    for (const i of [0, 1]) { this.p[i] += n[i] * k; if (vn < 0) this.v[i] -= 1.25 * vn * n[i]; }
  }
  step(dt, cmd) {
    const h = 0.004;
    for (this.rest = (this.rest ?? 0) + dt; this.rest >= h; this.rest -= h) {
      this.t += h; this.queue.push([this.t, cmd[0], cmd[1]]);
      while (this.queue.length > 1 && this.queue[1][0] <= this.t - 0.13) this.queue.shift();
      const q = this.queue[0], k = (clamp(this.p[1] / B.step | 0, 0, B.h - 1)) * B.w + clamp(this.p[0] / B.step | 0, 0, B.w - 1);
      this.tilt[0] += (q[1] - this.tilt[0]) * h / 0.044; this.tilt[1] += (q[2] - this.tilt[1]) * h / 0.044;
      let a = [this.tilt[0] + B.x[k] / 80, this.tilt[1] + B.y[k] / 80];
      if (dist(...this.p) < DATA.radius + 0.5) { const n = normal(...this.p), an = a[0] * n[0] + a[1] * n[1]; if (an < 0) a = [a[0] - an * n[0], a[1] - an * n[1]]; }
      if (Math.hypot(...this.v) < 4 && Math.hypot(...a) < 1.1) { this.v = [0, 0]; continue; }
      this.v[0] += 330 * a[0] * h; this.v[1] += 330 * a[1] * h;
      const f = Math.max(0, 1 - 40 * h / Math.max(Math.hypot(...this.v), 1e-6));
      for (const i of [0, 1]) { this.v[i] *= f; this.p[i] += this.v[i] * h; }
      this.out();
    }
  }
}
/** Row of a track at time t, interpolated. Rows start with the time. */
function at(track, t) {
  let a = 0, b = track.length - 1;
  if (t >= track[b][0]) return track[b];
  while (b - a > 1) { const m = (a + b) >> 1; track[m][0] <= t ? a = m : b = m; }
  const k = clamp((t - track[a][0]) / (track[b][0] - track[a][0]), 0, 1);
  return track[a].map((v, i) => v + (track[b][i] - v) * k);
}

// ---------------------------------------------------------------- scene
const stage = $("#stage"), clock = $("#clock"), status = $("#status"), take = $("#take"), back = $("#back"), count = $("#count");
const RUN_S = DATA.run.at(-1)[0], PX = 1 / 2691.5;
let mode = "replay", t0 = 0, marble = null, cmd = [0, 0], want = [0, 0], result = 0, visible = true, shown = Array(6).fill(90), pose = [0, 0, 0, 0, 0, 0];
const keys = new Set(), ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.12;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(30, 1, 0.01, 10);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.55;
const sun = new THREE.DirectionalLight(0xfff1e2, 2.2);
sun.position.set(-0.4, 0.8, 0.28); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.radius = 5;
Object.assign(sun.shadow.camera, { left: -0.3, right: 0.3, top: 0.3, bottom: -0.3, near: 0.1, far: 1.8 }); scene.add(sun);
const floor = new THREE.Mesh(new THREE.CircleGeometry(1.2, 64), new THREE.ShadowMaterial({ opacity: 0.2, color: 0x7a2417 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);

let plate, parts, ball, ghost, trail, box;
const onPlate = (x, y, up = 0.011) => new THREE.Vector3(box.min.x + (x - 20) * PX, box.min.y + 0.002 + up, box.min.z + (y - 20) * PX);
function letter(k, [x, y]) {
  const c = document.createElement("canvas"), g = c.getContext("2d"); c.width = c.height = 128;
  g.beginPath(); g.arc(64, 64, 58, 0, 7); g.fillStyle = k === "d" ? "#D2301E" : "#FFFBF6"; g.fill();
  g.fillStyle = k === "d" ? "#fff" : "#8E1D14"; g.font = "600 78px Fraunces, Georgia, serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(k, 64, 60);
  const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false, toneMapped: false }));
  m.scale.set(0.021, 0.021, 1); m.position.copy(onPlate(x, y + (y < 330 ? -46 : 46), 0.03)); plate.add(m);
}
function attach(root) {
  root.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
  scene.add(root); plate = root.getObjectByName("platform");
  parts = SERVO_DEG.map((_, i) => { const n = (s) => root.getObjectByName(s), horn = n(`horn_${i + 1}`); return { horn, q0: horn.quaternion.clone(), rod: n(`rod_${i + 1}`), a: n(`ball_${i + 1}a`), b: n(`ball_${i + 1}b`) }; });
  box = new THREE.Box3().setFromObject(root.getObjectByName("maze_body")).translate(new THREE.Vector3(0, -plate.position.y, 0));
  const sphere = new THREE.SphereGeometry(0.008, 40, 24);
  ball = new THREE.Mesh(sphere, new THREE.MeshStandardMaterial({ color: 0x17a558, roughness: 0.18 })); ball.castShadow = true; plate.add(ball);
  ghost = new THREE.Mesh(sphere, new THREE.MeshStandardMaterial({ color: 0x2f6fa8, roughness: 0.4, transparent: true, opacity: 0.5 })); ghost.visible = false; plate.add(ghost);
  const curve = new THREE.CatmullRomCurve3(DATA.run.filter((_, i) => i % 4 === 0).map((r) => onPlate(r[1], r[2], 0.0048)));
  trail = new THREE.Mesh(new THREE.TubeGeometry(curve, 400, 0.0011, 6), new THREE.MeshBasicMaterial({ color: 0x17a558, toneMapped: false }));
  trail.arc = DATA.run.reduce((a, r, i) => (a.push(i ? a[i - 1] + Math.hypot(r[1] - DATA.run[i - 1][1], r[2] - DATA.run[i - 1][2]) : 0), a), []);
  plate.add(trail);
  Object.entries(DATA.doors).forEach(([k, p]) => letter(k, p));
}
function applyPose() {
  const q = pose = platePose(shown, pose), up = new THREE.Vector3(0, 1, 0), z = new THREE.Vector3(0, 0, 1);
  plate.position.set(q[0] / 1000, (JOINT_Y + q[1]) / 1000, q[2] / 1000); plate.rotation.set(q[3], q[4], q[5], "YXZ"); plate.updateMatrix();
  parts.forEach((p, i) => {
    const tip = hornTip(i, shown[i]).divideScalar(1000), top = joint[i].clone().divideScalar(1000).applyMatrix4(plate.matrix), d = top.clone().sub(tip), len = d.length();
    p.horn.quaternion.copy(p.q0).multiply(new THREE.Quaternion().setFromAxisAngle(z, rad((shown[i] - 90) * UP[i])));
    p.rod.position.copy(tip); p.rod.scale.set(1, len, 1); p.rod.quaternion.setFromUnitVectors(up, d.normalize()); p.a.position.copy(tip); p.b.position.copy(top);
  });
}

// ---------------------------------------------------------------- camera: three-quarter view for the replay, from above to play
const VIEW = { show: { p: [-0.27, 0.86, 0.5], y: 0.145, d: 0.86 }, play: { p: [0, 0.94, 0.4], y: 0.185, d: 0.78 } };
const eye = new THREE.Vector3(...VIEW.show.p).multiplyScalar(VIEW.show.d); let look = VIEW.show.y, drift = [0, 0];
function moveCamera(dt) {
  const v = VIEW[mode === "replay" ? "show" : "play"], k = still ? 1 : 1 - Math.exp(-dt * 4.5);
  const goal = new THREE.Vector3(...v.p).multiplyScalar(v.d);
  if (mode === "replay" && !still) goal.applyAxisAngle(new THREE.Vector3(0, 1, 0), drift[0] * -0.22);
  eye.lerp(goal, k); look += (v.y - look) * k; camera.position.copy(eye); camera.lookAt(0, look, 0);
}
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
  renderer.setSize(w, h); camera.aspect = w / h; camera.fov = w / h < 1.05 ? 2 * Math.atan(Math.tan(rad(15)) * 1.05 / (w / h)) / rad(1) : 30; camera.updateProjectionMatrix();
}

// ---------------------------------------------------------------- what is on the board at each moment
const say = (text) => { if (status.textContent !== text) status.textContent = text; };
const REPLAY = "Replay of a real run, 13 December 2026";
function go(next, now) {
  mode = next; t0 = now; cmd = [0, 0]; want = [0, 0]; keys.clear();
  stage.classList.toggle("playing", next !== "replay"); count.textContent = "";
  trail.visible = next === "replay"; ghost.visible = next !== "replay"; back.hidden = next === "replay";
  take.textContent = { replay: "Take over the marble", count: "Start again", run: "Start again", end: "Try again" }[next];
  keepAwake(next === "count" && !!down);
  if (next === "replay") { say(REPLAY); marble = null; }
  if (next === "count") { marble = new Marble(DATA.doors.a); level = null; say(down ? "Hold your device still, then tilt it. Reach door d before the blue marble, the machine." : touch ? "Drag on the board to tilt it. Reach door d before the blue marble, the machine." : "Tilt with the cursor or the arrow keys. Reach door d before the blue marble, the machine."); }
}
let last = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (!visible || document.hidden) { t0 += mode === "replay" || mode === "run" ? dt * 1000 : 0; return; }
  const t = (now - t0) / 1000; let p, tilt = [0, 0];
  if (mode === "replay") {
    if (t > RUN_S + 2 && !still) t0 = now;
    const s = clamp(still ? RUN_S : t, 0, RUN_S), r = at(DATA.run, s); p = [r[1], r[2]]; tilt = s < RUN_S ? [r[4], -r[3]] : tilt;
    const i = Math.min(DATA.run.length - 1, DATA.run.findIndex((x) => x[0] >= s)), n = trail.geometry.index.count;
    trail.geometry.setDrawRange(0, Math.floor(n * trail.arc[i] / trail.arc.at(-1) / 36) * 36); clock.textContent = s.toFixed(1);
  } else {
    if (mode === "count") { count.textContent = Math.ceil(3 - t) || ""; clock.textContent = "0.0"; if (t >= 3) { mode = "run"; t0 = now; count.textContent = ""; } }
    if (mode === "run") {
      if (keys.size) want = [...keys].reduce((a, k) => [a[0] + ARROWS[k][0] * MAX_DEG, a[1] + ARROWS[k][1] * MAX_DEG], [0, 0]);
      else if (down && !dragging) want = deviceTilt();
      for (const i of [0, 1]) { const rate = (keys.size && want[i] * cmd[i] >= 0 && Math.abs(want[i]) > Math.abs(cmd[i]) ? KEY_RATE : RELEASE_RATE) * dt; cmd[i] += clamp(want[i] - cmd[i], -rate, rate); }
      marble.step(dt, cmd); clock.textContent = t.toFixed(1); tilt = cmd;
      if (Math.hypot(marble.p[0] - DATA.doors.d[0], marble.p[1] - DATA.doors.d[1]) < 26) {
        result = t; go("end", now); ghost.visible = true; clock.textContent = result.toFixed(1);
        const m = DATA.ghost.total; say(result < m ? `You win: ${result.toFixed(1)} s against ${m.toFixed(1)} s.` : `You took ${result.toFixed(1)} s. The machine needs ${m.toFixed(1)} s in this simulation.`);
      }
    }
    p = marble.p; const g = at(DATA.ghost.track, mode === "count" ? 0 : mode === "end" ? result : t); ghost.position.copy(onPlate(g[1], g[2]));
  }
  ball.position.copy(onPlate(...p));
  const goal = servos(...tilt), k = 1 - Math.exp(-dt * 26); shown = shown.map((a, i) => a + (goal[i] - a) * k);
  applyPose(); moveCamera(dt); renderer.render(scene, camera);
}

// ---------------------------------------------------------------- input
const aim = (e) => {
  const r = stage.getBoundingClientRect(), s = Math.min(r.width, r.height) * 0.36, v = [(e.clientX - r.left - r.width / 2) / s, (e.clientY - r.top - r.height / 2) / s], n = Math.max(1, Math.hypot(...v));
  want = v.map((x) => x / n * MAX_DEG);
};
let dragging = false;
stage.addEventListener("pointerdown", (e) => { if (mode === "run" || mode === "count") { dragging = true; if (e.pointerType !== "mouse") { stage.setPointerCapture(e.pointerId); } aim(e); } });
stage.addEventListener("pointermove", (e) => { const r = stage.getBoundingClientRect(); drift = [(e.clientX - r.left) / r.width * 2 - 1, 0]; if (mode === "run" && !keys.size && (e.pointerType === "mouse" || dragging)) aim(e); });
for (const n of ["pointerup", "pointercancel", "pointerleave"]) stage.addEventListener(n, (e) => { if (n !== "pointerup" || e.pointerType !== "mouse") want = [0, 0]; dragging = false; });
addEventListener("keydown", (e) => {
  if (mode !== "run" && mode !== "count") return;
  if (e.key === "Escape") go("replay", performance.now());
  if (ARROWS[e.key]) { e.preventDefault(); keys.add(e.key); }
});
addEventListener("keyup", (e) => { if (keys.delete(e.key) && !keys.size) want = [0, 0]; });
addEventListener("blur", () => { keys.clear(); want = [0, 0]; });

// Phones and tablets: tilting the device tilts the board. Dragging still works, and is all there is without a sensor.
const touch = matchMedia("(pointer: coarse)").matches, FULL_TILT = 16;   // degrees of the device that give MAX_DEG
let down = null, level = null, levelFrom = 0, lock = null;   // gravity seen by the device: now, and when the run started
const turned = () => screen.orientation?.angle ?? window.orientation ?? 0;
function onTilt(e) {
  if (e.beta === null || e.gamma === null) return;
  const b = rad(e.beta), g = rad(e.gamma);
  down = new THREE.Vector3(Math.cos(b) * Math.sin(g), -Math.sin(b), -Math.cos(b) * Math.cos(g));
}
/** Tilt since the run started, as a command for the board: right and down on the screen. */
function deviceTilt() {
  if (!level && performance.now() < levelFrom) return [0, 0];
  level ??= down.clone();
  const d = down.clone().applyQuaternion(new THREE.Quaternion().setFromUnitVectors(level, new THREE.Vector3(0, 0, -1)));
  const a = rad(turned()), v = [d.x * Math.cos(a) - d.y * Math.sin(a), -d.x * Math.sin(a) - d.y * Math.cos(a)].map((x) => Math.asin(clamp(x, -1, 1)) / rad(1) / FULL_TILT);
  const n = Math.max(1, Math.hypot(...v));
  return v.map((x) => x / n * MAX_DEG);
}
/** Starts the sensor. iOS asks the visitor first, and only right after a tap. */
async function askForTilt() {
  if (!touch || down || !window.DeviceOrientationEvent) return;
  try { if (DeviceOrientationEvent.requestPermission && await DeviceOrientationEvent.requestPermission() !== "granted") return; } catch { return; }
  addEventListener("deviceorientation", onTilt);
  for (let i = 0; i < 10 && !down; i++) await new Promise((ok) => setTimeout(ok, 50));
}
/** A run played by tilting has no touches, so the screen could switch off in the middle. */
function keepAwake(on) {
  const old = lock; lock = null; old?.then((l) => l?.release());
  if (on) lock = navigator.wakeLock?.request("screen").catch(() => null);
}
const relevel = () => { level = null; levelFrom = performance.now() + 400; };   // the hand is still moving
addEventListener("orientationchange", relevel); screen.orientation?.addEventListener?.("change", relevel); document.addEventListener("visibilitychange", relevel);

take.onclick = async () => { take.disabled = true; await askForTilt(); take.disabled = false; go("count", performance.now()); take.blur(); if (stage.getBoundingClientRect().bottom > innerHeight || stage.getBoundingClientRect().top < 0) stage.scrollIntoView({ block: "center", behavior: still ? "auto" : "smooth" }); };
back.onclick = () => go("replay", performance.now());

// ---------------------------------------------------------------- start
document.fonts.load("600 78px Fraunces").catch(() => {}).then(() => new GLTFLoader().parseAsync(bytes(DATA.glb).buffer, "")).then((g) => {
  attach(g.scene); stage.append(renderer.domElement); resize(); new ResizeObserver(resize).observe(stage);
  new IntersectionObserver((e) => { visible = e[0].isIntersecting; }).observe(stage);
  stage.classList.add("ready"); take.disabled = false; last = performance.now(); go("replay", last); requestAnimationFrame(frame);
  window.labyrinth = { get state() { return { mode, p: marble?.p, v: marble?.v, tilt: cmd, result }; } };
});
