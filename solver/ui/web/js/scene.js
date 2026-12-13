// 3D view of the platform: the pose is computed from the servo angles commanded by the firmware.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

// ---------------------------------------------------------------- geometry (tools/build_platform_glb.py), mm
const SERVO_DEG = [300, 0, 60, 120, 180, 240], SIDE = [-1, 1, -1, 1, -1, 1];
const HORN_R = 62, HORN_L = 16, HORN_Y = 95, JOINT_Y = 195, JOINT_R = 84, JOINT_W = 8.4;
const UP_SIGN = [1, -1, 1, -1, 1, -1];              // servo angle above 90 raises this horn
const rad = (d) => d * Math.PI / 180;
const out = SERVO_DEG.map((a) => new THREE.Vector3(-Math.cos(rad(a)), 0, Math.sin(rad(a))));
const side = SERVO_DEG.map((a, i) => new THREE.Vector3(Math.sin(rad(a)), 0, Math.cos(rad(a))).multiplyScalar(SIDE[i]));
const shaft = out.map((o) => o.clone().multiplyScalar(HORN_R).setY(HORN_Y));
// plate joints: three pairs, each shared by two neighbour servos
const PAIR_DEG = [-30, -30, 90, 90, 210, 210];
const joint = PAIR_DEG.map((a, i) => {
  const s = SIDE[i] * JOINT_W, c = Math.cos(rad(a)), n = Math.sin(rad(a));
  return new THREE.Vector3(-(JOINT_R * c - s * n), 0, JOINT_R * n + s * c);
});

export function hornTip(i, angle) {
  const h = rad((angle - 90) * UP_SIGN[i]);
  return shaft[i].clone().addScaledVector(side[i], HORN_L * Math.cos(h)).setY(HORN_Y + HORN_L * Math.sin(h));
}
const ROD = joint.map((p, i) => p.clone().setY(JOINT_Y).distanceTo(hornTip(i, 90)));

function solve6(A, b) {                             // Gauss with pivoting, 6x6
  const n = 6, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-9) return null;
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

/** Forward kinematics: plate pose [x, y, z mm, rx, ry, rz rad] whose six rods keep their length. */
export function platePose(angles, start = [0, 0, 0, 0, 0, 0]) {
  const tips = angles.map((a, i) => hornTip(i, a));
  const euler = new THREE.Euler(), v = new THREE.Vector3();
  const errors = (q) => {
    euler.set(q[3], q[4], q[5], "YXZ");
    return joint.map((p, i) => v.copy(p).applyEuler(euler).add({ x: q[0], y: q[1] + JOINT_Y, z: q[2] }).distanceTo(tips[i]) - ROD[i]);
  };
  let q = [...start];
  for (let it = 0; it < 25; it++) {
    const e = errors(q), size = Math.hypot(...e);
    if (size < 1e-3) break;
    const J = e.map(() => []);
    for (let k = 0; k < 6; k++) {
      const h = k < 3 ? 1e-2 : 1e-4, p = [...q]; p[k] += h;
      errors(p).forEach((x, i) => { J[i][k] = (x - e[i]) / h; });
    }
    // damped least squares: the impossible corners of the range stay finite
    const scale = [1, 1, 1, 60, 60, 60], A = [], b = [];
    for (let r = 0; r < 6; r++) {
      A.push(Array.from({ length: 6 }, (_, c) => J.reduce((s, row) => s + row[r] * row[c], 0) + (r === c ? 1e-3 * scale[r] ** 2 : 0)));
      b.push(-J.reduce((s, row, i) => s + row[r] * e[i], 0));
    }
    const d = solve6(A, b);
    if (!d) break;
    const k = Math.min(1, 12 / Math.hypot(d[0], d[1], d[2], d[3] * 60, d[4] * 60, d[5] * 60));
    q = q.map((x, i) => x + k * d[i]);
  }
  return q;
}

// ---------------------------------------------------------------- scene
const PX_M = 1 / 2691.5;                            // metres per canvas pixel
let model = null;
const loadModel = () => (model ??= new GLTFLoader().loadAsync("models/platform.glb"));

export class PlatformScene {
  constructor(el, { controls = true, distance = 0.62, look = 0.125 } = {}) {
    this.el = el; this.distance = distance;
    this.angles = [90, 90, 90, 90, 90, 90]; this.shown = [...this.angles]; this.pose = [0, 0, 0, 0, 0, 0];
    this.ball = null; this.active = false; this.dirty = true;
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.12;
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
    el.append(r.domElement);
    const s = this.scene = new THREE.Scene();
    const pm = new THREE.PMREMGenerator(r);
    s.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture; s.environmentIntensity = 0.55;
    const sun = new THREE.DirectionalLight(0xfff1e2, 2.1);
    sun.position.set(0.25, 0.75, 0.35); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -0.25, right: 0.25, top: 0.25, bottom: -0.25, near: 0.1, far: 1.6 });
    sun.shadow.bias = -0.0004; sun.shadow.radius = 5; s.add(sun);
    const floor = new THREE.Mesh(new THREE.CircleGeometry(0.6, 48), new THREE.ShadowMaterial({ opacity: 0.17, color: 0x6b2a1c }));
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; s.add(floor);
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 10);
    this.controls = new OrbitControls(this.camera, r.domElement);
    Object.assign(this.controls, { enabled: controls, enableDamping: true, enablePan: false, minDistance: 0.3, maxDistance: 1.5, maxPolarAngle: 1.62 });
    this.controls.target.set(0, look, 0);
    this.controls.addEventListener("change", () => { this.dirty = true; });
    this.view("iso");
    new ResizeObserver(() => this.resize()).observe(el);
    loadModel().then((g) => this.attach(g.scene.clone(true)));
    const loop = () => { requestAnimationFrame(loop); if (this.active && el.clientWidth) this.frame(); };
    loop();
  }

  attach(root) {
    root.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    this.scene.add(root); this.root = root;
    this.plate = root.getObjectByName("platform");
    this.parts = SERVO_DEG.map((_, i) => ({
      horn: root.getObjectByName(`horn_${i + 1}`), rod: root.getObjectByName(`rod_${i + 1}`),
      a: root.getObjectByName(`ball_${i + 1}a`), b: root.getObjectByName(`ball_${i + 1}b`),
    }));
    this.parts.forEach((p) => { p.q0 = p.horn.quaternion.clone(); });
    const box = new THREE.Box3().setFromObject(root.getObjectByName("maze_body"));
    this.mazeBox = box.clone().translate(new THREE.Vector3(0, -this.plate.position.y, 0));
    this.marble = new THREE.Mesh(new THREE.SphereGeometry(0.008, 32, 20), new THREE.MeshStandardMaterial({ color: 0x3fcf74, roughness: 0.25 }));
    this.marble.castShadow = true; this.marble.visible = false; this.plate.add(this.marble);
    this.ghost = new THREE.Mesh(this.marble.geometry, new THREE.MeshStandardMaterial({ color: 0x2f6fa8, roughness: 0.4, transparent: true, opacity: 0.45 }));
    this.ghost.visible = false; this.plate.add(this.ghost);
    if (this.signs) this.doors(...this.signs);
    this.dirty = true;
  }

  view(name) {
    const d = this.distance, p = { iso: [0.5, 0.55, 0.74], top: [0, 1.06, 0.001], play: [0, 1.0, 0.36], front: [0, 0.2, 1.05], side: [1.05, 0.2, 0] }[name];
    this.camera.position.set(p[0] * d, p[1] * d, p[2] * d);
    this.controls.update(); this.dirty = true;
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h); this.camera.aspect = w / h;
    this.camera.fov = w / h < 1.2 ? 32 * 1.2 / (w / h) : 32;
    this.camera.updateProjectionMatrix(); this.dirty = true;
  }

  /** angles: six servo degrees. ball and ghost (marble of the machine): canvas px, or null. */
  set(angles, ball, ghost = null) { this.angles = angles; this.ball = ball; this.other = ghost; }

  /** canvas px -> point of the plate: canvas x -> X, canvas y -> Z (door d at the front). */
  onPlate(x, y, up) { return [this.mazeBox.min.x + (x - 20) * PX_M, this.mazeBox.min.y + 0.002 + up, this.mazeBox.min.z + (y - 20) * PX_M]; }

  /** Letters over the doors; the next one in red. */
  doors(list, next) {
    const key = JSON.stringify([list, next]);
    if (!this.plate) { this.signs = [list, next]; return; }
    if (this.doorKey === key) return;
    this.doorKey = key; this.letters?.forEach((m) => { m.material.map.dispose(); m.material.dispose(); m.removeFromParent(); });
    this.letters = Object.entries(list ?? {}).map(([k, [x, y]]) => {
      const c = document.createElement("canvas"), g = c.getContext("2d"), on = k === next; c.width = c.height = 128;
      g.beginPath(); g.arc(64, 64, 56, 0, 7); g.fillStyle = on ? "#D2301E" : "#FFFBF6"; g.fill(); g.lineWidth = 7; g.strokeStyle = "#D2301E"; g.stroke();
      g.fillStyle = on ? "#fff" : "#8E1D14"; g.font = "600 74px Fraunces, Georgia, serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(k, 64, 60);
      const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
      const m = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false, toneMapped: false }));
      const size = on ? 0.026 : 0.018; m.scale.set(size, size, 1);
      m.position.set(...this.onPlate(x, y + (y < 330 ? -44 : 44), 0.03)); this.plate.add(m);
      return m;
    });
    this.dirty = true;
  }

  frame() {
    this.controls.update();
    if (this.root) {
      let moving = 0;
      this.shown = this.shown.map((a, i) => { const d = this.angles[i] - a; moving = Math.max(moving, Math.abs(d)); return a + d * 0.35; });
      if (moving > 0.05 || this.first === undefined) { this.first = 1; this.apply(); this.dirty = true; }
      const m = this.marble, b = this.ball;
      if (m.visible !== !!b) { m.visible = !!b; this.dirty = true; }
      if (b) { m.position.set(...this.onPlate(...b, 0.011)); this.dirty = true; }
      const o = this.other;
      if (this.ghost.visible !== !!o) { this.ghost.visible = !!o; this.dirty = true; }
      if (o) { this.ghost.position.set(...this.onPlate(...o, 0.011)); this.dirty = true; }
    }
    if (this.dirty) { this.dirty = false; this.renderer.render(this.scene, this.camera); }
  }

  apply() {
    const q = this.pose = platePose(this.shown, this.pose);
    this.plate.position.set(q[0] / 1000, (JOINT_Y + q[1]) / 1000, q[2] / 1000);
    this.plate.rotation.set(q[3], q[4], q[5], "YXZ");
    const up = new THREE.Vector3(0, 1, 0), z = new THREE.Vector3(0, 0, 1);
    this.plate.updateMatrix();
    this.parts.forEach((p, i) => {
      const tip = hornTip(i, this.shown[i]).divideScalar(1000);
      const top = joint[i].clone().divideScalar(1000).applyMatrix4(this.plate.matrix);
      p.horn.quaternion.copy(p.q0).multiply(new THREE.Quaternion().setFromAxisAngle(z, rad((this.shown[i] - 90) * UP_SIGN[i])));
      const d = top.clone().sub(tip), len = d.length();
      p.rod.position.copy(tip); p.rod.scale.set(1, len, 1); p.rod.quaternion.setFromUnitVectors(up, d.normalize());
      p.a.position.copy(tip); p.b.position.copy(top);
    });
  }
}
