// Shared pieces: live state, commands to the program, dialogs, notices, sounds and charts.
export const $ = (s, root = document) => root.querySelector(s);
export const $$ = (s, root = document) => [...root.querySelectorAll(s)];
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
/** innerHTML only when it changes: buttons keep their focus and clicks are not lost. */
export function html(el, text) { if (el._html !== text) { el._html = text; el.innerHTML = text; return true; } return false; }
export const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem("lab." + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem("lab." + k, JSON.stringify(v)); } catch { /* private window */ } },
};

// ---------------------------------------------------------------- state
export const live = { fast: null, slow: null, image: null };
const listeners = [];
let seen = 0;                                         // connected at least once
export const onLive = (f) => listeners.push(f);       // f(fast, slow, slowIsNew)

const SILENT_MS = 3000;                                // the program sends at least two messages per second
export function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  let heard = performance.now(), over = false;
  function lost() {                                   // closed, or the Wi-Fi went away without closing it
    if (over) return;
    over = true; clearInterval(watch); ws.onmessage = null; ws.close();
    if (seen) $("#offline").hidden = false;
    setTimeout(connect, 1200);
  }
  const watch = setInterval(() => { if (performance.now() - heard > SILENT_MS) lost(); }, 500);
  let busy = false, next = null;
  async function show(buffer) {
    const n = new DataView(buffer).getUint32(0, true);
    const data = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
    const jpeg = new Uint8Array(buffer, 4 + n);
    if (data.slow) live.slow = data.slow;
    if (!live.slow) return;
    live.fast = data;
    live.image?.close?.();
    live.image = jpeg.length && !document.hidden ? await createImageBitmap(new Blob([jpeg], { type: "image/jpeg" })).catch(() => null) : null;
    for (const f of listeners) f(live.fast, live.slow, !!data.slow);
  }
  ws.onmessage = async (m) => {                       // only the newest image is drawn
    ws.send("ok"); heard = performance.now();         // the next one can be sent
    seen = 1; $("#offline").hidden = true;
    if (busy) { next = m.data; return; }
    busy = true;
    try { await show(m.data); while (next) { const b = next; next = null; await show(b); } }
    catch (e) { console.error(e); }
    finally { busy = false; }
  };
  ws.onclose = lost;
}

export async function send(name, args = {}) {
  try {
    const r = await fetch(`/api/${name}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args) });
    const j = await r.json();
    if (!r.ok) { toast(j.error || "Not possible now", "error"); return false; }
    return true;
  } catch { toast("The program does not answer", "error"); return false; }
}

// ---------------------------------------------------------------- notices and dialogs
export function toast(text, kind = "info") {
  if ($$(".toast").some((t) => t.textContent === text)) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`; el.textContent = text;
  $("#toasts").append(el);
  setTimeout(() => el.remove(), kind === "error" ? 6500 : 3200);
}

/** Resolves to the form data, or null if cancelled. */
export function ask({ title, text, body = "", yes = "Continue", no = "Cancel" }) {
  const d = $("#dialog");
  d.innerHTML = `<form method="dialog"><h2>${title}</h2><p>${text}</p>${body}<div class="row"><button class="btn ghost" value="no" formnovalidate>${no}</button><button class="btn" value="yes">${yes}</button></div></form>`;
  d.returnValue = "no";
  d.showModal();
  d.querySelector("input")?.focus();
  // Enter accepts: the first submit button of the form would be Cancel
  d.querySelectorAll("input").forEach((i) => i.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); $("button[value=yes]", d).click(); } }));
  return new Promise((ok) => d.addEventListener("close", () => ok(d.returnValue === "yes" ? Object.fromEntries(new FormData($("form", d))) : null), { once: true }));
}

// ---------------------------------------------------------------- sound and confetti
let audio = null;
export function beep(notes) {
  if (!store.get("sound", false)) return;
  audio ??= new AudioContext();
  notes.forEach((f, i) => {
    const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime + i * 0.12;
    o.type = "triangle"; o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.18, t + 0.02); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.3);
    o.connect(g).connect(audio.destination); o.start(t); o.stop(t + 0.32);
  });
}

export function confetti() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const c = $("#confetti"), g = c.getContext("2d");
  c.width = innerWidth; c.height = innerHeight;
  const colours = ["#D2301E", "#EBB4AA", "#F3E3CF", "#2F6FA8", "#A6241A", "#D9E5EE"];
  const bits = Array.from({ length: 170 }, (_, i) => ({ x: innerWidth / 2 + (Math.random() - .5) * 260, y: innerHeight * .45, vx: (Math.random() - .5) * 17, vy: -6 - Math.random() * 13, a: Math.random() * 6, s: 6 + Math.random() * 8, c: colours[i % 6] }));
  const t0 = performance.now();
  (function draw(t) {
    g.clearRect(0, 0, c.width, c.height);
    if (t - t0 > 3400) return;
    g.globalAlpha = Math.min(1, (3400 - (t - t0)) / 700);
    for (const b of bits) {
      b.vy += .32; b.vx *= .985; b.x += b.vx; b.y += b.vy; b.a += .12;
      g.save(); g.translate(b.x, b.y); g.rotate(b.a); g.fillStyle = b.c; g.fillRect(-b.s / 2, -b.s / 4, b.s, b.s / 2 * Math.abs(Math.cos(b.a))); g.restore();
    }
    requestAnimationFrame(draw);
  })(t0);
}

// ---------------------------------------------------------------- charts
const RED = "#D2301E", BLUE = "#2F6FA8";
/** Small line chart (one unit, one or two series). Points: [t, v1, v2?]; null breaks the line. */
export class Chart {
  constructor(parent, { title, unit, names, min = null, max = null, digits = 1 }) {
    this.o = { title, unit, names, min, max, digits }; this.points = []; this.hover = null;
    const el = document.createElement("div");
    el.className = "chart";
    el.innerHTML = `<header><b>${title}</b>${names.map((n, i) => `<span><i style="background:${[RED, BLUE][i]}"></i>${n ? n + " " : ""}<output>–</output></span>`).join("")}<span>${unit}</span></header><canvas></canvas>`;
    parent.append(el);
    this.canvas = $("canvas", el); this.outs = $$("output", el);
    this.canvas.onpointermove = (e) => { this.hover = e.offsetX; this.draw(); };
    this.canvas.onpointerleave = () => { this.hover = null; this.draw(); };
  }
  draw(span = null) {
    this.span = span ?? this.span;
    const c = this.canvas, w = c.clientWidth, h = c.clientHeight, p = this.points, k = Math.min(devicePixelRatio, 2);
    if (!w) return;
    if (c.width !== Math.round(w * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k); }
    const g = c.getContext("2d"); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
    const n = this.o.names.length, values = p.flatMap((q) => q.slice(1, n + 1)).filter((v) => v != null);
    let lo = this.o.min ?? Math.min(0, ...values), hi = this.o.max ?? Math.max(1, ...values);
    if (this.o.max != null) hi = Math.max(hi, ...values);
    if (this.o.min != null) lo = Math.min(lo, ...values);
    const t1 = p.length ? p[p.length - 1][0] : 1, t0 = this.span ? t1 - this.span : p.length ? p[0][0] : 0;
    const left = 32, X = (t) => left + (w - left - 4) * (t - t0) / Math.max(1e-6, t1 - t0), Y = (v) => h - 5 - (h - 10) * (v - lo) / (hi - lo);
    g.font = "10px 'DM Mono'"; g.fillStyle = "#7D6A61"; g.textAlign = "right"; g.textBaseline = "middle"; g.lineWidth = 1; g.strokeStyle = "rgba(43,27,23,.12)";
    for (const v of lo < 0 ? [lo, 0, hi] : [lo, hi]) { g.beginPath(); g.moveTo(left, Y(v)); g.lineTo(w, Y(v)); g.stroke(); if (v !== 0 || lo === 0) g.fillText(Math.abs(v) >= 10 ? Math.round(v) : +v.toFixed(1), left - 5, Y(v)); }
    g.save(); g.beginPath(); g.rect(left, 0, w, h); g.clip();
    for (let i = n; i >= 1; i--) {
      g.beginPath(); g.strokeStyle = [RED, BLUE][i - 1]; g.lineWidth = 2; g.lineJoin = "round";
      let pen = false;
      for (const q of p) { if (q[i] == null) { pen = false; continue; } const x = X(q[0]), y = Y(q[i]); pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true; }
      g.stroke();
    }
    g.restore();
    let at = p[p.length - 1];
    if (this.hover != null && p.length) {
      const t = t0 + (this.hover - left) / (w - left - 4) * (t1 - t0);
      at = p.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a);
      g.strokeStyle = "rgba(43,27,23,.45)"; g.lineWidth = 1; g.beginPath(); g.moveTo(X(at[0]), 0); g.lineTo(X(at[0]), h); g.stroke();
    }
    this.outs.forEach((o, i) => { o.textContent = at && at[i + 1] != null ? at[i + 1].toFixed(this.o.digits) : "–"; });
  }
}
