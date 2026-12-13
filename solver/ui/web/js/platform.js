// Platform screen: manual control of the Stewart platform with its 3D model in the centre.
import { $, $$, esc, html, store, live, onLive, send } from "./core.js";
import { PlatformScene } from "./scene.js";
import { gamepad } from "./gamepad.js";

const scene = new PlatformScene($("#scene"), { distance: 0.78 });
export const move = (kind, args) => send("move", { kind, args });
const raw = (c) => move("raw", [c]);

// ---------------------------------------------------------------- pad, positions and sequences
const arrow = { up: "M12 19V5M5 12l7-7 7 7", down: "M12 5v14M5 12l7 7 7-7", left: "M19 12H5M12 5l-7 7 7 7", right: "M5 12h14M12 5l7 7-7 7", ccw: "M4 9a8.5 8.5 0 1 1-.5 5M4 3v6h6", cw: "M20 9a8.5 8.5 0 1 0 .5 5M20 3v6h-6" };
const PADS = {
  tilt: [null, ["f", "up"], null, ["l", "left"], ["H", "Home"], ["r", "right"], null, ["b", "down"], null],
  move: [["U", "Up"], ["F", "up"], ["D", "Down"], ["L", "left"], ["H", "Home"], ["R", "right"], null, ["B", "down"], null],
  turn: [["a", "ccw"], ["H", "Home"], ["d", "cw"]],
};
function pad(mode) {
  store.set("pad", mode);
  $$("#pad-mode button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === mode));
  $("#pad").innerHTML = PADS[mode].map((k) => !k ? "<span></span>" : `<button data-raw="${k[0]}" class="${k[0] === "H" ? "c" : ""}" ${arrow[k[1]] ? `aria-label="${mode} ${k[1]}"` : ""}>${arrow[k[1]] ? `<svg viewBox="0 0 24 24"><path d="${arrow[k[1]]}"/></svg>` : k[1]}</button>`).join("");
}
$("#pad-mode").onclick = (e) => { if (e.target.dataset.v) pad(e.target.dataset.v); };
pad(store.get("pad", "tilt"));
const buttons = (list) => list.map(([c, t]) => `<button data-raw="${c}">${t}</button>`).join("");
$("#poses").innerHTML = buttons([["U", "Up"], ["D", "Down"], ["1", "Quadrant 1"], ["2", "Quadrant 2"], ["3", "Quadrant 3"], ["4", "Quadrant 4"], ["H", "Home"], ["X", "Release servos"]]);
$("#seqs").innerHTML = buttons([["s", "Turn both ways"], ["S", "Square"], ["T", "Cross"], ["o", "Circle"], ["O", "Tilt around"], ["m", "Startup"], ["z", "Random"]]);
$("#platform").addEventListener("click", (e) => { const b = e.target.closest("[data-raw]"); if (b) { raw(b.dataset.raw); resetSliders(); } });

// ---------------------------------------------------------------- sliders
const SLIDERS = {
  tilt: [["Pitch", -90, 90, 0, "pitch"], ["Roll", -90, 90, 0, "roll"]],
  move: [["Forward / back", -90, 90, 0], ["Left / right", -90, 90, 0]],
  plat: [["x", 0, 180, 90], ["y", 0, 180, 90]],
};
const fill = (i) => i.style.setProperty("--fill", `${100 * (i.value - i.min) / (i.max - i.min)}%`);
function label(i) {
  const axis = i.dataset.axis, o = axis && live.slow?.options.find((x) => x.key === `serial.units_per_deg_${axis}`);
  i.previousElementSibling.textContent = o ? `${i.value} u · ${(i.value / o.value).toFixed(1)}°` : i.value;
}
for (const [kind, list] of Object.entries(SLIDERS)) {
  const box = $(`[data-sliders=${kind}]`);
  box.innerHTML = list.map(([n, lo, hi, v, axis]) => `<label class="slider"><span>${n}</span><output>${v}</output><input type="range" min="${lo}" max="${hi}" value="${v}" data-zero="${v}" ${axis ? `data-axis="${axis}"` : ""}></label>`).join("");
  const inputs = $$("input", box);
  inputs.forEach((i) => { fill(i); i.oninput = () => { fill(i); label(i); later(kind, inputs.map((x) => +x.value)); }; });
}
// the newest value only, at most 25 times per second
const waiting = {};
function later(kind, args, key = kind) {
  const w = waiting[key] ??= { t: 0, timer: null };
  clearTimeout(w.timer);
  const go = () => { w.t = performance.now(); move(kind, args); };
  const left = 40 - (performance.now() - w.t);
  left <= 0 ? go() : w.timer = setTimeout(go, left);
}
function resetSliders(kind) {
  $$(kind ? `[data-sliders=${kind}] input` : "[data-sliders] input").forEach((i) => { i.value = i.dataset.zero; fill(i); label(i); });
}
$$("[data-reset]").forEach((b) => { b.onclick = () => { resetSliders(); raw("H"); }; });

// ---------------------------------------------------------------- servos
$("#servos").innerHTML = [1, 2, 3, 4, 5, 6].map((n) => `<label class="servo"><b>${n}</b><input type="range" min="0" max="180" value="90" data-n="${n}" aria-label="Servo ${n}"><span class="num">90</span></label>`).join("");
const servo = $$("#servos input");
servo.forEach((i) => { fill(i); i.oninput = () => { fill(i); i.nextElementSibling.textContent = i.value; i.touched = performance.now(); later("servo", [+i.dataset.n, +i.value]); }; });

// ---------------------------------------------------------------- console
$("#raw").onsubmit = (e) => { e.preventDefault(); const i = $("#raw-in"), v = i.value.trim(); if (v) { raw(v); i.value = ""; resetSliders(); } };
$("#ask-status").onclick = () => { $("#ask-status").closest("details").open = true; raw("?"); };

// ---------------------------------------------------------------- view and keyboard
$("#views").onclick = (e) => { if (e.target.dataset.v) scene.view(e.target.dataset.v); };
const KEYS = { ArrowUp: "f", ArrowDown: "b", ArrowLeft: "l", ArrowRight: "r", w: "F", s: "B", a: "L", d: "R", " ": "H", x: "X" };
document.addEventListener("keydown", (e) => {
  if (document.body.dataset.screen !== "platform" || $("#dialog").open || e.repeat || e.ctrlKey || e.altKey || e.metaKey) return;
  if (live.fast?.pad || e.target.closest("input, select")) return;        // arrows move the slider that has the focus
  const c = KEYS[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (c) { e.preventDefault(); raw(c); resetSliders(); }
});

onLive((f, s, slow) => {
  scene.active = document.body.dataset.screen === "platform";
  if (!scene.active) return;
  scene.set(f.servos ?? scene.angles, null);
  gamepad(f.pad);
  html($("#readout"), `<div><b>${f.tilt[0].toFixed(1)}°</b>roll, right side down</div><div><b>${f.tilt[1].toFixed(1)}°</b>pitch, door d down</div>`);
  if (f.servos) servo.forEach((i, k) => {
    if (document.activeElement === i && performance.now() - (i.touched ?? 0) < 1200) return;
    const v = Math.round(f.servos[k]);
    if (+i.value !== v) { i.value = v; fill(i); i.nextElementSibling.textContent = v; }
  });
  if (!slow) return;
  $$("[data-axis]").forEach(label);
  const l = s.link;
  html($("#scene-state"), `<i class="dot ${l.real ? l.ready ? "ok" : "" : "warn"}"></i>${!l.ready ? "Board starting…" : l.real ? `Moving the real platform (${esc(l.name)})` : "Simulated: nothing moves"}`);
  html($("#servo-sum"), l.released ? "released" : f.servos_known ? "degrees" : "random, approximate");
  const c = $("#console"), end = c.scrollHeight - c.scrollTop - c.clientHeight < 30;
  if (html(c, l.lines.map((x) => `<div class="${x[0] === ">" ? "tx" : ""}">${esc(x)}</div>`).join("")) && end) c.scrollTop = c.scrollHeight;
});
