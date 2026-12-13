// Lab screen: checks, tests, settings and past runs.
import { $, $$, esc, html, live, onLive, send, toast, ask, Chart } from "./core.js";

// ---------------------------------------------------------------- tests and tools
const TESTS = [
  { id: "unit", name: "Automatic tests", text: "All the code, without hardware. About a minute." },
  { id: "serial", name: "Serial link", text: "Reply time, errors and watchdog of the Arduino.", moves: "The platform tilts a little several times. Take the marble out and keep your hands away." },
  { id: "degrees", name: "Real degrees per axis", text: "Measure the tilt with the level of a phone." },
];
const TOOLS = [["fingers", "Finger selector"], ["tracker", "Marble tracker"], ["colors", "Colour ranges"], ["lens", "Lens calibration"]];
$("#tools").innerHTML = TOOLS.map(([id, n]) => `<button data-job="${id}">${n}</button>`).join("");
$("#tests").innerHTML = TESTS.map((t) => `<div class="test"><b>${t.name}</b><button class="btn ghost" data-job="${t.id}">Run</button><p>${t.text}</p><div class="out" id="out-${t.id}"></div></div>`).join("");

$("#lab").addEventListener("click", (e) => { const id = e.target.closest("[data-job]")?.dataset.job; if (id) launch(id); });
/** Runs a test or a tool, or closes it if it is open. Setup uses it too. */
export async function launch(id) {
  if (live.slow?.job?.running && live.slow.job.name === id) { send("stop_job"); return; }
  if (id === "degrees") { degrees(); return; }
  const t = TESTS.find((x) => x.id === id);
  if (t?.moves && !await ask({ title: "This test <em>moves</em> the platform", text: t.moves, yes: "Run the test" })) return;
  if (["colors", "lens"].includes(id) && !await ask({ title: "Open the <em>tool</em>?", text: "It uses its own window and takes the camera until you close it. If you save there, settings.yaml changes for everybody." + (id === "colors" ? " The board has to be placed and the map built again afterwards, so do it before the other steps." : ""), yes: "Open" })) return;
  send("job", { name: id });
}

/** Same procedure as tests/test_units_per_deg.py, with the 3D view showing what should happen. */
async function degrees() {
  const s = live.slow, U = 60;
  if (!s.link.real) { toast("Connect the Arduino first: the degrees are measured on the real platform", "error"); return; }
  if (!await ask({ title: "Real degrees <em>per axis</em>", text: `The platform tilts four times, ${U} units to each side. Put a phone with a level app flat on the board, without the marble, and set it to zero.`, yes: "Start, it will move" })) return;
  if (!await send("screen", { name: "platform" })) return;
  const move = (a) => send("move", { kind: "tilt", args: a });
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const got = {};
  const steps = [["pitch", 1, "the side of door d"], ["pitch", -1, "the side of doors a, b, c"], ["roll", 1, "the right side"], ["roll", -1, "the left side"]];
  $("#dialog").classList.add("low");
  try {
    for (const [axis, sign, side] of steps) {
      if (!await move(axis === "pitch" ? [sign * U, 0] : [0, sign * U])) return;
      await wait(500);
      let v = null;
      while (v === null) {
        const r = await ask({ title: `${axis[0].toUpperCase() + axis.slice(1)} <em>${sign > 0 ? "+" : "−"}${U}</em>`, text: `Now ${side} should be lower, as in the 3D view. If another side went down, cancel: the signs are wrong.`, body: '<label>Degrees on the phone<input name="v" inputmode="decimal" placeholder="5.2"></label>', yes: "Next" });
        if (!r) return;
        v = Math.abs(parseFloat(r.v.replace(",", "."))) || null;
        if (v === null) toast("Type the degrees, for example 5.2", "error");
      }
      (got[axis] ??= []).push(v);
      await move([0, 0]); await wait(500);
    }
    const r = Object.fromEntries(Object.entries(got).map(([k, [a, b]]) => [k, { u: U / ((a + b) / 2), odd: Math.abs(a - b) / ((a + b) / 2) > 0.15, a, b }]));
    const ok = await ask({ title: "Units <em>per degree</em>", text: "These values can be used now, only in this interface.", body: Object.entries(r).map(([k, v]) => `<p><b>${k}</b> +${v.a}° / −${v.b}° → <span class="num">${v.u.toFixed(1)} u/°</span>${v.odd ? "<br>The two sides differ by more than 15 %: check the centre of the servos." : ""}</p>`).join(""), yes: "Use them", no: "Discard" });
    if (ok) for (const k of ["pitch", "roll"]) await send("option", { key: `serial.units_per_deg_${k}`, value: +r[k].u.toFixed(1) });
  } finally {
    $("#dialog").classList.remove("low");
    await move([0, 0]);
    send("screen", { name: "lab" });
  }
}

function job(j) {
  for (const t of TESTS) {
    const mine = j?.name === t.id;
    const b = $(`#tests [data-job=${t.id}]`);
    html(b, mine && j.running ? "Stop" : "Run");
    if (!mine) continue;
    const n = j.passed + j.failed;
    const verdict = j.running ? `${n} done${j.failed ? `, ${j.failed} failed` : ""}…` : j.code === 0 ? `All right: ${j.ran ?? j.passed} passed` : j.ran === null && !j.failed ? "Stopped" : `${j.failed} failed`;
    html($(`#out-${t.id}`), `${j.running && t.id === "unit" ? `<div class="progress"><i style="width:${Math.min(98, n / 2.3)}%"></i></div>` : ""}<b>${verdict}</b>${j.failed || t.id === "serial" ? `<pre>${esc(j.tail.join("\n"))}</pre>` : ""}`);
  }
  $$("#tools button").forEach((b) => html(b, (j?.running && j.name === b.dataset.job ? "Close " : "") + TOOLS.find((t) => t[0] === b.dataset.job)[1]));
  const off = !live.slow.windows;
  $$("#tools button").forEach((b) => { b.disabled = off; }); $("#tools-off").hidden = !off;
}

// ---------------------------------------------------------------- settings
const fill = (i) => i.style.setProperty("--fill", `${100 * (i.value - i.min) / (i.max - i.min)}%`);
function settings(list) {
  const box = $("#options");
  if (!box.children.length) {
    box.innerHTML = list.map((o) => `<div class="opt" data-key="${o.key}">${o.choices ? `<label>${o.label}</label><div class="seg">${o.choices.map((c, i) => `<button data-v="${c}">${o.names[i]}</button>`).join("")}</div>` : `<label class="slider"><span>${o.label}</span><output></output><input type="range" min="${o.min}" max="${o.max}" step="${o.step}"></label>`}</div>`).join("");
    $$(".seg button", box).forEach((b) => { b.onclick = () => send("option", { key: b.closest(".opt").dataset.key, value: b.dataset.v }); });
    $$("input", box).forEach((i) => {
      const o = list.find((x) => x.key === i.closest(".opt").dataset.key), out = i.previousElementSibling;
      i.show = () => { fill(i); out.textContent = `${+(+i.value).toFixed(2)} ${o.unit}`; };
      i.oninput = () => { i.busy = true; i.show(); };
      i.onchange = async () => { await send("option", { key: o.key, value: +i.value }); setTimeout(() => { i.busy = false; }, 400); };
    });
  }
  for (const o of list) {
    const el = $(`.opt[data-key="${o.key}"]`, box);
    el.classList.toggle("changed", o.value !== o.default);
    el.title = `Default: ${o.default} ${o.unit ?? ""}`;
    if (o.choices) $$("button", el).forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === o.value));
    else { const i = $("input", el); if (!i.busy) { i.value = o.value; i.show(); } }
  }
}
$("#reset-options").onclick = () => send("reset_options");
$("#run-check").onclick = () => send("check");

// ---------------------------------------------------------------- past runs
let runs = [], current = null, data = null, playT = null, timer = 0, seenRuns = null, photo = null;
const charts = [
  new Chart($("#run-charts"), { title: "Speed", unit: "px/s", names: [""], min: 0, digits: 0 }),
  new Chart($("#run-charts"), { title: "Tilt", unit: "°", names: ["roll", "pitch"] }),
];
export async function labShown() {
  const r = await fetch("/api/runs").then((x) => x.json()).catch(() => null);
  if (!r) return;
  runs = r.runs;
  html($("#best"), Object.entries(r.best).sort().map(([k, v]) => `<div><b>${v.s.toFixed(1)} s</b><span>${esc(k)}</span></div>`).join("") || "<span>The best time of each leg appears here after the first real game.</span>");
  $("#run-list").innerHTML = runs.map((x) => `<button class="run" data-run="${x.name}"><span>${x.mode === "tour" ? "Tour" : "Select"}${x.demo ? " · demo" : ""}</span><span class="num">${x.total_s != null ? x.total_s.toFixed(1) + " s" : "–"}</span><small>${x.date} ${x.time}</small></button>`).join("") || '<p class="hint">No games yet.</p>';
  if (runs.length) open(runs.some((x) => x.name === current) ? current : runs[0].name);
  else $("#run-info").innerHTML = "<h2>No games <em>yet</em></h2>";
}
$("#run-list").onclick = (e) => { const b = e.target.closest("[data-run]"); if (b) open(b.dataset.run); };

async function open(name) {
  current = name;
  $$(".run").forEach((b) => b.dataset.run === name ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current"));
  const d = await fetch(`/api/runs/${name}`).then((x) => x.json()).catch(() => null);
  if (!d || current !== name) return;
  data = d; playT = null; photo = null;
  const legs = d.legs.map((l) => `<div class="leg done"><i></i><span>${esc(l.start)} → ${l.goal} <small>${l.kind}${l.by_hand ? ", by hand" : ""}</small></span><span class="num">${l.s.toFixed(1)} s</span></div>`).join("");
  $("#run-info").innerHTML = `<span class="kicker">${d.date} ${d.time}${d.demo ? " · demo" : ""}</span><h2>${d.mode === "tour" ? "Tour" : "Select"} <em>${d.total_s != null ? d.total_s.toFixed(1) + " s" : "not finished"}</em></h2><div class="legs gap">${legs}</div><p class="hint">Marble seen in ${d.seen} % of the images.</p><div class="row gap"><button class="btn" id="re-play">Replay</button><a class="btn ghost" style="text-decoration:none" href="/api/runs/${name}/csv" download>Download CSV</a></div><input type="range" id="re-pos" min="0" max="1" step="0.001" value="1" aria-label="Moment" class="gap">`;
  $("#re-play").onclick = () => { if (timer) stopReplay(); else startReplay(); };
  $("#re-pos").oninput = (e) => { stopReplay(); const [a, b] = span(); playT = a + (b - a) * e.target.value; drawReplay(); };
  fill($("#re-pos"));
  const t0 = span()[0];
  charts[0].points = d.track.map((r) => [r[0] - t0, r[5]]);
  charts[1].points = d.track.map((r) => [r[0] - t0, r[4], -r[3]]);       // same signs as the live view
  charts.forEach((c) => c.draw(0));
  const img = new Image();
  img.onload = () => { if (current === name) { photo = img; drawReplay(); } };
  img.src = `/api/runs/${name}/board.jpg`;
  stopReplay(); drawReplay();
}
const span = () => data.track.length ? [data.track[0][0], data.track.at(-1)[0]] : [0, 1];
function startReplay() {
  const [a, b] = span(), t0 = performance.now(), from = playT == null || playT >= b - 0.05 ? a : playT;
  const speed = 4;
  $("#re-play").textContent = "Pause replay";
  const tick = (t) => {
    playT = Math.min(b, from + (t - t0) / 1000 * speed);
    drawReplay();
    if (playT >= b) stopReplay(); else timer = requestAnimationFrame(tick);
  };
  timer = requestAnimationFrame(tick);
}
function stopReplay() { cancelAnimationFrame(timer); timer = 0; const b = $("#re-play"); if (b) b.textContent = "Replay ×4"; }
function drawReplay() {
  const g = $("#replay").getContext("2d"), tr = data.track, [a, b] = span(), end = playT ?? b;
  g.globalAlpha = 1; g.fillStyle = "#EFE1D3"; g.fillRect(0, 0, 640, 661);
  if (photo) g.drawImage(photo, 0, 0, 640, 661);
  g.fillStyle = "rgba(251,244,236,.45)"; g.fillRect(0, 0, 640, 661);
  g.lineCap = "round"; g.lineWidth = 5;
  // one hue, darker where the marble is faster
  const shade = (v) => { const k = Math.min(1, v / 200), c = (p, q) => Math.round(p + (q - p) * k); return `rgb(${c(236, 110)},${c(150, 14)},${c(136, 10)})`; };
  let last = null;
  for (const r of tr) {
    if (r[0] > end) break;
    if (last && r[0] - last[0] < 1) { g.strokeStyle = shade(r[5]); g.beginPath(); g.moveTo(last[1], last[2]); g.lineTo(r[1], r[2]); g.stroke(); }
    last = r;
  }
  if (last) { g.fillStyle = "#3FCF74"; g.strokeStyle = "#2B1B17"; g.lineWidth = 3; g.beginPath(); g.arc(last[1], last[2], 20, 0, 7); g.fill(); g.stroke(); }
  g.fillStyle = "#2B1B17"; g.font = "600 15px Figtree"; g.fillText("Lighter: slow    Darker: fast", 14, 652);
  const p = $("#re-pos"); if (p && timer) { p.value = (end - a) / (b - a); } if (p) fill(p);
}

onLive((f, s, slow) => {
  if (!slow) return;
  if (seenRuns !== s.runs) { if (seenRuns !== null && s.screen === "lab") labShown(); seenRuns = s.runs; }
  if (s.screen !== "lab") return;
  html($("#lab-checks"), s.checks.map((c) => `<div class="check ${c.ok ? "ok" : ""}"><span class="mark">${c.ok ? "✓" : "!"}</span><span>${esc(c.name)}</span><span>${esc(c.info)}</span></div>`).join(""));
  settings(s.options); job(s.job);
});
