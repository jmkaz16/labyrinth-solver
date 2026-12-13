// Versus screen: a person moves the marble and tries to beat the machine. The best route is never shown.
import { $, $$, esc, html, store, live, onLive, send, beep, confetti } from "./core.js";
import { PlatformScene } from "./scene.js";

export const versusTwin = new PlatformScene($("#vs-scene"), { distance: 0.7, look: 0.185 });
versusTwin.view("play");
const DOORS = ["a", "b", "c", "d"], FLAT = [90, 90, 90, 90, 90, 90];
const choice = Object.assign({ tour: true, from: "a", to: "d", where: "sim", ghost: false }, store.get("versus", {}));
const sec = (s) => s >= 60 ? `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}` : s.toFixed(1);
const labels = (s) => choice.tour ? s.tour : [choice.from, choice.to];
const busy = () => ["COUNT", "RUN"].includes(live.fast?.versus?.state);
let last = null, count = null, wanted = null, fresh = true;

// ---------------------------------------------------------------- choosing
function changed() { store.set("versus", choice); if (live.fast?.versus) send("versus_leave"); redraw(); }
function redraw() { fresh = true; }                      // with the next message
export function versusShown() { wanted = null; fresh = true; }

$("#vs-where").onclick = (e) => { if (e.target.dataset.v && !busy()) { choice.where = e.target.dataset.v; changed(); } };
$("#vs-control").onclick = async (e) => {
  const v = e.target.dataset.v;
  if (!v || busy()) return;
  wanted = v;
  if (!await send("versus_pad", { on: v === "pad" })) wanted = null;
  redraw();
};
$("#vs-ghost").onchange = (e) => { choice.ghost = e.target.checked; store.set("versus", choice); e.target.blur(); };
$("#vs-ghost").checked = choice.ghost;

async function begin() {
  if (await send("versus", { where: choice.where, labels: labels(live.slow) }) && choice.where === "sim") await startSoon();
}
/** The simulated marble is already at the door: straight to 3, 2, 1. */
async function startSoon() {
  for (let i = 0; i < 20 && !(live.fast.versus?.state === "WAIT" && live.fast.versus.at_start); i++) await new Promise((r) => setTimeout(r, 30));
  return send("versus_start");
}
$("#vs-body").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  b.blur();                                              // the space bar must not press it again
  const { door, side, vs } = b.dataset;
  if (vs === "tour") { choice.tour = true; changed(); }
  if (door) {
    choice.tour = false; choice[side] = door;
    if (choice.from === choice.to) choice[side === "from" ? "to" : "from"] = DOORS.find((d) => d !== door);
    changed();
  }
  if (vs === "play") begin();
  if (vs === "start") send("versus_start");
  if (vs === "leave") send("versus_leave");
});

// ---------------------------------------------------------------- arrow keys
const keys = new Set(), ARROWS = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
function push() {
  const v = [...keys].reduce((a, k) => [a[0] + ARROWS[k][0], a[1] + ARROWS[k][1]], [0, 0]);
  send("versus_input", { x: v[0], y: v[1], n: performance.timeOrigin + performance.now() });
}
document.addEventListener("keydown", (e) => {
  if (document.body.dataset.screen !== "versus" || $("#dialog").open || e.ctrlKey || e.altKey || e.metaKey) return;
  if (ARROWS[e.key]) { e.preventDefault(); if (!e.repeat) { keys.add(e.key); push(); } return; }
  if (e.key === " " || e.key === "Enter") {
    if (e.target.closest("button, input, select, summary") || e.repeat) return;
    e.preventDefault();
    const v = live.fast?.versus;
    if (!v || ["DONE", "VOID"].includes(v.state)) begin(); else if (v.state === "WAIT") send("versus_start");
  }
});
document.addEventListener("keyup", (e) => { if (keys.delete(e.key)) push(); });
addEventListener("blur", () => { if (keys.size) { keys.clear(); push(); } });
// the engine levels the board if it stops hearing from the page
setInterval(() => { if (keys.size) push(); }, 150);

// ---------------------------------------------------------------- drawing
function card(f, s) {
  const v = f.versus, rec = s.versus?.[choice.where]?.[labels(s).join("-")];
  if (!v || v.state === "VOID" || v.state === "DONE") {
    const top = !v ? '<span class="kicker">You against the machine</span><h1>Can you <em>beat it?</em></h1>'
      : v.state === "VOID" ? `<span class="kicker">${esc(v.why)}</span><h1>Attempt <em>not valid</em></h1>`
      : v.win == null ? `<span class="kicker">The machine has not done it yet</span><h1>First <em>time set</em></h1><div class="big">${sec(v.clock)}<small> s</small></div>`
      : `<span class="kicker">${v.win ? "Faster" : "Slower"} by ${Math.abs(v.clock - v.record.total).toFixed(1)} s</span><h1>${v.win ? "You <em>win!</em>" : "The machine <em>wins</em>"}</h1><div class="big">${sec(v.clock)}<small> s</small></div>`;
    const row = (side, t) => `<span>${t}</span>${DOORS.map((d) => `<button data-door="${d}" data-side="${side}" aria-label="${t} ${d}" aria-pressed="${!choice.tour && choice[side] === d}">${d}</button>`).join("")}`;
    return `${top}<div class="modes"><button class="mode" data-vs="tour" aria-pressed="${choice.tour}"><b>Tour</b><span>${s.tour.join(" → ")}</span></button></div>
      <div class="vs-doors">${row("from", "From")}${row("to", "To")}</div>
      <p class="gap">${rec != null ? `Time to beat: <b class="num">${sec(rec)} s</b>` : "The machine has not done it yet."}</p>
      <div class="row gap"><button class="btn" data-vs="play">${v ? "Play again" : "Play"}</button></div>`;
  }
  const name = `<span class="kicker">${v.where === "sim" ? "Simulation" : "Real platform"}</span>`, way = v.labels.length > 2 ? "Tour" : `Door ${v.labels[0]} to door ${v.labels[1]}`;
  if (v.state === "WAIT") return `${name}<h1>${v.at_start ? "Ready to <em>start</em>" : "Place the <em>marble</em>"}</h1>${v.why ? `<p class="gap"><b>${esc(v.why)}.</b></p>` : ""}<p class="gap">${v.at_start ? `${way}. Hands off the marble and press Start: the platform moves after 3, 2, 1.` : `At door ${v.labels[0]}.`}</p><div class="row gap"><button class="btn" data-vs="start" ${v.at_start ? "" : "disabled"}>Start</button><button class="btn ghost" data-vs="leave">Cancel</button></div>`;
  return `${name}<h1>${way}</h1><p class="gap">${v.state === "COUNT" ? "Get ready…" : "The doors count in order. Find your own way."}</p><div class="row gap"><button class="btn ghost" data-vs="leave">Give up</button></div>`;
}

function legsTable(v, s) {
  const list = v?.legs ?? labels(s).slice(1).map((g, i) => ({ start: labels(s)[i], goal: g, kind: i % 2 ? "return" : "maze", s: null }));
  return '<div class="vs-leg"><span></span><span class="num">You</span><span class="num">Machine</span></div>' + list.map((l, i) => {
    const m = v?.record?.legs[i];
    return `<div class="vs-leg ${v && i === v.leg && v.state === "RUN" ? "now" : ""}"><span>${l.start} → ${l.goal} <small>${l.kind}</small></span><span class="num ${l.s != null && m != null ? l.s < m ? "better" : "worse" : ""}">${l.s != null ? l.s.toFixed(1) : "–"}</span><span class="num">${m != null ? m.toFixed(1) : "–"}</span></div>`;
  }).join("");
}

function draw(f, s, slow) {
  const v = f.versus, sim = (v?.where ?? choice.where) === "sim", next = v ? v.legs[v.leg]?.goal : choice.tour ? null : choice.to;
  const sign = v && ["WAIT", "COUNT"].includes(v.state) ? v.labels[0] : next, rec = v?.record?.total ?? s.versus?.[choice.where]?.[labels(s).join("-")];
  // stage
  $("#vs-scene").hidden = !sim;
  const seen = !sim && f.view === "board" && live.image && s.map.version;
  $("#vs-board").hidden = !seen; $("#vs-empty").hidden = sim || !!seen;
  if (sim) {
    versusTwin.doors(s.versus?.doors, sign);
    versusTwin.set(v?.servos ?? FLAT, v?.ball ?? s.versus?.doors[labels(s)[0]] ?? null, choice.ghost ? v?.ghost : null);
  } else if (seen) {
    const c = $("#vs-img"), img = live.image;
    if (c.width !== img.width) { c.width = img.width; c.height = img.height; }
    c.getContext("2d").drawImage(img, 0, 0);
    html($("#vs-svg"), Object.entries(s.doors ?? {}).map(([k, [x, y]]) => `<g class="door ${k === sign ? "on" : ""}"><circle class="d" cx="${x}" cy="${y}" r="17"/><text class="l" x="${x}" y="${y + 6}">${k}</text></g>`).join("")
      + (f.seen ? `<circle cx="${f.seen[0]}" cy="${f.seen[1]}" r="24" fill="none" stroke="#FFFBF6" stroke-width="6"/><circle cx="${f.seen[0]}" cy="${f.seen[1]}" r="24" fill="none" stroke="#2B1B17" stroke-width="2.5"/>` : ""));
  } else html($("#vs-empty"), s.map.version ? "<h2>Board <em>not seen</em></h2><p>The whole board must be in view.</p>" : '<h2>Set up the board <em>first</em></h2><p>The camera has to see the doors. The simulation needs nothing.</p><div class="row"><button class="btn" data-go="setup">Open Setup</button></div>');
  // clock and result
  if (v) {
    const t = v.clock ?? 0, left = v.record ? v.record.total - t : null;
    $("#vs-clock").textContent = sec(t);
    html($("#vs-next"), v.state === "DONE" ? v.win == null ? "Finished" : v.win ? "<b>You win!</b>" : "The machine wins" : v.state === "VOID" ? "Not valid" : `Next door <b>${next}</b><small>${v.legs[v.leg]?.kind === "return" ? "around the maze" : "through the maze"}</small>`);
    html($("#vs-gap"), left == null ? "The machine has not done it yet" : `machine ${sec(v.record.total)} s`);
    $("#vs-bar").style.width = left == null ? "0" : `${Math.min(100, 100 * t / v.record.total)}%`;
    $("#vs-bar").className = left != null && left < 0 ? "late" : "";
  } else {
    $("#vs-clock").textContent = "0.0"; $("#vs-bar").style.width = "0";
    html($("#vs-next"), choice.tour ? `Tour<small>${s.tour.join(" → ")}</small>` : `Door <b>${choice.from}</b> to door <b>${choice.to}</b><small>through the maze</small>`);
    html($("#vs-gap"), rec != null ? `machine ${sec(rec)} s` : "The machine has not done it yet");
  }
  html($("#vs-count"), v?.count ? String(v.count) : v?.state === "RUN" && v.clock < 0.7 ? "Go!" : "");
  $("#vs-stick").hidden = v?.state !== "RUN";
  if (v?.state === "RUN") $("#vs-stick i").style.transform = `translate(${v.tilt[0] / v.limit * 30}px, ${v.tilt[1] / v.limit * 30}px)`;
  html($("#vs-note"), v?.lost ? "Marble not seen: take your hands away" : "");
  // the moments
  if (v?.count && v.count !== count) beep([440]);
  count = v?.count ?? null;
  if (v && last && v.state !== last.state) {
    if (v.state === "RUN") beep([880]);
    if (v.state === "DONE") { if (v.win !== false) { confetti(); beep([523, 659, 784, 1047]); } else beep([392, 330, 262]); }
  } else if (v && last && v.leg > last.leg) beep([660]);
  if (slow || v?.state !== last?.state || v?.leg !== last?.leg || v?.at_start !== last?.at_start) {
    html($("#vs-body"), card(f, s)); html($("#vs-legs"), legsTable(v, s));
    $$("#vs-where button").forEach((b) => { b.setAttribute("aria-pressed", b.dataset.v === choice.where); b.disabled = busy(); });
    if (wanted && (wanted === "pad") === !!f.pad) wanted = null;
    const control = wanted ?? (f.pad ? "pad" : "keys");
    $$("#vs-control button").forEach((b) => { b.setAttribute("aria-pressed", b.dataset.v === control); b.disabled = busy(); });
    html($("#vs-where-text"), choice.where === "sim" ? "The digital twin. The real platform does not move, and the machine has played in the same simulation." : "Look at the board, not at the screen: the camera only checks the doors.");
    html($("#vs-pad-text"), control === "keys" ? "Arrows tilt the board. Hold them to tilt more." : f.pad?.link ? s.demo ? "Simulated gamepad: it plays alone, badly." : "Connected. Left stick or D-pad to tilt, START to begin." : "Press the PS button of the gamepad.");
    $("#vs-ghost-row").hidden = choice.where !== "sim";
  }
  html($("#vs-score"), `<div><b>${v?.clock != null ? sec(v.clock) : "–"}</b><span>You</span></div><i>vs</i><div><b class="${rec == null ? "none" : ""}">${rec != null ? sec(rec) : "The machine has not done it yet"}</b><span>Machine</span></div>`);
  last = v ? { state: v.state, leg: v.leg, at_start: v.at_start } : null;
}
onLive((f, s, slow) => { if (document.body.dataset.screen === "versus") { draw(f, s, slow || fresh); fresh = false; } });
