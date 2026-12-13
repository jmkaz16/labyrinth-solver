// Top bar, navigation and the Play and Setup screens.
import { $, $$, esc, html, store, live, onLive, connect, send, toast, ask, beep, confetti, Chart } from "./core.js";
import { PlatformScene } from "./scene.js";
import "./platform.js";
import { labShown, launch } from "./lab.js";
import { versusShown, versusTwin } from "./versus.js";

const twin = new PlatformScene($("#twin"), { controls: true, distance: 0.6 });
const PLAYING = ["PLAYING", "RETURN"];
let shown = "play", notesSeen = null, lastState = "IDLE", celebrated = null;

// ---------------------------------------------------------------- navigation
export async function go(name) {
  const f = live.fast;
  if (name === shown) return true;
  if (["platform", "versus"].includes(name) && f && f.state !== "IDLE") {
    if (PLAYING.includes(f.state) && !await ask({ title: "Stop the <em>game</em>?", text: "The machine and a person cannot move the platform at the same time. The platform goes flat first.", yes: "Stop the game" })) return false;
    if (!await send("leave_game")) return false;
  }
  return send("screen", { name });
}
function show(name) {
  shown = name; document.body.dataset.screen = name;
  $$("nav button").forEach((b) => b.dataset.go === name ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (name === "lab") labShown();
  if (name === "versus") versusShown();
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-go]"); if (b) go(b.dataset.go); });

$$("details[data-keep]").forEach((d) => {
  d.open = store.get("card." + d.dataset.keep, d.open);
  d.addEventListener("toggle", () => store.set("card." + d.dataset.keep, d.open));
});
$$("summary button").forEach((b) => b.addEventListener("click", (e) => e.preventDefault()));   // not the card

// ---------------------------------------------------------------- connections
$("#stop").onclick = () => send("stop");
$("#cam").onchange = async (e) => {
  const v = e.target.value; e.target.blur();
  await send("camera", { id: v === "" ? null : v === "demo" ? "demo" : +v });
};
$("#port").onchange = async (e) => { const v = e.target.value; e.target.blur(); await send("port", { port: v || null }); };

function options(select, list, value) {
  if (document.activeElement === select) return;        // open list: do not touch it
  html(select, list.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join(""));
  if (select.value !== value) select.value = value;
}
function topBar(f, s) {
  const c = s.camera, l = s.link, ids = [...new Set([c.default, 0, 1, 2, 3])].sort();
  options($("#cam"), [["", c.status === "opening" ? "Opening…" : "Off"], ...ids.map((i) => [String(i), `Camera ${i}`]), ["demo", "Demo"]], c.status === "on" ? String(c.name) : "");
  $("#cam-dot").className = "dot " + (s.demo ? "warn" : c.status === "on" ? "ok" : c.status === "error" ? "bad" : "");
  const ports = s.ports.map((p) => [p.port, `${p.port}${p.arduino ? " · Arduino" : ""}`]);
  if (l.real && !s.ports.some((p) => p.port === l.name)) ports.unshift([l.name, l.name]);
  options($("#port"), [["", "Simulated"], ...ports], l.real ? l.name : "");
  $("#port-dot").className = "dot " + (!l.real ? "warn" : l.ready ? "ok" : "");
  html($("#rate-hz"), f.fps ? String(Math.round(f.fps)) : "–");
  html($("#rate-ms"), l.rtt != null ? l.rtt.toFixed(1) : "–");
}

// ---------------------------------------------------------------- play: board
const DOOR_TEXT = { a: [0, -24], b: [0, -24], c: [0, -24], d: [0, 42] };
const layer = (svg) => { svg.innerHTML = '<g class="routes"></g><g class="doors"></g><g class="dyn" pointer-events="none"></g>'; return { routes: $(".routes", svg), doors: $(".doors", svg), dyn: $(".dyn", svg) }; };
const board = layer($("#board-svg")), setupSvg = layer($("#setup-svg"));
const draw = (canvas, image) => { if (!image) return; if (canvas.width !== image.width) { canvas.width = image.width; canvas.height = image.height; } canvas.getContext("2d").drawImage(image, 0, 0); };
const line = (p) => p.map((q) => q.join()).join(" ");

function doorsSvg(s, f) {
  if (!s.doors) return "";
  const chosen = f.select?.chosen ?? [], legs = s.game?.legs ?? [], leg = legs[s.game?.leg ?? -1];
  return Object.entries(s.doors).map(([k, [x, y]]) => {
    const i = chosen.indexOf(k), end = legs.length && s.game.mode === "select" ? { [legs.at(-1).start]: "entrance", [legs.at(-1).goal]: "exit" }[k] : null;
    const tag = i === 0 ? "entrance" : i === 1 ? "exit" : end ?? "", cls = i >= 0 ? "on" : PLAYING.includes(f.state) && leg?.goal === k ? "goal" : "";
    return `<g class="door ${f.select ? "can" : ""} ${cls}" data-door="${k}"><circle class="d" cx="${x}" cy="${y}" r="17"/><text class="l" x="${x}" y="${y + 6}">${k}</text>${tag ? `<text class="tag" x="${x + DOOR_TEXT[k][0]}" y="${y + DOOR_TEXT[k][1]}">${tag}</text>` : ""}</g>`;
  }).join("");
}
function boardSvg(f, s) {
  const g = s.game;
  html(board.routes, g ? g.legs.map((l, i) => {
    const now = i === g.leg, colour = l.kind === "maze" ? "#D2301E" : "#2F6FA8";
    if (f.state !== "WAIT_START" && i < g.leg || l.path.length < 2) return "";
    return `${now ? `<polyline class="route" points="${line(l.path)}" stroke="#FFFBF6" stroke-width="8" opacity=".85"/>` : ""}<polyline class="route" points="${line(l.path)}" stroke="${colour}" stroke-width="${now ? 4 : 2}" opacity="${now ? 1 : .35}"/>`;
  }).join("") : "");
  html(board.doors, doorsSvg(s, f));
  let d = "";
  if (f.target) d += `<g transform="translate(${f.target})" stroke="#2B1B17" stroke-width="3"><path d="M-8 0H8M0-8V8"/></g>`;
  if (f.seen) d += `<circle cx="${f.seen[0]}" cy="${f.seen[1]}" r="24" fill="none" stroke="#FFFBF6" stroke-width="6"/><circle cx="${f.seen[0]}" cy="${f.seen[1]}" r="24" fill="none" stroke="#2B1B17" stroke-width="2.5"/>`;
  const q = f.select;
  if (q?.candidate && s.doors) {
    const [x, y] = s.doors[q.candidate], c = 2 * Math.PI * 30;
    d += `<circle cx="${x}" cy="${y}" r="30" fill="none" stroke="#D2301E" stroke-width="7" stroke-dasharray="${c * q.progress} ${c}" transform="rotate(-90 ${x} ${y})"/>`;
  }
  if (q?.tip) d += `<circle cx="${q.tip[0]}" cy="${q.tip[1]}" r="9" fill="#D2301E" stroke="#FFFBF6" stroke-width="3"/>`;
  html(board.dyn, d);
}
$("#board-svg").addEventListener("click", (e) => {
  const door = e.target.closest("[data-door]"), f = live.fast;
  if (f?.select) { if (door) send("pick", { door: door.dataset.door }); return; }
  if (live.slow?.demo && f?.state === "WAIT_START") {
    const r = $("#board-svg").getBoundingClientRect();
    send("demo_marble", { x: (e.clientX - r.left) / r.width * 640, y: (e.clientY - r.top) / r.height * 661 });
  }
});

// ---------------------------------------------------------------- play: controls
const fmt = (s) => s == null ? "0.0" : s >= 60 ? `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}` : s.toFixed(1);
const simulated = (s) => !s.demo && !s.link.real ? '<p class="hint">No Arduino connected: the platform will not move.</p>' : "";

function playCard(f, s) {
  const g = s.game, st = f.state;
  if (!s.map.version) return `<span class="kicker">Not ready</span><h1>Set up the board <em>first</em></h1><p class="gap">Connect the camera, place the board and build the map.</p><div class="row gap"><button class="btn" data-go="setup">Open Setup</button>${s.demo ? "" : '<button class="btn ghost" data-do="demo">Try the demo</button>'}</div>`;
  if (st === "IDLE" || !g) return `<span class="kicker">New game</span><h1>Choose <em>a mode</em></h1><div class="modes">
    <button class="mode" data-do="select"><b>Select</b><span>Point at the entrance and the exit with your finger, or click them.</span></button>
    <button class="mode" data-do="tour"><b>Tour</b><span>Fixed route ${s.tour.join(" → ")}.</span></button></div>${simulated(s)}`;
  const mode = `<span class="kicker">${g.mode === "tour" ? "Tour" : "Select"}${s.demo ? " · demo" : ""}</span>`;
  if (st === "SELECT") {
    const n = f.select?.chosen.length ?? 0;
    const text = !f.select?.ready ? "Keep your hands away for a moment." : s.demo ? "Click the door on the board." : "Hold your finger on the door for one second, or click it.";
    return `${mode}<h1>${n ? "Now the <em>exit</em>" : "Choose the <em>entrance</em>"}</h1><p class="gap">${text}</p>${g.events.at(-1)?.text.startsWith("route rejected") ? `<p class="hint">${esc(g.events.at(-1).text)}</p>` : ""}<div class="row gap"><button class="btn ghost" data-do="leave">Cancel</button></div>`;
  }
  if (st === "WAIT_START") {
    const l = g.legs.at(-1), first = g.legs[0].start;
    return `${mode}<h1>${f.ball ? "Ready to <em>start</em>" : "Place the <em>marble</em>"}</h1><p class="gap">${g.mode === "tour" ? f.message.includes("SPACE") ? `The marble is at door ${first}.` : esc(f.message[0].toUpperCase() + f.message.slice(1)) + "." : `From door ${l.start} to door ${l.goal}. The marble can be anywhere on the board.`}</p><div class="row gap"><button class="btn" data-do="start">Start</button><button class="btn ghost" data-do="leave">Cancel</button></div>${simulated(s)}`;
  }
  if (PLAYING.includes(st)) {
    const l = g.legs[g.leg];
    return `${mode}<div class="big"><span id="clock"></span><small> s</small></div><p>${l ? `Leg ${g.leg + 1} of ${g.legs.length}: ${esc(l.start)} → ${l.goal}, ${l.kind === "maze" ? "through the maze" : "along the return lane"}` : ""}</p><div class="row gap"><button class="btn" data-do="abort">Abort</button><button class="btn ghost" data-do="next">Next leg</button></div>`;
  }
  return `${mode}${g.complete ? `<h1>Goal <em>reached</em></h1>` : `<h1>Game <em>stopped</em></h1>`}<div class="big"><span id="clock"></span><small> s</small></div><div class="row gap"><button class="btn" data-do="again">Play again</button><button class="btn ghost" data-do="leave">Change mode</button></div>`;
}
const actions = {
  demo: async () => { await send("camera", { id: "demo" }); go("setup"); },
  select: () => send("new_game", { mode: "select" }), tour: () => send("new_game", { mode: "tour" }),
  start: () => send("key", { key: "start" }), abort: () => send("key", { key: "abort" }),
  next: () => send("key", { key: "next" }), again: () => send("key", { key: "again" }), leave: () => send("leave_game"),
  guide: () => send("guide"), guide_off: () => send("guide", { on: false }), accept: () => send("accept_board"),
  force: () => send("accept_board", { force: true }), skip: () => send("accept_board", { skip: true }),
  recheck: () => send("recheck"), map: () => send("map"),
};
document.addEventListener("click", (e) => { const b = e.target.closest("[data-do]"); if (b) actions[b.dataset.do]?.(); });

function legs(f, s) {
  const g = s.game;
  if (!g?.legs.length) { html($("#legs"), '<p class="hint" style="margin:0">The route appears here.</p>'); html($("#legs-sum"), ""); return; }
  html($("#legs-sum"), `${g.legs.filter((l) => l.s != null).length} of ${g.legs.length}`);
  html($("#legs"), g.legs.map((l, i) => `<div class="leg ${l.s != null ? "done" : PLAYING.includes(f.state) && i === g.leg ? "now" : ""}"><i></i><span>${esc(l.start)} → ${l.goal} <small>${l.kind}</small></span><span class="num">${l.s != null ? l.s.toFixed(1) + " s" : ""}</span></div>`).join(""));
}

const charts = [
  new Chart($("#charts"), { title: "Position", unit: "px", names: ["x", "y"], min: 0, max: 660, digits: 0 }),
  new Chart($("#charts"), { title: "Speed", unit: "px/s", names: [""], min: 0, max: 150, digits: 0 }),
  new Chart($("#charts"), { title: "Tilt", unit: "°", names: ["roll", "pitch"], min: -3, max: 3 }),
  new Chart($("#charts"), { title: "Arduino reply", unit: "ms", names: [""], min: 0, max: 20 }),
];
$("#charts").insertAdjacentHTML("beforeend", '<label class="row hint"><input type="checkbox" id="sound"> Sounds</label>');
$("#sound").checked = store.get("sound", false);
$("#sound").onchange = (e) => { store.set("sound", e.target.checked); beep([660]); };
let chartT = 0;
function liveCharts(f) {
  const rows = [[f.ball?.[0] ?? null, f.ball?.[1] ?? null], [f.speed], f.tilt, [f.rtt]];
  charts.forEach((c, i) => { c.points.push([f.t, ...rows[i]]); while (c.points.length && c.points[0][0] < f.t - 15) c.points.shift(); });
  if (f.t - chartT > 0.1 || f.t < chartT) { chartT = f.t; charts.forEach((c) => c.draw(15)); }
}

function play(f, s, slow) {
  const onBoard = f.view === "board" && live.image;
  $("#board").hidden = !onBoard;
  if (onBoard) { draw($("#board-img"), live.image); boardSvg(f, s); }
  if (slow || f.state !== lastState || f.select) html($("#play-body"), playCard(f, s));
  const clock = $("#clock"); if (clock) clock.textContent = fmt(f.elapsed);
  html($("#board-empty"), onBoard ? "" : s.camera.status === "off" ? '<h2>No camera <em>yet</em></h2><p>Choose it in the top bar, or try everything without hardware.</p><div class="row"><button class="btn" data-do="demo">Try the demo</button></div>' : s.camera.status === "opening" ? "<h2>Opening the <em>camera</em></h2><p>It can take a few seconds.</p>" : s.camera.status === "error" ? `<h2>The camera <em>failed</em></h2><p>${esc(s.camera.error)}</p>` : "<h2>Board <em>not seen</em></h2><p>The whole board must be in view. Check it in Setup.</p>");
  $("#board-empty").hidden = !!onBoard;
  const lost = PLAYING.includes(f.state) && !f.ball;
  html($("#board-note"), lost ? "Marble not seen: the platform goes flat until it appears" : f.select?.message ? esc(f.select.message) : f.state === "WAIT_START" && s.demo ? "Demo: click the board to place the marble somewhere else" : "");
  twin.set(f.servos ?? [90, 90, 90, 90, 90, 90], f.ball);
  liveCharts(f);
  if (slow) { legs(f, s); html($("#events"), (s.game?.events ?? []).slice().reverse().map((e) => `<div>${e.t != null && e.t >= 0 ? `<span class="num">${e.t.toFixed(1)}</span> ` : ""}${esc(e.text)}</div>`).join("") || "<div>Nothing yet</div>"); }
}

// ---------------------------------------------------------------- setup
export const checkList = (checks) => checks.map((c) => `<div class="check ${c.ok ? "ok" : ""}"><span class="mark">${c.ok ? "✓" : "!"}</span><span>${esc(c.name)}</span><span>${esc(c.info)}</span></div>`).join("");

function setup(f, s, slow) {
  const now = s.camera.status !== "on" ? 1 : f.guide || f.view === "camera" && !s.placed || !s.placed ? 2 : !s.oriented && !s.map.version ? 3 : !s.map.version ? 4 : 5;
  const guide = f.guide, cam = f.view === "camera" && live.image, map = now === 5 && s.map.version;
  $("#cam-view").hidden = !cam; $("#setup-board").hidden = !!cam || !live.image;
  if (cam) {
    draw($("#cam-img"), live.image);
    let o = "";
    if (guide) {
      const c = guide.ready ? "#2E7D4F" : "#D2301E";
      o = `<polygon points="${line(guide.board)}" fill="none" stroke="#FFFBF6" stroke-width="2" stroke-dasharray="8 6"/><polygon points="${line(guide.red)}" fill="${c}" fill-opacity=".12" stroke="${c}" stroke-width="4" stroke-linejoin="round"/>`;
      for (const [name, p] of [["Doors a, b, c", guide.entrances], ["Door d", guide.exit]]) o += `<g transform="translate(${p})"><rect x="-58" y="-14" width="116" height="28" rx="14" fill="#FFFBF6"/><text y="5" text-anchor="middle" font-size="14" fill="#2B1B17">${name}</text></g>`;
      guide.corners?.forEach((p, i) => { const t = guide.red[i]; if (Math.hypot(p[0] - t[0], p[1] - t[1]) > 4) o += `<line x1="${p[0]}" y1="${p[1]}" x2="${t[0]}" y2="${t[1]}" stroke="#2B1B17" stroke-width="2.5"/>`; o += `<circle cx="${p[0]}" cy="${p[1]}" r="7" fill="#FFFBF6" stroke="#2B1B17" stroke-width="2.5"/>`; });
    }
    html($("#cam-svg"), o);
  } else if (live.image) {
    draw($("#setup-img"), live.image);
    html(setupSvg.doors, doorsSvg({ doors: s.doors, game: null }, { state: "" }));
    const img = $("#map-img"), src = map ? `api/map.jpg?v=${s.map.version}` : "";
    if (src && img.getAttribute("src") !== src) img.src = src;
    img.hidden = !src;
  }
  const tool = s.job?.running && s.job.name === "colors", colors = $("#setup-colors");
  html(colors, tool ? "Close colours" : "Calibrate colours"); colors.disabled = !s.windows;
  colors.title = s.windows ? "Optional: only if the board or the marble are not seen well" : "Not available: the computer that runs the program has no screen";
  html($("#setup-empty"), live.image ? "" : tool ? '<h2>Calibrating <em>colours</em></h2><p>The tool is open in its own window. The camera comes back here when you close it.</p>' : '<h2>Connect the <em>camera</em></h2><p>The board appears here.</p>');
  $("#setup-empty").hidden = !!live.image;
  html($("#setup-note"), guide ? guide.ready ? "The board is in place" : guide.found ? `Corner error ${guide.error} px · size ${guide.scale} %` : "" : map ? "Red: where the centre of the marble cannot be" : now === 3 ? "Looking for the 3 doors…" : "");
  if (!slow && !guide) return;
  const hints = guide && !guide.ready ? `<ul class="hints">${guide.hints.map((h) => `<li>${esc(h)}</li>`).join("")}</ul>` : "";
  const other = s.camera.status === "off" || s.camera.status === "error";
  const step = (n, title, body, always = "") => `<li class="step ${n < now ? "done" : n === now ? n === 5 ? "done now" : "now" : ""}"><span class="n">${n < now || n === 5 && now === 5 ? "✓" : n}</span><b>${title}</b>${always ? `<div class="body">${always}</div>` : ""}<div class="body only-now">${body}</div></li>`;
  html($("#steps"), [
    step(1, "Connect", `Choose the camera and the Arduino in the top bar.<div class="row">${other ? `<button class="btn" data-cam="${s.camera.default}">Connect camera ${s.camera.default}</button><button class="btn ghost" data-do="demo">Demo</button>` : "Opening the camera…"}</div>`,
      now > 1 ? `${s.demo ? "Demo: everything is simulated." : s.link.real ? `Camera ${s.camera.name} and Arduino on ${s.link.name}.` : `Camera ${s.camera.name}. The Arduino is simulated${s.ports.some((p) => p.arduino) ? "" : " (none found)"}.`}${!s.demo && !s.link.real ? s.ports.filter((p) => p.arduino).map((p) => `<div class="row"><button class="btn" data-port="${esc(p.port)}">Connect ${esc(p.port)}</button></div>`).join("") : ""}` : ""),
    step(2, "Place the board", guide ? `${guide.ready ? "In place: do not move it any more." : "Move it until the corners match the red outline."}${hints}<div class="row">${guide.ready ? '<button class="btn" data-do="accept">Continue</button>' : '<button class="btn ghost" data-do="force">Continue anyway</button>'}<button class="btn ghost" data-do="recheck">Detect again</button></div>`
      : 'The guide shows where the board goes. The platform goes flat first.<div class="row"><button class="btn" data-do="guide">Start the guide</button><button class="btn ghost" data-do="skip">It is already in place</button></div>'),
    step(3, "Check the orientation", 'The 3 doors a, b, c must be at the top of the image. Nothing to do if they are visible.<div class="row"><button class="btn ghost" data-do="recheck">Check again</button><button class="btn ghost" data-do="guide">Back to the guide</button></div>'),
    step(4, "Build the map", `Take the marble and your hands out of the board.${s.map.error ? `<ul class="hints"><li>${esc(s.map.error)}</li></ul>` : ""}<div class="row"><button class="btn" data-do="map" ${s.map.busy ? "disabled" : ""}>${s.map.busy ? "Building…" : "Build the map"}</button></div>`),
    step(5, "Ready", `<div class="checks">${checkList(s.checks)}</div><div class="row"><button class="btn" data-go="play">Play</button><button class="btn ghost" data-do="map">Build again</button><button class="btn ghost" data-do="guide">Place again</button></div>`),
  ].join(""));
}
$("#setup-colors").onclick = (e) => { e.target.blur(); launch("colors"); };
$("#steps").addEventListener("click", (e) => {
  const c = e.target.closest("[data-cam]"), p = e.target.closest("[data-port]");
  if (c) send("camera", { id: +c.dataset.cam });
  if (p) send("port", { port: p.dataset.port });
});

// ---------------------------------------------------------------- every message
onLive((f, s, slow) => {
  if (slow) {
    topBar(f, s);
    if (s.screen !== shown) show(s.screen);
    const last = s.notes.at(-1)?.id ?? 0;
    if (notesSeen !== null) s.notes.filter((n) => n.id > notesSeen).forEach((n) => toast(n.text, n.kind));
    notesSeen = last;
    const g = s.game;
    if (g?.complete && f.state === "END_GAME" && celebrated !== g.log) { if (celebrated !== null) { confetti(); beep([523, 659, 784, 1047]); } celebrated = g.log; }
    else celebrated ??= "";
  }
  versusTwin.active = shown === "versus" && !$("#vs-scene").hidden;
  twin.active = shown === "play" && $("#twin").closest("details").open;
  if (shown === "play") play(f, s, slow);
  if (shown === "setup") setup(f, s, slow);
  if (f.state !== lastState && PLAYING.includes(f.state)) beep([440]);
  lastState = f.state;
});

document.addEventListener("keydown", (e) => {
  if ($("#dialog").open || e.repeat || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.key === "Escape") { send("stop"); return; }
  if (e.target.closest("input:not([type=range]), select")) return;
  if (shown !== "play") return;
  if (e.key === " " && live.fast?.state === "WAIT_START") { e.preventDefault(); actions.start(); }
  if (e.key.toLowerCase() === "n" && PLAYING.includes(live.fast?.state)) actions.next();
});
show("play");
connect();
