// PS3 gamepad: the big button of the Platform screen and the drawing with its controls.
import { $, $$, send, toast } from "./core.js";

const card = $("#gamepad"), button = $("#gp-button"), panel = $("#gp-panel"), drawing = $("#gp-drawing");
const LEVELS = ["gentle", "normal", "full"];
let pad = null, parts = {}, caps = [];

// the same drawing as the README, inside the page so that its parts can light up
fetch("img/gamepad.svg").then((r) => r.text()).then((svg) => {
  drawing.innerHTML = svg;
  parts = Object.fromEntries($$("[data-k]", drawing).map((g) => [g.dataset.k, g]));
  caps = [$(".cap", parts.lstick), $(".cap", parts.rstick)];
});

button.onclick = () => send("gamepad", { on: !pad });
$("#gp-guide").onclick = () => { panel.open = !panel.open; };
panel.addEventListener("toggle", () => { $("#gp-guide").textContent = panel.open ? "Hide the controls" : "Show the controls"; });

const text = (el, t) => { if (el.textContent !== t) el.textContent = t; };

/** Once per frame: state of the gamepad, or null if the screen has the control. */
export function gamepad(now) {
  if (!pad && now) panel.open = true;
  if (now?.link && pad && !pad.link) toast("Gamepad connected", "ok");
  if (now && !now.link && pad?.link) toast("Gamepad lost: the platform goes flat", "error");
  if (!pad !== !now) $$("#platform .side details:not([data-keep=console]) > :not(summary)").forEach((el) => { el.inert = !!now; });
  pad = now;
  button.setAttribute("aria-pressed", !!pad);
  card.classList.toggle("searching", !!pad && !pad.link);
  text($("#gp-name"), !pad ? "Connect the gamepad" : pad.link ? "Gamepad connected" : "Press the PS button");
  text($("#gp-text"), !pad ? "Play with the PS3 controller" : !pad.link ? "Looking for it. Click to cancel" : pad.released ? "Servos released: press START" : "Click to disconnect");
  $("#gp-on").hidden = !pad?.link;
  if (pad) {
    $$("#gp-level i").forEach((i, n) => i.classList.toggle("on", n < pad.level));
    text($("#gp-level-name"), LEVELS[pad.level - 1] ?? "");
  }
  if (!panel.open || !caps.length) return;
  const down = new Set(pad?.link ? pad.buttons : []), moved = (s) => Math.hypot(...s) > 15;
  const on = (k) => down.has(k)
    || (k === "dpad" && ["up", "down", "left", "right"].some((d) => down.has(d)))
    || (!!pad?.link && ((k === "l2" && pad.l2 > 8) || (k === "r2" && pad.r2 > 8)
      || (k === "lstick" && (down.has("l3") || moved(pad.left))) || (k === "rstick" && (down.has("r3") || moved(pad.right)))));
  for (const [k, g] of Object.entries(parts)) g.classList.toggle("on", on(k));
  [pad?.left, pad?.right].forEach((s, i) => caps[i].setAttribute("transform", s ? `translate(${s[0] / 9} ${s[1] / 9})` : ""));
}
