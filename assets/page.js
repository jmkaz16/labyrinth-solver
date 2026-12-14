{
  const $ = (q) => document.querySelector(q), still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------------------------------------------------------------- how it works
  // The camera photo is really straightened here, with the homography of its four corners.
  const view = $("#view"), plane = $(".plane"), photo = $("#photo"), quad = $("#quad"), dots = $("#dots");
  const FLAT = [[79.2, 78.5], [620, 78.5], [620, 581.8], [79.2, 581.8]];           // corners of the red maze on the plan
  const ZOOM = 661 / 512, SEEN = CORNERS.map(([x, y]) => [(x - 214) * ZOOM, (y - 14) * ZOOM]);
  const mean = (q) => [0, 1].map((i) => q.reduce((s, p) => s + p[i], 0) / 4);
  // the board is upside down for the camera: undo the turn, so that the corners rotate instead of crossing
  const c0 = mean(SEEN), c1 = mean(FLAT), turn = Math.atan2(SEEN[1][1] - SEEN[0][1], SEEN[1][0] - SEEN[0][0]);
  const rot = ([x, y], a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  const upright = SEEN.map((p) => rot([p[0] - c0[0], p[1] - c0[1]], -turn));
  const corners = (k) => FLAT.map((f, i) => {
    const p = [0, 1].map((j) => upright[i][j] * (1 - k) + (f[j] - c1[j]) * k), r = rot(p, turn * (1 - k));
    return [0, 1].map((j) => r[j] + c0[j] * (1 - k) + c1[j] * k);
  });
  function homography(src, dst) {
    const M = [];
    src.forEach(([x, y], i) => { const [u, v] = dst[i]; M.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]); });
    for (let c = 0; c < 8; c++) {
      let p = c;
      for (let r = c + 1; r < 8; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < 8; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k < 9; k++) M[r][k] -= f * M[c][k]; }
    }
    return M.map((r, i) => r[8] / r[i]);
  }
  let k = 0, raf = 0;
  function draw() {
    const q = corners(k), [a, b, c, d, e, f, g, h] = homography(CORNERS, q);
    photo.style.transform = `matrix3d(${[a, d, 0, g, b, e, 0, h, 0, 0, 1, 0, c, f, 0, 1].join()})`;
    quad.setAttribute("points", q.join(" "));
    dots.innerHTML = q.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="9"/>`).join("");
  }
  function to(goal) {
    cancelAnimationFrame(raf);
    const from = k, t0 = performance.now();
    if (still || from === goal) { k = goal; return draw(); }
    const tick = (t) => {
      const s = Math.min(1, Math.max(0, t - t0) / 1100), m = s < 0.5 ? 4 * s ** 3 : 1 - (2 - 2 * s) ** 3 / 2;
      k = from + (goal - from) * m; draw();
      if (s < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  const buttons = [...document.querySelectorAll("button[data-step]")];
  buttons.forEach((b) => {
    b.onclick = () => {
      buttons.forEach((x) => x.setAttribute("aria-pressed", x === b));
      view.dataset.step = b.dataset.step; to(b.dataset.step === "0" ? 0 : 1);
    };
  });
  const fit = new ResizeObserver(() => { plane.style.transform = `scale(${view.clientWidth / 640})`; });
  fit.observe(view); draw();

  // ---------------------------------------------------------------- results: one marble per crossing
  const chart = $("#chart"), MAX = 120;
  const median = (v) => { const s = [...v].sort((a, b) => a - b), n = s.length >> 1; return s.length % 2 ? s[n] : (s[n - 1] + s[n]) / 2; };
  function plot() {
    const small = matchMedia("(max-width: 860px)").matches, R = small ? 6 : 9, w = chart.clientWidth - (small ? 0 : 171);
    chart.innerHTML = Object.entries(LEGS).map(([door, list]) => {
      const put = [];
      for (const s of [...list].sort((a, b) => a - b)) {            // marbles that would overlap go on top
        const x = s / MAX * w; let y = R;
        while (put.some((p) => Math.hypot(p.x - x, p.y - y) < 2 * R + 1)) y += 1;
        put.push({ x, y, s });
      }
      const high = Math.max(...put.map((p) => p.y)) + R + 30;
      return `<div class="lane"><span><b>Door ${door}</b>median ${median(list).toFixed(1)} s</span><div class="track" style="height:${high}px">${put.map((p) => `<i title="${p.s} s" style="left:${p.x - R}px;bottom:${p.y - R}px;width:${2 * R}px;height:${2 * R}px"></i>${p.s > 60 ? `<em style="left:${p.x}px;bottom:${2 * R + 8}px">${Math.round(p.s)} s</em>` : ""}`).join("")}</div></div>`;
    }).join("") + `<div class="axis"><div>${(small ? [0, 30, 60, 120] : [0, 30, 60, 90, 120]).map((s) => `<span style="left:${s / MAX * 100}%">${s}${s === 120 ? " seconds" : ""}</span>`).join("")}</div></div>`;
  }
  let width = 0;
  const wide = new ResizeObserver(() => { if (chart.clientWidth !== width) { width = chart.clientWidth; plot(); } });
  wide.observe(chart);

  // ---------------------------------------------------------------- the video of the real platform plays while it is on screen
  const video = $("[data-auto]");
  if (!still) new IntersectionObserver(([e]) => { if (e.isIntersecting) video.play().catch(() => {}); else video.pause(); }, { threshold: 0.5 }).observe(video);
}
