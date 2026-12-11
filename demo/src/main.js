import { fitMapping, hullPath, makeClouds, mean } from "./data.js";

// Every section shows its final state on load. The only motion is a click-to-play animation on
// section 1 and an optional Replay on section 3. Six sections follow the talk's script. Under reduced motion both just show the end.

const NS = "http://www.w3.org/2000/svg";
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const INK = "#141413";
const RIDGE = "#2457b0";
const FLOW = "#c4501f";

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
const text = (parent, x, y, str, cls = "svg-label", anchor = "middle") => {
  const t = el("text", { x, y, class: cls, "text-anchor": anchor }, parent);
  t.textContent = str;
  return t;
};
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const seg = (t, a, b) => clamp01((t - a) / (b - a)); // progress of t through [a, b]

function arrowHead(svg, id, color) {
  const defs = el("defs", {}, svg);
  const m = el("marker", { id, viewBox: "0 0 10 10", refX: 7, refY: 5, markerWidth: 4, markerHeight: 4, orient: "auto" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 z", fill: color }, m);
}
/** Center marker: filled for a prediction, hollow for the starting cells. Same size everywhere. */
function center(svg, [x, y], hollow = false) {
  const g = el("g", { transform: `translate(${x.toFixed(1)},${y.toFixed(1)})` }, svg);
  el("circle", { r: 15, class: hollow ? "center-old" : "center" }, g);
  if (!hollow) {
    el("line", { x1: -7, y1: 0, x2: 7, y2: 0, class: "center-cross" }, g);
    el("line", { x1: 0, y1: -7, x2: 0, y2: 7, class: "center-cross" }, g);
  }
  return g;
}

/** Run draw(t) for t from 0 to 1. Under reduced motion, draw only the end. */
function animator(draw, duration) {
  let raf = 0;
  return () => {
    cancelAnimationFrame(raf);
    if (reducedMotion.matches) return draw(1);
    const start = performance.now();
    const frame = (now) => {
      const t = clamp01((now - start) / duration);
      draw(t);
      if (t < 1) raf = requestAnimationFrame(frame);
    };
    draw(0);
    raf = requestAnimationFrame(frame);
  };
}

// ============================================================ 0. Title: PertFlow inside a large cell
function buildTitle() {
  const svg = document.getElementById("v0");
  const cell = (x, y, r, color, opacity = 1) => {
    const g = el("g", { transform: `translate(${x},${y}) scale(${r / 24}) rotate(${(x * 7 + y * 3) % 360})`, opacity }, svg);
    el("circle", { r: 24, class: "cell-body", stroke: color }, g);
    el("circle", { cx: -3, cy: -2, r: 11, class: "cell-nucleus", fill: color }, g);
    el("circle", { cx: -5, cy: -4, r: 3.6, fill: color }, g);
    el("ellipse", { cx: 11, cy: 11, rx: 4.5, ry: 2.6, transform: "rotate(-30 11 11)", class: "cell-organelle", fill: color }, g);
    el("circle", { cx: 12, cy: -11, r: 2.2, class: "cell-organelle", fill: color }, g);
    el("circle", { cx: -14, cy: 13, r: 2, class: "cell-organelle", fill: color }, g);
  };
  const GREY = "#8a877e";
  // smaller cells around the big one: [x, y, radius, colour, opacity]
  const around = [
    [140, 120, 40, GREY, 0.9], [215, 380, 30, RIDGE, 0.9], [110, 470, 46, FLOW, 0.85], [300, 540, 22, GREY, 0.6],
    [60, 280, 20, GREY, 0.5], [330, 90, 24, FLOW, 0.7],
    [1060, 110, 44, FLOW, 0.9], [990, 370, 30, GREY, 0.9], [1090, 470, 38, RIDGE, 0.85], [890, 545, 24, FLOW, 0.6],
    [1150, 290, 20, GREY, 0.5], [880, 80, 22, RIDGE, 0.7],
  ];
  for (const [x, y, r, c, o] of around) cell(x, y, r, c, o);

  // The word, with a cell for the "o": "PertFl" + cell + "w", centred as one piece
  const BASE = 340, XH = 70; // baseline and the font's approximate x-height at this size
  const left = el("text", { x: 0, y: BASE, class: "title-word" }, svg);
  const a = el("tspan", {}, left); a.textContent = "Pert";
  const b = el("tspan", { class: "flow-part" }, left); b.textContent = "Fl";
  const right = el("text", { x: 0, y: BASE, class: "title-word flow-part" }, svg);
  right.textContent = "w";
  const R = XH / 2 + 3, GAP = 4;
  const wL = left.getComputedTextLength(), wR = right.getComputedTextLength();
  const x0 = 600 - (wL + GAP + 2 * R + GAP + wR) / 2;
  left.setAttribute("x", x0.toFixed(1));
  const cx = x0 + wL + GAP + R;
  right.setAttribute("x", (cx + R + GAP).toFixed(1));
  cell(cx, BASE - XH / 2 + 1, R, FLOW);
}

// ============================================================ 1. Problem: the dimmer
function buildProblem() {
  const svg = document.getElementById("v1");
  arrowHead(svg, "h1-ink", INK);

  // --- the dimmer
  const TRACK = { x: 92, y: 92, w: 64, h: 330 };
  const LOW = 0.3; // turned down, not off
  text(svg, 124, 46, "Gene", "svg-label big");
  text(svg, 124, 78, "activity", "svg-label big");
  el("rect", { x: TRACK.x, y: TRACK.y, width: TRACK.w, height: TRACK.h, rx: 32, class: "dim-track" }, svg);
  const fill = el("rect", { x: TRACK.x + 6, width: TRACK.w - 12, rx: 26, class: "dim-fill" }, svg);
  const knob = el("rect", { x: TRACK.x - 14, width: TRACK.w + 28, height: 34, rx: 10, class: "dim-knob" }, svg);
  text(svg, TRACK.x + TRACK.w + 14, TRACK.y + 12, "on", "svg-note", "start");
  text(svg, TRACK.x + TRACK.w + 14, TRACK.y + TRACK.h, "off", "svg-note", "start");
  const callout = el("g", {}, svg);
  text(callout, 124, 462, "turned down,", "svg-label small");
  text(callout, 124, 492, "not off", "svg-label small");
  const setLevel = (lv) => {
    const top = TRACK.y + 6 + (1 - lv) * (TRACK.h - 12);
    fill.setAttribute("y", top.toFixed(1));
    fill.setAttribute("height", (TRACK.y + TRACK.h - 6 - top).toFixed(1));
    knob.setAttribute("y", (top - 17).toFixed(1));
  };

  // --- two copies of the same nine fictional cells
  const starts = [[70, 92], [138, 80], [100, 150], [160, 166], [64, 220], [128, 236], [92, 296], [156, 310], [68, 366]];
  const far = [380, 20, 300, 90, 340, 160, 40, 250, 220]; // varied moves ...
  const avg = far.reduce((a, b) => a + b, 0) / far.length; // ... with the same average as the band: 200
  const panels = [
    { x: 236, title: "Predict the average shift", moves: starts.map(() => avg), color: RIDGE, march: true },
    { x: 722, title: "What we might miss", moves: far, color: FLOW, march: false },
  ];
  const PW = 462, PY = 22, PH = 486;
  for (const p of panels) {
    el("rect", { x: p.x, y: PY, width: PW, height: PH, rx: 14, class: "panel" }, svg);
    text(svg, p.x + PW / 2, PY + 40, p.title, `svg-label ${p.march ? "ridge" : "flow"}`);
    const layer = el("g", { transform: `translate(${p.x},${PY + 30})` }, svg);
    p.ghosts = starts.map(([x, y]) => el("circle", { cx: x, cy: y, r: 22, class: "ghost" }, layer));
    // The group's average position, drawn on its own line under the cells so labels stay clear
    const AY = 446;
    const c0 = [mean(starts)[0], AY];
    const c1 = [c0[0] + avg, AY];
    el("line", { x1: 24, y1: AY, x2: PW - 24, y2: AY, class: "avg-track" }, layer);
    p.startCenter = center(layer, c0, true);
    p.arrow = el("line", { x1: c0[0] + 18, y1: c0[1], x2: c1[0] - 22, y2: c1[1], class: "arrow thin", "marker-end": "url(#h1-ink)" }, layer);
    p.cells = starts.map(() => {
      const g = el("g", {}, layer);
      // A cell: membrane, nucleus with a nucleolus, and a few small organelles
      el("circle", { r: 24, class: "cell-body", stroke: p.color }, g);
      el("circle", { cx: -3, cy: -2, r: 11, class: "cell-nucleus", fill: p.color }, g);
      el("circle", { cx: -5, cy: -4, r: 3.6, fill: p.color }, g);
      el("ellipse", { cx: 11, cy: 11, rx: 4.5, ry: 2.6, transform: "rotate(-30 11 11)", class: "cell-organelle", fill: p.color }, g);
      el("circle", { cx: 12, cy: -11, r: 2.2, class: "cell-organelle", fill: p.color }, g);
      el("circle", { cx: -14, cy: 13, r: 2, class: "cell-organelle", fill: p.color }, g);
      return g;
    });
    p.endCenter = center(layer, c1);
    p.centerLabel = text(layer, c1[0] + 26, c1[1] + 9, "average", "svg-label small", "start");
    p.layer = layer;
  }
  // direct labels on the right panel
  const right = panels[1];
  const note = (i, str) => {
    const [x, y] = starts[i];
    return text(right.layer, x + far[i] + 32, y + 8, str, "svg-label small flow", "start");
  };
  const notes = [note(0, "far"), note(3, "a little"), note(1, "barely")];
  const bandNote = text(svg, panels[0].x + PW / 2, PY + 74, "all move together", "svg-label small ridge");
  notes.push(bandNote);

  const draw = (t) => {
    const lv = 1 - (1 - LOW) * ease(seg(t, 0.04, 0.3));
    setLevel(lv);
    callout.setAttribute("opacity", seg(t, 0.28, 0.36));
    const mv = seg(t, 0.4, 0.94);
    for (const p of panels) {
      p.cells.forEach((g, i) => {
        const [x, y] = starts[i];
        // the marching band takes the same small hop in step; the others just slide
        const hop = p.march && mv > 0 && mv < 1 ? -9 * Math.abs(Math.sin(mv * Math.PI * 7)) : 0;
        g.setAttribute("transform", `translate(${(x + p.moves[i] * ease(mv)).toFixed(1)},${(y + hop).toFixed(1)})`);
      });
      const done = t >= 0.97 ? 1 : 0;
      p.ghosts.forEach((c) => c.setAttribute("opacity", mv > 0 ? 1 : 0));
      p.startCenter.setAttribute("opacity", mv > 0 ? 1 : 0);
      for (const n of [p.arrow, p.endCenter, p.centerLabel]) n.setAttribute("opacity", done);
    }
    notes.forEach((n) => n.setAttribute("opacity", t >= 0.97 ? 1 : 0));
  };
  draw(1);
  return animator(draw, 5200);
}

// ============================================================ shared synthetic clouds
const clouds = makeClouds();

// ============================================================ shared helpers for arrows
/** A straight arrow from a to b, pulled back at both ends so it clears the dots. */
function arrowLine(svg, [x1, y1], [x2, y2], cls, marker, back = 11) {
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len;
  return el("line", {
    x1: (x1 + ux * back).toFixed(1), y1: (y1 + uy * back).toFixed(1),
    x2: (x2 - ux * back).toFixed(1), y2: (y2 - uy * back).toFixed(1),
    class: cls, "marker-end": `url(#${marker})`,
  }, svg);
}

// ============================================================ 2. Why flow matching: what each method starts from
function buildWhy() {
  const svg = document.getElementById("v2");
  arrowHead(svg, "h2-m", "#8a877e");
  arrowHead(svg, "h2-f", FLOW);
  const GREY = "#8a877e";
  const cell = (parent, x, y, color, r = 19) => {
    const g = el("g", { transform: `translate(${x},${y}) scale(${r / 24})` }, parent);
    el("circle", { r: 24, class: "cell-body", stroke: color }, g);
    el("circle", { cx: -3, cy: -2, r: 11, class: "cell-nucleus", fill: color }, g);
    el("circle", { cx: -5, cy: -4, r: 3.6, fill: color }, g);
    el("circle", { cx: 12, cy: -11, r: 2.2, class: "cell-organelle", fill: color }, g);
    el("circle", { cx: -14, cy: 13, r: 2, class: "cell-organelle", fill: color }, g);
  };
  const BOX_W = 300, BOX_H = 150, XA = 250, XB = 790;
  const box = (x, y, cls) => el("rect", { x, y, width: BOX_W, height: BOX_H, rx: 16, class: cls }, svg);
  // the same seven cell spots, inside a box
  const spots = [[55, 45], [120, 38], [190, 50], [250, 42], [85, 105], [155, 110], [225, 102]];

  // --- Row 1: diffusion, muted
  const YA = 20;
  text(svg, 20, YA + 66, "Diffusion", "svg-label muted", "start");
  text(svg, 20, YA + 98, "not tested here", "svg-note", "start");
  box(XA, YA, "panel muted-box");
  const rnd = (() => { let s = 7; return () => ((s = (s * 16807) % 2147483647) / 2147483647); })();
  for (let k = 0; k < 90; k++) el("circle", { cx: (XA + 16 + rnd() * (BOX_W - 32)).toFixed(1), cy: (YA + 14 + rnd() * (BOX_H - 28)).toFixed(1), r: 3.2, class: "dot faint" }, svg);
  text(svg, XA + BOX_W / 2, YA + BOX_H + 30, "starts from random noise", "svg-note big");
  el("line", { x1: XA + BOX_W + 20, y1: YA + 75, x2: XB - 24, y2: YA + 75, class: "vec muted", "marker-end": "url(#h2-m)" }, svg);
  text(svg, (XA + BOX_W + XB) / 2, YA + 58, "remove noise", "svg-note");
  box(XB, YA, "panel muted-box");
  spots.forEach(([x, y]) => cell(svg, XB + x, YA + y, GREY, 17));
  text(svg, XB + BOX_W / 2, YA + BOX_H + 30, "a generated cloud of cells", "svg-note big");

  // --- Row 2: flow matching, the one we used
  const YB = 245;
  text(svg, 20, YB + 66, "Flow matching", "svg-label flow", "start");
  text(svg, 20, YB + 98, "what we used", "svg-note big", "start");
  box(XA, YB, "panel start-box");
  spots.forEach(([x, y]) => cell(svg, XA + x, YB + y, GREY));
  text(svg, XA + BOX_W / 2, YB + BOX_H + 32, "starts from the real cells", "svg-label small");
  el("line", { x1: XA + BOX_W + 20, y1: YB + 75, x2: XB - 26, y2: YB + 75, class: "vec flow bold", "marker-end": "url(#h2-f)" }, svg);
  text(svg, (XA + BOX_W + XB) / 2, YB + 56, "move them", "svg-label small flow");
  box(XB, YB, "panel");
  // after the knockdown: same cells, each moved by its own amount
  const moved = [[70, 40], [150, 60], [200, 38], [262, 55], [95, 112], [178, 115], [240, 108]];
  moved.forEach(([x, y]) => cell(svg, XB + x, YB + y, FLOW));
  text(svg, XB + BOX_W / 2, YB + BOX_H + 32, "predicted cells after the knockdown", "svg-label small flow");
}

// ============================================================ 3. What flow matching looks like
const W = 600, TOP = 30, PLOT_H = 400;
const fit = fitMapping([clouds.control, clouds.ridge, clouds.flow], W, PLOT_H, 34);
const map = (p) => { const [x, y] = fit(p); return [x, y + TOP]; };
const P = { control: clouds.control.map(map), ridge: clouds.ridge.map(map), flow: clouds.flow.map(map) };
const C = { control: mean(P.control), ridge: mean(P.ridge), flow: mean(P.flow) };

function buildLooks() {
  // A few cells whose flow arrows differ the most from ridge's, spread from short to long
  const extra = P.flow.map((p, i) => [p[0] - P.ridge[i][0], i]).sort((a, b) => a[0] - b[0]);
  const picks = [0.03, 0.2, 0.4, 0.6, 0.8, 0.97].map((q) => extra[Math.floor(q * (extra.length - 1))][1]);
  const panel = (id, key, cls, marker, color, note) => {
    const svg = document.getElementById(id);
    arrowHead(svg, marker, color);
    const start = el("g", {}, svg);
    P.control.forEach(([x, y]) => el("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 6, class: "dot faint" }, start));
    el("path", { d: hullPath(P.control), class: "outline thin" }, svg);
    const outline = el("path", { d: hullPath(P[key]), class: `outline ${cls}-shape` }, svg);
    const g = el("g", {}, svg);
    const dots = P.control.map(([x, y]) => el("circle", { cx: x, cy: y, r: 5.5, class: `dot ${cls} soft` }, g));
    const arrows = picks.map((i) => {
      const grp = el("g", {}, svg);
      arrowLine(grp, P.control[i], P[key][i], "halo", "none", 10);
      arrowLine(grp, P.control[i], P[key][i], `vec ${cls} bold`, marker, 10);
      el("circle", { cx: P.control[i][0].toFixed(1), cy: P.control[i][1].toFixed(1), r: 9, class: "dot picked" }, grp);
      el("circle", { cx: P[key][i][0].toFixed(1), cy: P[key][i][1].toFixed(1), r: 9, class: `dot ${cls} picked` }, grp);
      return grp;
    });
    center(svg, C[key]);
    text(svg, 22, 36, "start", "svg-note", "start");
    text(svg, W - 20, 488, note, `svg-label small ${cls}`, "end");
    return { dots, arrows, outline, key };
  };
  const ridge = panel("v3a", "ridge", "ridge", "h3-r", RIDGE, "same shape, moved");
  const flow = panel("v3b", "flow", "flow", "h3-f", FLOW, "shape changes");

  // Replay: arrows appear, then the dots move along them
  const draw = (t) => {
    const a = seg(t, 0.05, 0.3), m = ease(seg(t, 0.38, 0.95));
    for (const p of [ridge, flow]) {
      p.arrows.forEach((ar) => ar.setAttribute("opacity", a));
      p.outline.setAttribute("opacity", t >= 0.97 ? 1 : 0);
      p.dots.forEach((d, i) => {
        d.setAttribute("cx", (P.control[i][0] + (P[p.key][i][0] - P.control[i][0]) * m).toFixed(1));
        d.setAttribute("cy", (P.control[i][1] + (P[p.key][i][1] - P.control[i][1]) * m).toFixed(1));
      });
    }
  };
  draw(1);
  return animator(draw, 3600);
}

// ============================================================ 4. What we built: ridge + flow = PertFlow
function buildBuilt() {
  const svg = document.getElementById("v4");
  arrowHead(svg, "h4-r", RIDGE);
  arrowHead(svg, "h4-f", FLOW);
  arrowHead(svg, "h4-k", INK);
  const pts = [[60, 80], [110, 150], [50, 200], [120, 245], [80, 120], [140, 95]];
  const shift = 110;
  const adj = [[70, -10], [-55, 8], [40, 12], [-75, -6], [25, 10], [-5, -14]]; // sums to zero
  const panelsX = [20, 430, 840];
  const titles = [["Ridge", "shared shift", "ridge"], ["Flow", "cell-specific adjustment", "flow"], ["PertFlow", "each cell's own move", "ink"]];
  panelsX.forEach((x, k) => {
    el("rect", { x, y: 10, width: 340, height: 310, rx: 14, class: "panel" }, svg);
    text(svg, x + 170, 48, titles[k][0], `svg-label ${titles[k][2]}`);
    text(svg, x + 170, 80, titles[k][1], "svg-label small muted");
  });
  text(svg, 395, 190, "+", "svg-op");
  text(svg, 805, 190, "=", "svg-op");
  const g = (x) => el("g", { transform: `translate(${x + 30},20)` }, svg);
  const a = g(panelsX[0]);
  pts.forEach(([x, y]) => {
    el("circle", { cx: x, cy: y + 40, r: 10, class: "dot" }, a);
    el("line", { x1: x + 13, y1: y + 40, x2: x + shift, y2: y + 40, class: "vec ridge", "marker-end": "url(#h4-r)" }, a);
  });
  const b = g(panelsX[1]);
  pts.forEach(([x, y], i) => {
    const sx = x + shift * 0.55;
    el("circle", { cx: sx, cy: y + 40, r: 10, class: "dot ridge" }, b);
    el("line", { x1: sx, y1: y + 40, x2: sx + adj[i][0], y2: y + 40 + adj[i][1], class: "vec flow", "marker-end": "url(#h4-f)" }, b);
  });
  const c = g(panelsX[2]);
  pts.forEach(([x, y], i) => {
    const ex = x + shift + adj[i][0], ey = y + 40 + adj[i][1];
    el("circle", { cx: x, cy: y + 40, r: 10, class: "dot" }, c);
    el("line", { x1: x + 12, y1: y + 40, x2: ex - 10, y2: ey, class: "vec ink", "marker-end": "url(#h4-k)" }, c);
    el("circle", { cx: ex, cy: ey, r: 10, class: "dot flow" }, c);
  });
}

// ============================================================ 5. Results
function buildResults() {
  document.querySelectorAll(".bars").forEach((b) => b.style.setProperty("--max", b.dataset.max));
}

const plays = { 1: buildProblem(), 3: buildLooks() };
buildTitle();
buildWhy();
buildBuilt();
buildResults();

document.querySelectorAll("button.play").forEach((btn) => {
  btn.addEventListener("click", () => {
    plays[btn.dataset.for]();
    btn.textContent = "Replay";
  });
});

// ============================================================ navigation
const sections = [...document.querySelectorAll(".scene")];
const navDots = [...document.querySelectorAll(".dots a")];
let current = 0;
let keyScrollUntil = 0; // during a key-driven scroll, the key, not the scroll position, sets the section
const setCurrent = (i) => {
  current = i;
  navDots.forEach((d, k) => d.classList.toggle("active", k === current));
};
const observer = new IntersectionObserver((entries) => {
  if (performance.now() < keyScrollUntil) return;
  for (const entry of entries) if (entry.isIntersecting) setCurrent(Number(entry.target.dataset.scene));
}, { threshold: 0.6 });
sections.forEach((s) => observer.observe(s));
setCurrent(0);

const goTo = (i) => {
  const next = Math.max(0, Math.min(sections.length - 1, i));
  setCurrent(next);
  keyScrollUntil = performance.now() + 1200;
  sections[next].scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "start" });
};

window.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const key = event.key;
  const onButton = event.target.tagName === "BUTTON";
  if (["ArrowDown", "PageDown", "ArrowRight"].includes(key) || (key === " " && !onButton)) {
    event.preventDefault();
    goTo(current + 1);
  } else if (["ArrowUp", "PageUp", "ArrowLeft"].includes(key)) {
    event.preventDefault();
    goTo(current - 1);
  } else if (key === "Home") { event.preventDefault(); goTo(0); }
  else if (key === "End") { event.preventDefault(); goTo(sections.length - 1); }
  else if (key === "p" || key === "P" || key === "r" || key === "R") {
    const btn = sections[current].querySelector("button.play");
    if (btn) btn.click();
  } else if (key === "n" || key === "N") document.body.classList.toggle("hide-cues");
  else if (key === "f" || key === "F") {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.();
  }
});

if (import.meta.env.DEV) window.__demo = { P, C, plays, current: () => current };
