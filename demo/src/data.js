// Seeded synthetic dots. Nothing here comes from the real dataset.

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand) {
  // Box-Muller
  const u = 1 - rand();
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const mean = (pts) => {
  const s = pts.reduce((acc, p) => [acc[0] + p[0], acc[1] + p[1]], [0, 0]);
  return [s[0] / pts.length, s[1] / pts.length];
};

/**
 * Three states of the same cells, in abstract units:
 *   control: the starting cloud
 *   ridge:   every cell moved by one shared shift
 *   flow:    the ridge cloud plus a different adjustment for each cell, with the adjustments'
 *            average removed, so its center is exactly the ridge center
 */
export function makeClouds({ n = 240, seed = 20261212 } = {}) {
  const rand = mulberry32(seed);
  const control = [];
  for (let i = 0; i < n; i++) {
    const a = gaussian(rand);
    const b = gaussian(rand);
    // A slightly tilted, slightly elongated cloud
    control.push([-1.7 + 0.55 * a, 0.15 + 0.42 * b + 0.12 * a]);
  }
  const c0 = mean(control);

  const shift = [2.6, -0.35];
  const ridge = control.map(([x, y]) => [x + shift[0], y + shift[1]]);

  // Cell-by-cell adjustment, along the shift direction (u) and across it (v)
  const len = Math.hypot(shift[0], shift[1]);
  const u = [shift[0] / len, shift[1] / len];
  const v = [-u[1], u[0]];
  const along = control.map(([x, y]) => (x - c0[0]) * u[0] + (y - c0[1]) * u[1]);
  const across = control.map(([x, y]) => (x - c0[0]) * v[0] + (y - c0[1]) * v[1]);
  const cutoff = [...along].sort((p, q) => p - q)[Math.floor(0.22 * n)];
  const raw = control.map((_, i) => {
    const lag = along[i] < cutoff; // trailing cells stay behind
    const a = lag ? -0.85 + 0.3 * along[i] : 0.35 + 0.55 * along[i];
    const b = 0.55 * across[i] * (lag ? 0.4 : 1.0);
    return [a * u[0] + b * v[0], a * u[1] + b * v[1]];
  });
  const m = mean(raw);
  const adjust = raw.map(([x, y]) => [x - m[0], y - m[1]]);
  const flow = ridge.map(([x, y], i) => [x + adjust[i][0], y + adjust[i][1]]);

  return { control, ridge, flow, shift };
}

/** Map abstract units into an SVG viewBox with one uniform scale, keeping every point in view. */
export function fitMapping(pointSets, width, height, pad = 40) {
  const all = pointSets.flat();
  const xs = all.map((p) => p[0]);
  const ys = all.map((p) => p[1]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const k = Math.min((width - 2 * pad) / (x1 - x0), (height - 2 * pad) / (y1 - y0));
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  // Screen y grows downward; flip so "up" in the data is up on screen
  return ([x, y]) => [width / 2 + k * (x - cx), height / 2 - k * (y - cy)];
}

/** Convex hull (monotone chain) of screen points, as an SVG path. */
export function hullPath(points, keep = 0.92) {
  // Outline the core of the cloud: drop the few points farthest from its center
  const c = mean(points);
  const d = points.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1]));
  const cut = [...d].sort((x, y) => x - y)[Math.floor(keep * (points.length - 1))];
  const pts = points.filter((_, i) => d[i] <= cut).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (const p of pts.reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
  return "M" + hull.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("L") + "Z";
}
