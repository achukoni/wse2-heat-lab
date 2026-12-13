// Small canvas plotting helpers and a perceptually ordered colormap (inferno-like).

const STOPS = [
  [0.0, [0, 0, 4]], [0.13, [31, 12, 72]], [0.25, [85, 15, 109]], [0.38, [136, 34, 106]],
  [0.5, [186, 54, 85]], [0.63, [227, 89, 51]], [0.75, [249, 140, 10]], [0.88, [249, 201, 50]], [1.0, [252, 255, 164]],
];
export function cmap(t) {
  t = Math.min(1, Math.max(0, t));
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t0, a] = STOPS[i - 1], [t1, b] = STOPS[i], s = (t - t0) / (t1 - t0);
      return [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])];
    }
  }
  return STOPS[STOPS.length - 1][1];
}

export function fitCanvas(cv) {
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) { cv.width = Math.round(w * r); cv.height = Math.round(h * r); }
  const g = cv.getContext('2d');
  g.setTransform(r, 0, 0, r, 0, 0);
  return { g, w, h };
}

// Resolve a CSS custom property (which may use light-dark()) to a colour the canvas understands.
let probe = null;
const css = v => {
  if (!probe) { probe = document.createElement('span'); probe.style.display = 'none'; document.body.appendChild(probe); }
  probe.style.color = `var(${v})`;
  return getComputedStyle(probe).color || '#888';
};

// 2D scalar grid (row-major a[i + nx*j]) as an image with colour bar and optional isotherms.
export function heatmap(cv, a, nx, ny, lo, hi, opt = {}) {
  const { g, w, h } = fitCanvas(cv);
  g.clearRect(0, 0, w, h);
  const pad = { l: 34, r: 46, t: 18, b: 22 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const side = Math.min(pw, ph * (opt.aspect || 1));
  const iw = side, ih = side / (opt.aspect || 1);
  const ox = pad.l + (pw - iw) / 2, oy = pad.t + (ph - ih) / 2;
  const img = g.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const val = a[i + nx * j];
    const c = isFinite(val) ? cmap((val - lo) / (hi - lo || 1)) : [38, 40, 44];
    const o = 4 * (i + nx * (ny - 1 - j));
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  const tmp = document.createElement('canvas'); tmp.width = nx; tmp.height = ny;
  tmp.getContext('2d').putImageData(img, 0, 0);
  g.imageSmoothingEnabled = !opt.pixelated;
  g.drawImage(tmp, ox, oy, iw, ih);
  g.strokeStyle = css('--line'); g.strokeRect(ox, oy, iw, ih);
  // isotherms by marching squares on cell centres
  if (opt.levels) {
    g.strokeStyle = 'rgba(255,255,255,.55)'; g.lineWidth = 1;
    const X = i => ox + (i + 0.5) * iw / nx, Y = j => oy + ih - (j + 0.5) * ih / ny;
    for (const L of opt.levels) {
      g.beginPath();
      for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
        const v = [a[i + nx * j], a[i + 1 + nx * j], a[i + 1 + nx * (j + 1)], a[i + nx * (j + 1)]];
        const P = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
        const pts = [];
        for (let e = 0; e < 4; e++) {
          const a0 = v[e], a1 = v[(e + 1) % 4];
          if ((a0 < L) !== (a1 < L)) {
            const t = (L - a0) / (a1 - a0), p0 = P[e], p1 = P[(e + 1) % 4];
            pts.push([X(p0[0] + t * (p1[0] - p0[0])), Y(p0[1] + t * (p1[1] - p0[1]))]);
          }
        }
        for (let q = 0; q + 1 < pts.length; q += 2) { g.moveTo(...pts[q]); g.lineTo(...pts[q + 1]); }
      }
      g.stroke();
    }
  }
  // colour bar
  const bx = ox + iw + 10, bw = 10;
  for (let y = 0; y < ih; y++) { const c = cmap(1 - y / ih); g.fillStyle = `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`; g.fillRect(bx, oy + y, bw, 1.5); }
  g.fillStyle = css('--muted'); g.font = '11px system-ui, sans-serif';
  g.textAlign = 'left';
  g.fillText(fmt(hi), bx + bw + 3, oy + 8); g.fillText(fmt(lo), bx + bw + 3, oy + ih);
  if (opt.xl) { g.textAlign = 'center'; g.fillText(opt.xl, ox + iw / 2, oy + ih + 15); }
  if (opt.yl) { g.save(); g.translate(ox - 8, oy + ih / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText(opt.yl, 0, 0); g.restore(); }
  if (opt.title) { g.textAlign = 'left'; g.fillStyle = css('--ink'); g.fillText(opt.title, pad.l, 12); }
}

export const fmt = v => {
  if (!isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) return v.toExponential(2);
  return a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : v.toFixed(3);
};

// Line chart. series: [{x:[], y:[], color, dash, dots, label}]
export function lineChart(cv, series, opt = {}) {
  const { g, w, h } = fitCanvas(cv);
  g.clearRect(0, 0, w, h);
  const pad = { l: 46, r: 12, t: 34, b: 28 };
  const all = series.flatMap(s => s.x.map((x, i) => [x, s.y[i]])).filter(p => isFinite(p[1]));
  let [x0, x1] = opt.xr || [Math.min(...all.map(p => p[0])), Math.max(...all.map(p => p[0]))];
  let [y0, y1] = opt.yr || [Math.min(...all.map(p => p[1])), Math.max(...all.map(p => p[1]))];
  if (!all.length) { x0 = 0; x1 = 1; y0 = 0; y1 = 1; }
  if (y1 - y0 < 1e-12) { y0 -= 1; y1 += 1; }
  if (x1 - x0 < 1e-12) { x1 = x0 + 1; }
  const X = x => pad.l + (x - x0) / (x1 - x0) * (w - pad.l - pad.r);
  const Y = y => opt.logy ? h - pad.b - (Math.log10(y) - Math.log10(y0)) / (Math.log10(y1) - Math.log10(y0)) * (h - pad.t - pad.b)
    : h - pad.b - (y - y0) / (y1 - y0) * (h - pad.t - pad.b);
  g.strokeStyle = css('--line'); g.lineWidth = 1;
  g.beginPath(); g.moveTo(pad.l, pad.t); g.lineTo(pad.l, h - pad.b); g.lineTo(w - pad.r, h - pad.b); g.stroke();
  g.fillStyle = css('--muted'); g.font = '11px system-ui, sans-serif';
  g.textAlign = 'right';
  const yt = opt.logy ? [y0, Math.sqrt(y0 * y1), y1] : [y0, (y0 + y1) / 2, y1];
  for (const v of yt) { g.fillText(fmt(v), pad.l - 4, Y(v) + 4); }
  g.textAlign = 'center';
  if (opt.logTicksX) {
    for (let e = Math.ceil(x0); e <= Math.floor(x1); e++) g.fillText(10 ** e >= 1 ? String(10 ** e) : (10 ** e).toPrecision(1), X(e), h - pad.b + 13);
  } else for (const v of [x0, (x0 + x1) / 2, x1]) g.fillText(fmt(v), X(v), h - pad.b + 13);
  if (opt.xl) g.fillText(opt.xl, (pad.l + w - pad.r) / 2, h - 3);
  if (opt.title) { g.textAlign = 'left'; g.fillStyle = css('--ink'); g.fillText(opt.title, pad.l, 12); }
  if (opt.bands) for (const b of opt.bands) {
    g.fillStyle = b.color; g.fillRect(pad.l, Y(b.y1), w - pad.l - pad.r, Y(b.y0) - Y(b.y1));
  }
  let lx = w - pad.r;
  g.save(); g.beginPath(); g.rect(pad.l, pad.t - 4, w - pad.l - pad.r, h - pad.t - pad.b + 8); g.clip();
  for (const s of series) {
    g.strokeStyle = s.color; g.fillStyle = s.color; g.lineWidth = s.width || 1.6;
    g.setLineDash(s.dash || []);
    if (!s.dots) {
      g.beginPath();
      let first = true;
      s.x.forEach((x, i) => { const y = s.y[i]; if (!isFinite(y) || (opt.logy && y <= 0)) return; first ? g.moveTo(X(x), Y(y)) : g.lineTo(X(x), Y(y)); first = false; });
      g.stroke();
    } else s.x.forEach((x, i) => { if (isFinite(s.y[i])) { g.beginPath(); g.arc(X(x), Y(s.y[i]), 2.6, 0, 7); g.fill(); } });
    g.setLineDash([]);
  }
  g.restore();
  for (const s of series) {
    if (!s.label) continue;
    g.fillStyle = s.color; g.textAlign = 'right'; g.fillText(s.label, lx, 26);
    lx -= g.measureText(s.label).width + 14;
  }
}
