/* app.js - live simulator of the history operator.
   Ports histop/operator.py to JavaScript (same 40-state bank, band weights,
   48-level a(eps) quantization; agreement with Python 1e-14 relative on the
   embedded recording). Runs on three idealized gestures or on the embedded glove
   recording; readouts and accuracy marker refer to the measured conditions. */

/* ------------------------------------------------------------------ data */
const D = JSON.parse(document.getElementById("payload").textContent);
const b64 = (s, T) => {
  const bin = atob(s), buf = new ArrayBuffer(bin.length), v = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) v[i] = bin.charCodeAt(i);
  return new T(buf);
};

/* ---------------------------------------------- operator (see histop/) */
const NS = 40, NA = 48, EPS_FLOOR = 0.02, MIN_BAND = 0.15, SOFT = 0.35;
const LOGTAU = new Float64Array(NS), TAUS = new Float64Array(NS);
for (let k = 0; k < NS; k++) { LOGTAU[k] = -3 + 8.5 * k / (NS - 1); TAUS[k] = 10 ** LOGTAU[k]; }
const P = D.params;

function boxWeights(lo, hi) {
  if (hi < lo + MIN_BAND) hi = lo + MIN_BAND;
  const w = new Float64Array(NS);
  let s = 0;
  for (let k = 0; k < NS; k++) {
    const a = Math.min(Math.max((LOGTAU[k] - (lo - SOFT)) / SOFT, 0), 1);
    const b = Math.min(Math.max(((hi + SOFT) - LOGTAU[k]) / SOFT, 0), 1);
    w[k] = a * b; s += w[k];
  }
  if (s <= 0) { w.fill(1 / NS); return w; }
  for (let k = 0; k < NS; k++) w[k] /= s;
  return w;
}

const R_REF = 50, ADC_FS = 1023, GF = 2.3;
const adcToR = (a) => R_REF * a / Math.max(ADC_FS - a, 1e-9);
const rToAdc = (R) => Math.min(Math.max(Math.round(ADC_FS * R / (R + R_REF)), 0), ADC_FS);
function pct(arr, q) {
  const s = Float64Array.from(arr).sort();
  const p = (s.length - 1) * q / 100, lo = Math.floor(p), hi = Math.ceil(p);
  return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (p - lo);
}

/* Build a source: strain, memoryless reading, decay table (independent of dose/mechanism/bands). */
function buildSource(eps, dt, spanFrom, exactAccel) {
  const n = eps.length;
  const yInst = new Float64Array(n);
  for (let i = 0; i < n; i++) yInst[i] = GF * eps[i];

  const a = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = Math.max(Math.abs(eps[i]), EPS_FLOOR) / EPS_FLOOR;
    a[i] = Math.min(Math.max(r ** -P.n, 1e-3), 1);
  }
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) { if (a[i] < lo) lo = a[i]; if (a[i] > hi) hi = a[i]; }
  const lLo = Math.log(lo), lHi = Math.log(hi) + 1e-12;
  const lev = new Float64Array(NA);
  for (let j = 0; j < NA; j++)
    lev[j] = NA > 1 ? Math.exp(lLo + (lHi - lLo) * j / (NA - 1)) : Math.exp(lLo);
  const aIdx = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let x = 0, y = NA;
    while (x < y) { const m = (x + y) >> 1; if (lev[m] < a[i]) x = m + 1; else y = m; }
    aIdx[i] = Math.min(x, NA - 1);
  }
  let dec, row;
  if (exactAccel) {
    /* Exact a(eps) per sample (used for the synthetic signal). */
    dec = new Float64Array(n * NS);
    row = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      row[i] = i;
      for (let k = 0; k < NS; k++)
        dec[i * NS + k] = 1 - Math.exp(-dt[i] / (a[i] * TAUS[k]));
    }
  } else {
    const uniq = [...new Set(Array.from(dt))].sort((p, q) => p - q);
    const rowOf = new Map(uniq.map((v, i) => [v, i]));
    dec = new Float64Array(uniq.length * NA * NS);
    for (let d = 0; d < uniq.length; d++)
      for (let j = 0; j < NA; j++)
        for (let k = 0; k < NS; k++)
          dec[(d * NA + j) * NS + k] = 1 - Math.exp(-uniq[d] / (lev[j] * TAUS[k]));
    row = new Int32Array(n);
    for (let i = 0; i < n; i++) row[i] = rowOf.get(dt[i]) * NA + aIdx[i];
  }

  const t = new Float64Array(n);
  for (let i = 1; i < n; i++) t[i] = t[i - 1] + dt[i];
  const seg = yInst.subarray(spanFrom || 0);
  return { eps, yInst, dec, row, t, n, span: pct(seg, 99) - pct(seg, 1) };
}

/* Rectified terms for a band position; amplitudes are applied later as scalars. */
function rectify(src, shift) {
  const w1 = boxWeights(P.band1_lo + shift, P.band1_hi + shift);
  const w2 = boxWeights(P.band1_hi + shift,
    Math.max(P.band2_hi + shift, P.band1_hi + shift + MIN_BAND));
  const wr = boxWeights(P.rec_lo + shift, P.rec_hi + shift);
  const { yInst, dec, row, n } = src;
  const o1 = new Float64Array(n), o2 = new Float64Array(n), rc = new Float64Array(n);
  const u = new Float64Array(NS);
  for (let i = 0; i < n; i++) {
    const yi = yInst[i], base = row[i] * NS;
    let m1 = 0, m2 = 0, mr = 0;
    for (let k = 0; k < NS; k++) {
      u[k] += (yi - u[k]) * dec[base + k];
      m1 += w1[k] * u[k]; m2 += w2[k] * u[k]; mr += wr[k] * u[k];
    }
    o1[i] = yi - m1 > 0 ? yi - m1 : 0;
    o2[i] = yi - m2 > 0 ? yi - m2 : 0;
    rc[i] = mr - yi > 0 ? mr - yi : 0;
  }
  return { o1, o2, rc };
}

/* --------------------------------------------------------- ideal cycles */
/* Idealized signal: three identical bend-hold-release gestures at 32 Hz, no noise. */
const IDEAL_FS = 32, IDEAL_PEAK = 0.10;
const IDEAL_PLAN = [
  { lead: 1.5 },
  { ramp: 0.30, hold: 0.40, rel: 0.30, rest: 1.20, name: "tap" },
  { ramp: 0.30, hold: 2.00, rel: 0.30, rest: 1.20, name: "hold" },
  { ramp: 0.30, hold: 0.40, rel: 0.30, rest: 2.00, name: "tap" },
];
function buildIdeal() {
  const dtv = 1 / IDEAL_FS, vals = [], cycles = [];
  const push = (secs, fn) => {
    const k = Math.round(secs * IDEAL_FS);
    for (let i = 0; i < k; i++) vals.push(fn(i / k));
  };
  const ease = (u) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(Math.max(u, 0), 1));
  push(IDEAL_PLAN[0].lead, () => 0);
  for (let c = 1; c < IDEAL_PLAN.length; c++) {
    const s = IDEAL_PLAN[c], onset = vals.length;
    push(s.ramp, (u) => IDEAL_PEAK * ease(u));
    const holdFrom = vals.length;
    push(s.hold, () => IDEAL_PEAK);
    const releaseAt = vals.length;
    push(s.rel, (u) => IDEAL_PEAK * (1 - ease(u)));
    const restFrom = vals.length;
    push(s.rest, () => 0);
    cycles.push({ onset, holdFrom, holdTo: releaseAt, releaseAt, restFrom,
                  end: vals.length, name: s.name });
  }
  const eps = Float64Array.from(vals);
  const dt = new Float64Array(eps.length).fill(dtv);
  const src = buildSource(eps, dt, 0, true);
  src.cycles = cycles;
  return src;
}
const IDEAL = buildIdeal();

/* ----------------------------------------------------- real recording */
let REAL = null;               /* built on first use, so the page opens fast */
function buildReal() {
  if (REAL) return REAL;
  const N = D.n, NREF = D.n_ref;
  const dtms = b64(D.dt_ms, Uint8Array);
  const dt = new Float64Array(N);
  dt[0] = 0.031;
  for (let i = 1; i < N; i++) dt[i] = dtms[i - 1] / 1000;
  dt[NREF] = D.gap_s;                         /* the gap between the sessions */
  const chans = [b64(D.ch0, Int16Array), b64(D.ch1, Int16Array)].map((code) => {
    const R = new Float64Array(code.length);
    for (let i = 0; i < code.length; i++) R[i] = adcToR(code[i]);
    const r0 = pct(R, 1);
    const eps = new Float64Array(code.length);
    for (let i = 0; i < code.length; i++) eps[i] = Math.log(R[i] / r0) / GF;
    const s = buildSource(eps, dt, NREF);
    s.r0 = r0;
    return s;
  });
  const taskT0 = chans[0].t[NREF];
  REAL = {
    chans, nref: NREF, taskT0,
    segments: D.segments.map(([a, b, c]) => [a + taskT0, b + taskT0, c]),
    total: chans[0].t[N - 1],
  };
  return REAL;
}

/* ------------------------------------------------------------------ state */
/* nRMSE of each term alone at calibrated amplitude (real recording); MATCH scales terms to equal magnitude. */
const UNIT_NRMSE = { full: 0.7706, overshoot: 0.5720, recovery: 0.4790 };
const MATCH = {
  full: 1,
  overshoot: UNIT_NRMSE.full / UNIT_NRMSE.overshoot,
  recovery: UNIT_NRMSE.full / UNIT_NRMSE.recovery,
};

const S = {
  mode: "ideal", dose: 1, mech: "full", shift: 0, chan: 0,
  t0: 0, span: 24, rect: new Map(),
};

function activeSources() {
  return S.mode === "ideal" ? [IDEAL] : buildReal().chans;
}
function rectOf(src, key, shift) {
  const sh = shift === undefined ? S.shift : shift;
  const id = key + "|" + sh;
  if (!S.rect.has(id)) S.rect.set(id, rectify(src, sh));
  return S.rect.get(id);
}
function amplitudes() {
  const load = S.mech !== "recovery", un = S.mech !== "overshoot";
  const g = S.dose * MATCH[S.mech];
  return { A1: load ? g * P.A1 : 0, A2: load ? g * P.A2 : 0, kap: un ? g * P.kap : 0 };
}
function compose(src, key) {
  const { o1, o2, rc } = rectOf(src, key), { yInst, n } = src;
  const { A1, A2, kap } = amplitudes();
  const y = new Float64Array(n), f = new Float64Array(n),
        s = new Float64Array(n), r = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    f[i] = A1 * o1[i]; s[i] = A2 * o2[i]; r[i] = kap * rc[i];
    y[i] = yInst[i] + f[i] + s[i] + r[i];
  }
  return { y, f, s, r };
}

/* nRMSE of the current condition on the real recording (linear in dose). */
const conditionNrmse = () => S.dose * UNIT_NRMSE.full;

const DOSE_MAX = 1.3;
const SHIFT_LEVELS = [-2, -1.5, -1, -0.5, 0, 0.5, 1];

/* Fixed vertical range over all mechanisms, timescales and max dose, so sliders do not rescale the axis. */
const rangeCache = new Map();
function frozenRange(src, key, i0, i1) {
  const id = key + "|" + i0 + "|" + i1;
  if (rangeCache.has(id)) return rangeCache.get(id);
  let lo = Infinity, hi = -Infinity;
  for (let i = i0; i <= i1; i++) {
    if (src.yInst[i] < lo) lo = src.yInst[i];
    if (src.yInst[i] > hi) hi = src.yInst[i];
  }
  let top = hi, term = 1e-6;
  for (const sh of SHIFT_LEVELS) {
    const { o1, o2, rc } = rectOf(src, key, sh);
    for (const m of ["full", "overshoot", "recovery"]) {
      const load = m !== "recovery", un = m !== "overshoot";
      const g = DOSE_MAX * MATCH[m];
      const A1 = load ? g * P.A1 : 0, A2 = load ? g * P.A2 : 0, kp = un ? g * P.kap : 0;
      for (let i = i0; i <= i1; i++) {
        const f = A1 * o1[i], s = A2 * o2[i], r = kp * rc[i];
        if (src.yInst[i] + f + s + r > top) top = src.yInst[i] + f + s + r;
        if (f + s > term) term = f + s;
        if (r > term) term = r;
      }
    }
  }
  const out = { lo, hi: top, term };
  rangeCache.set(id, out);
  return out;
}

/* ---------------------------------------------------------------- drawing */
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function fit(cv) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth, h = parseInt(cv.getAttribute("height"), 10);
  cv.style.height = h + "px";
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}
/* Min/max decimation per pixel column. */
function envelope(y, i0, i1, cols) {
  const out = new Float64Array(cols * 2);
  for (let p = 0; p < cols; p++) {
    const a = i0 + Math.floor((i1 - i0) * p / cols);
    const b = Math.max(a + 1, i0 + Math.floor((i1 - i0) * (p + 1) / cols));
    let lo = Infinity, hi = -Infinity;
    for (let i = a; i < b && i < y.length; i++) {
      if (y[i] < lo) lo = y[i];
      if (y[i] > hi) hi = y[i];
    }
    out[p * 2] = lo; out[p * 2 + 1] = hi;
  }
  return out;
}
function trace(g, y, i0, i1, x0, xw, sc, color, width) {
  const cols = Math.max(2, Math.round(xw));
  const env = envelope(y, i0, i1, cols);
  g.strokeStyle = color; g.lineWidth = width; g.lineCap = "round"; g.lineJoin = "round";
  g.beginPath();
  for (let p = 0; p < cols; p++) {
    const x = x0 + xw * p / cols;
    g.moveTo(x, sc(env[p * 2 + 1])); g.lineTo(x, sc(env[p * 2]));
  }
  g.stroke();
  g.beginPath();
  for (let p = 0; p < cols; p++) {
    const x = x0 + xw * p / cols, v = sc((env[p * 2] + env[p * 2 + 1]) / 2);
    p ? g.lineTo(x, v) : g.moveTo(x, v);
  }
  g.stroke();
}
const niceStep = (range, n) => {
  const raw = range / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
};
const fmtTime = (t) => (t < 60 ? t.toFixed(t < 20 ? 1 : 0) + "s"
  : Math.floor(t / 60) + ":" + String(Math.round(t % 60)).padStart(2, "0"));

/* Current view: source, distorted signal, visible index range. */
function view(out) {
  const src = S.mode === "ideal" ? IDEAL : buildReal().chans[S.chan];
  const o = S.mode === "ideal" ? out[0] : out[S.chan];
  let i0 = 0, i1 = src.n - 1;
  if (S.mode === "real") {
    while (i0 < src.n - 1 && src.t[i0] < S.t0) i0++;
    while (i1 > 0 && src.t[i1] > S.t0 + S.span) i1--;
    i0 = Math.max(0, i0 - 1); i1 = Math.min(src.n - 1, i1 + 1);
  }
  const t0 = S.mode === "ideal" ? 0 : S.t0;
  const span = S.mode === "ideal" ? src.t[src.n - 1] : S.span;
  const key = S.mode === "ideal" ? "ideal0" : "real" + S.chan;
  return { src, o, i0, i1, t0, span, key };
}

function drawMain(out) {
  const cv = document.getElementById("main"); const { g, w, h } = fit(cv);
  const L = 46, Rp = 12, Tp = 14, B = 26, pw = w - L - Rp, ph = h - Tp - B;
  const { src, o, i0, i1, t0, span, key } = view(out);
  const clean = src.yInst, dist = o.y;
  let { lo, hi } = frozenRange(src, key, i0, i1);
  const pad = (hi - lo) * 0.14 || 0.05; lo -= pad; hi += pad;
  const sc = (v) => Tp + ph * (1 - (v - lo) / (hi - lo));
  const sx = (t) => L + pw * (t - t0) / span;

  /* gesture spans */
  g.fillStyle = css("--band");
  if (S.mode === "ideal") {
    for (const c of src.cycles) {
      const xa = sx(src.t[c.onset]);
      g.fillRect(xa, Tp, Math.max(1, sx(src.t[c.restFrom]) - xa), ph);
    }
  } else {
    for (const [a, b] of buildReal().segments) {
      if (b < t0 || a > t0 + span) continue;
      const xa = Math.max(L, sx(a)), xb = Math.min(L + pw, sx(b));
      if (xb > xa) g.fillRect(xa, Tp, xb - xa, ph);
    }
  }

  g.strokeStyle = css("--grid"); g.lineWidth = 1;
  g.fillStyle = css("--ink-3");
  g.font = '10px "IBM Plex Mono", monospace'; g.textAlign = "right"; g.textBaseline = "middle";
  const step = niceStep(hi - lo, 4);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    const yy = Math.round(sc(v)) + 0.5;
    g.beginPath(); g.moveTo(L, yy); g.lineTo(L + pw, yy); g.stroke();
    g.fillText(v.toFixed(step < 0.1 ? 2 : 1), L - 8, yy);
  }
  g.textAlign = "center"; g.textBaseline = "top";
  const tstep = niceStep(span, 5);
  for (let t = Math.ceil(t0 / tstep) * tstep; t <= t0 + span; t += tstep) {
    g.fillText(fmtTime(t), sx(t), h - B + 7);
  }

  g.save();
  g.beginPath(); g.rect(L, Tp - 2, pw, ph + 4); g.clip();
  trace(g, clean, i0, i1, L, pw, sc, css("--clean"), 1.5);
  trace(g, dist, i0, i1, L, pw, sc, css("--accent"), 2);
  g.restore();

  g.font = '9.5px "IBM Plex Mono", monospace'; g.fillStyle = css("--ink-3");
  g.textAlign = "center"; g.textBaseline = "top";
  if (S.mode === "ideal") {
    src.cycles.forEach((c, i) => {
      g.fillText(`${i + 1} · ${c.name}`, (sx(src.t[c.onset]) + sx(src.t[c.restFrom])) / 2, Tp + 3);
    });
    /* mark what is still there when the next cycle starts */
    for (let i = 1; i < src.cycles.length; i++) {
      const j = src.cycles[i].onset - 1, x = sx(src.t[j]);
      if (dist[j] - clean[j] < (hi - lo) * 0.02) continue;
      g.strokeStyle = css("--rec"); g.lineWidth = 1.4;
      g.beginPath(); g.moveTo(x, sc(clean[j])); g.lineTo(x, sc(dist[j])); g.stroke();
      g.beginPath(); g.arc(x, sc(dist[j]), 2.4, 0, 7); g.fillStyle = css("--rec"); g.fill();
    }
  } else {
    for (const [a, b, c] of buildReal().segments) {
      if (b < t0 || a > t0 + span) continue;
      const xm = sx((a + b) / 2);
      if (sx(b) - sx(a) > 15 && xm > L + 8 && xm < L + pw - 8) g.fillText("G" + c, xm, Tp + 3);
    }
  }
  document.getElementById("winLabel").textContent = S.mode === "ideal"
    ? `3 identical gestures · ${IDEAL_FS} Hz · no noise`
    : `${fmtTime(t0)} – ${fmtTime(t0 + span)} · ${S.span.toFixed(0)} s window`;
}

function drawTerms(out) {
  const cv = document.getElementById("terms"); const { g, w, h } = fit(cv);
  const L = 46, Rp = 12, Tp = 10, B = 18, pw = w - L - Rp, ph = h - Tp - B;
  const { src, o, i0, i1, key } = view(out);
  const hi = frozenRange(src, key, i0, i1).term;
  const sc = (v) => Tp + ph * (1 - v / (hi * 1.1));

  g.strokeStyle = css("--grid"); g.lineWidth = 1;
  const yz = Math.round(sc(0)) + 0.5;
  g.beginPath(); g.moveTo(L, yz); g.lineTo(L + pw, yz); g.stroke();
  g.fillStyle = css("--ink-3"); g.font = '10px "IBM Plex Mono", monospace';
  g.textAlign = "right"; g.textBaseline = "middle";
  g.fillText("0", L - 8, yz); g.fillText(hi.toFixed(2), L - 8, sc(hi));

  const cols = Math.max(2, Math.round(pw));
  const band = (arrs, color) => {
    g.beginPath();
    for (let p = 0; p < cols; p++) {
      const a = i0 + Math.floor((i1 - i0) * p / cols);
      const b = Math.max(a + 1, i0 + Math.floor((i1 - i0) * (p + 1) / cols));
      let m = 0;
      for (let i = a; i < b && i <= i1; i++) {
        let v = 0; for (const A of arrs) v += A[i];
        if (v > m) m = v;
      }
      const x = L + pw * p / cols;
      p ? g.lineTo(x, sc(m)) : g.moveTo(x, sc(m));
    }
    g.lineTo(L + pw, sc(0)); g.lineTo(L, sc(0)); g.closePath();
    g.fillStyle = color; g.fill();
  };
  g.save();
  g.beginPath(); g.rect(L, Tp - 2, pw, ph + 4); g.clip();
  band([o.f, o.s], css("--slow"));
  band([o.f], css("--fast"));
  g.globalAlpha = 0.8;
  band([o.r], css("--rec"));
  g.globalAlpha = 1;
  g.restore();
}

function drawScrub() {
  const fig = document.getElementById("scrubFig");
  fig.hidden = S.mode === "ideal";
  if (fig.hidden) return;
  const R = buildReal(), src = R.chans[S.chan];
  const cv = document.getElementById("scrub"); const { g, w, h } = fit(cv);
  const pad = 6, pw = w - pad * 2, ph = h - 18;
  const y = src.yInst;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < src.n; i++) { if (y[i] < lo) lo = y[i]; if (y[i] > hi) hi = y[i]; }
  const sc = (v) => 4 + ph * (1 - (v - lo) / (hi - lo || 1));

  g.fillStyle = css("--panel-2");
  g.fillRect(pad, 4, pw * (src.t[R.nref - 1] / R.total), ph);
  trace(g, y, 0, src.n - 1, pad, pw, sc, css("--clean"), 1);

  const xa = pad + pw * (S.t0 / R.total), xb = pad + pw * ((S.t0 + S.span) / R.total);
  g.fillStyle = css("--accent-soft"); g.fillRect(xa, 4, Math.max(2, xb - xa), ph);
  g.strokeStyle = css("--accent"); g.lineWidth = 1.5;
  g.strokeRect(xa, 4, Math.max(2, xb - xa), ph);

  g.fillStyle = css("--ink-3"); g.font = '9.5px "IBM Plex Mono", monospace';
  g.textBaseline = "top"; g.textAlign = "left";
  g.fillText("enrolment", pad + 3, ph + 8);
  g.fillText("task session", pad + pw * (R.taskT0 / R.total) + 3, ph + 8);
  g.textAlign = "right"; g.fillText(fmtTime(R.total), w - pad, ph + 8);
}

function drawAcc(nr) {
  const cv = document.getElementById("acc"); const { g, w, h } = fit(cv);
  const L = 34, Rp = 14, Tp = 12, B = 32, pw = w - L - Rp, ph = h - Tp - B;
  const XM = 1.12, YM = 84;
  const sx = (v) => L + pw * v / XM, sy = (v) => Tp + ph * (1 - v / YM);
  const live = S.shift === 0;

  g.strokeStyle = css("--grid"); g.lineWidth = 1;
  g.fillStyle = css("--ink-3"); g.font = '10px "IBM Plex Mono", monospace';
  g.textAlign = "right"; g.textBaseline = "middle";
  for (const v of [0, 20, 40, 60, 80]) {
    const yy = Math.round(sy(v)) + 0.5;
    g.beginPath(); g.moveTo(L, yy); g.lineTo(L + pw, yy); g.stroke();
    g.fillText(String(v), L - 6, yy);
  }
  g.setLineDash([3, 3]); g.strokeStyle = css("--ink-3");
  const yc = Math.round(sy(12.5)) + 0.5;
  g.beginPath(); g.moveTo(L, yc); g.lineTo(L + pw, yc); g.stroke();
  g.setLineDash([]);
  g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText("chance", L + 3, yc - 2);
  g.textAlign = "center"; g.textBaseline = "top";
  for (const v of [0, 0.25, 0.5, 0.75, 1.0]) g.fillText(v.toFixed(2), sx(v), h - B + 7);
  g.font = '10px "IBM Plex Sans", sans-serif';
  g.fillText("distortion nRMSE on the real recording", L + pw / 2, h - B + 21);

  const colors = { full: css("--accent"), overshoot: css("--fast"),
                   recovery: css("--rec"), drift: css("--clean") };
  for (const key of ["drift", "overshoot", "full", "recovery"]) {
    const pts = D.accuracy[key], on = key === S.mech;
    g.globalAlpha = live ? (on ? 1 : 0.42) : 0.18;
    g.strokeStyle = colors[key]; g.lineWidth = on ? 2.2 : 1.3;
    g.beginPath();
    pts.forEach(([x, y], i) => (i ? g.lineTo(sx(x), sy(y)) : g.moveTo(sx(x), sy(y))));
    g.stroke();
    g.fillStyle = colors[key];
    for (const [x, y] of pts) { g.beginPath(); g.arc(sx(x), sy(y), on ? 3.1 : 2.1, 0, 7); g.fill(); }
    const [lx, ly] = pts[pts.length - 1];
    g.font = (on ? "500 " : "") + '10.5px "IBM Plex Sans", sans-serif';
    g.textAlign = "right"; g.textBaseline = "bottom";
    g.fillText(key, sx(lx) - 5, sy(ly) - 7);
  }
  g.globalAlpha = 1;

  if (live) {
    const x = sx(Math.min(nr, XM));
    g.strokeStyle = css("--ink"); g.lineWidth = 1; g.setLineDash([2, 3]);
    g.beginPath(); g.moveTo(x, Tp); g.lineTo(x, Tp + ph); g.stroke();
    g.setLineDash([]);
  } else {
    g.fillStyle = css("--ink-2"); g.font = '11px "IBM Plex Sans", sans-serif';
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText("no runs at a shifted timescale", L + pw / 2, Tp + ph / 2);
  }
}

function measured(nr) {
  if (S.shift !== 0) return null;
  let best = null, bd = Infinity;
  for (const [x, y] of D.accuracy[S.mech]) {
    const d = Math.abs(x - nr); if (d < bd) { bd = d; best = [x, y]; }
  }
  return bd <= 0.02 ? best : null;
}

/* --------------------------------------------------------------- readouts */
/* Readouts on the idealized gestures. */
function idealStats(o) {
  const { yInst, cycles } = IDEAL, y = o.y;
  const amp = IDEAL_PEAK * GF;
  let peak = 0;
  for (const c of cycles) {
    let a = -Infinity;
    for (let i = c.onset; i < c.end; i++) a = Math.max(a, y[i]);
    peak = Math.max(peak, a);
  }
  /* what is still there when the next gesture begins */
  let res = 0, m = 0;
  for (let i = 1; i < cycles.length; i++) {
    const j = cycles[i].onset - 1; res += y[j] - yInst[j]; m++;
  }
  res = m ? res / m / amp : 0;
  /* fraction of the overshoot that decays during the long hold */
  const c = cycles[1];
  let hp = -Infinity;
  for (let i = c.holdFrom; i < c.holdTo; i++) hp = Math.max(hp, y[i]);
  const endHold = y[c.holdTo - 1];
  const relax = hp > amp ? (hp - endHold) / (hp - amp + 1e-9) : 0;
  return { peak: peak / amp, residual: res, relax: Math.min(Math.max(relax, 0), 1) };
}
function realStats(out) {
  const R = buildReal();
  let nr = 0, gain = 0, peak = 0;
  for (let c = 0; c < 2; c++) {
    const src = R.chans[c], y = out[c].y;
    let acc = 0;
    for (let i = 0; i < src.n; i++) {
      const d = y[i] - src.yInst[i]; acc += d * d;
      const code = rToAdc(src.r0 * Math.exp(y[i]));
      if (code > peak) peak = code;
    }
    nr += Math.sqrt(acc / src.n) / src.span;
    const task = y.subarray(R.nref);
    gain += (pct(task, 99) - pct(task, 1)) / src.span;
  }
  return { nrmse: nr / 2, gain: gain / 2, peak };
}

const TILES = {
  ideal: [
    ["Peak vs ideal", (s) => s.peak.toFixed(2) + "×", "tallest reading ÷ true peak"],
    ["Left at next onset", (s) => (s.residual * 100).toFixed(0) + "%", "of gesture height, still there"],
    ["Decay under hold", (s) => (s.relax * 100).toFixed(0) + "%", "of the overshoot, during the hold"],
  ],
  real: [
    ["Distortion nRMSE", (s) => s.nrmse.toFixed(3), "both channels, vs clean"],
    ["Range gain", (s) => s.gain.toFixed(2) + "×", "p1–p99 span vs clean"],
    ["Peak ADC code", (s) => String(s.peak), "of 1023, no clipping"],
  ],
};

/* ------------------------------------------------------------------ render */
let queued = false;
function render() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    const srcs = activeSources();
    const out = srcs.map((s, i) => compose(s, S.mode + i));
    const stats = S.mode === "ideal" ? idealStats(out[0]) : realStats(out);

    TILES[S.mode].forEach((t, i) => {
      document.getElementById("tk" + i).textContent = t[0];
      document.getElementById("tv" + i).textContent = t[1](stats);
      document.getElementById("tn" + i).textContent = t[2];
    });
    document.getElementById("tile1").classList.toggle("hot",
      S.mode === "ideal" && stats.residual > 0.25);

    const nr = conditionNrmse();
    const hit = measured(nr);
    document.getElementById("tv3").textContent = hit ? hit[1].toFixed(1) + "%" : "—";
    document.getElementById("tn3").textContent = hit
      ? `held-out · ${S.mech} at nRMSE ${hit[0].toFixed(2)}`
      : (S.shift !== 0 ? "not run at this timescale" : "no run at this magnitude");
    document.getElementById("tile3").classList.toggle("hot", !!hit && hit[1] < 20);

    drawMain(out); drawTerms(out); drawScrub(); drawAcc(nr);
  });
}

/* ---------------------------------------------------------------- controls */
const doseEl = document.getElementById("dose"), shiftEl = document.getElementById("shift");
doseEl.addEventListener("input", () => {
  S.dose = +doseEl.value;
  document.getElementById("doseVal").textContent = S.dose.toFixed(2) + "×";
  render();
});
shiftEl.addEventListener("input", () => {
  S.shift = +shiftEl.value;
  document.getElementById("shiftVal").textContent =
    (S.shift > 0 ? "+" : "") + S.shift.toFixed(1) + " dec";
  render();
});
function segGroup(id, apply) {
  const root = document.getElementById(id);
  root.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    [...root.querySelectorAll("button")].forEach((x) =>
      x.setAttribute("aria-pressed", String(x === b)));
    apply(b); render();
  });
}
segGroup("mech", (b) => { S.mech = b.dataset.m; });
segGroup("chan", (b) => { S.chan = +b.dataset.c; });
segGroup("mode", (b) => {
  S.mode = b.dataset.s;
  document.getElementById("chanWrap").hidden = S.mode === "ideal";
  document.querySelectorAll(".onlyIdeal").forEach((e) => { e.hidden = S.mode !== "ideal"; });
  document.querySelectorAll(".onlyReal").forEach((e) => { e.hidden = S.mode === "ideal"; });
  if (S.mode === "real" && !REAL) { buildReal(); S.t0 = REAL.taskT0 + 6; }
});

const scrubEl = document.getElementById("scrub");
let dragging = false;
function scrubTo(ev) {
  const R = buildReal(), r = scrubEl.getBoundingClientRect();
  const x = (ev.clientX ?? 0) - r.left;
  S.t0 = Math.min(Math.max(((x - 6) / (r.width - 12)) * R.total - S.span / 2, 0),
                  R.total - S.span);
  render();
}
scrubEl.addEventListener("pointerdown", (e) => {
  dragging = true; scrubEl.setPointerCapture(e.pointerId); scrubTo(e);
});
scrubEl.addEventListener("pointermove", (e) => { if (dragging) scrubTo(e); });
scrubEl.addEventListener("pointerup", () => { dragging = false; });
scrubEl.addEventListener("pointercancel", () => { dragging = false; });

document.getElementById("main").addEventListener("wheel", (e) => {
  if (S.mode === "ideal") return;
  e.preventDefault();
  const R = buildReal(), mid = S.t0 + S.span / 2;
  S.span = Math.min(Math.max(S.span * (e.deltaY > 0 ? 1.18 : 0.85), 4), R.total);
  S.t0 = Math.min(Math.max(mid - S.span / 2, 0), R.total - S.span);
  render();
}, { passive: false });

addEventListener("resize", render);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
new MutationObserver(render).observe(document.documentElement,
  { attributes: true, attributeFilter: ["data-theme"] });
if (document.fonts && document.fonts.ready) document.fonts.ready.then(render);

document.getElementById("doseVal").textContent = S.dose.toFixed(2) + "×";
render();
