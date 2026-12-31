// The figures of 'xev_regimes.md': written by geobench's reports/xev-valencia-hidden-rate/draw.py.
const DATA = JSON.parse(`{"wet":10.0,"toy":{"days_on":3,"days_off":15,"rate":0.8},"weeks":[{"name":"Autumn 1957","start":"1957-09-15","rain":[0.0,2.7,0.3,0.0,0.0,1.7,0.0,0.0,0.0,0.0,0.0,0.0,1.6,0.3,0.0,3.4,26.3,24.1,38.7,0.6,0.0,0.0,0.0,0.0,0.0,0.0,2.9,57.1,2.8,125.1,7.2,0.0,0.0,0.0,10.9,10.6,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,0.0,0.0,6.1,0.0,0.0,0.5,0.0,0.0,20.3,2.9,0.0,0.0,0.0,0.0,2.2,2.5,0.5,0.0,0.0,0.0,0.0,0.0,1.3,0.0,0.5,0.0,0.0,0.0,0.0,0.0,0.0],"on":[0.08,0.082,0.084,0.086,0.088,0.09,0.092,0.094,0.096,0.097,0.099,0.101,0.106,0.122,0.19,0.511,0.991,0.999,0.991,0.515,0.194,0.127,0.113,0.113,0.127,0.195,0.52,0.954,0.872,0.954,0.525,0.218,0.218,0.522,0.991,0.99,0.508,0.184,0.114,0.097,0.092,0.09,0.089,0.087,0.085,0.084,0.083,0.081,0.08,0.079,0.082,0.096,0.164,0.487,0.848,0.48,0.156,0.087,0.07,0.066,0.064,0.062,0.061,0.06,0.059,0.058,0.057,0.056,0.055,0.054,0.054,0.053,0.052,0.051,0.051,0.05,0.049],"gp":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.001,0.008,0.963,1.0,0.96,0.01,0.001,0.0,0.0,0.0,0.0,0.001,0.009,0.783,0.035,0.769,0.009,0.002,0.001,0.009,0.911,0.934,0.008,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.005,0.7,0.004,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]},{"name":"Autumn 1989","start":"1989-09-01","rain":[0.0,0.0,1.7,134.4,60.5,5.0,37.4,0.4,0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.4,0.6,1.1,9.8,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,5.9,0.0,0.0,0.0,0.0,0.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,9.6,0.0,0.0,8.4,0.0,2.9,0.0,0.0,0.0,0.0,0.0,2.1,0.0,0.0,0.0,5.7,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.9,18.3,0.0,0.0,0.0,13.1,8.7,27.5,0.1,0.0,1.4,0.8,4.3,0.3,0.9,0.0,0.3,40.4,2.2,0.0,9.3,63.5,39.5,0.4,6.7,1.2,2.3,42.8,3.4,0.0,0.0,0.1,0.0,0.0,0.0,0.0],"on":[0.07,0.14,0.471,0.988,0.996,0.883,0.942,0.485,0.158,0.09,0.076,0.075,0.076,0.078,0.08,0.082,0.084,0.086,0.088,0.09,0.092,0.094,0.095,0.097,0.099,0.1,0.101,0.102,0.103,0.104,0.105,0.106,0.106,0.107,0.107,0.107,0.107,0.107,0.107,0.107,0.106,0.106,0.105,0.104,0.103,0.103,0.102,0.1,0.099,0.098,0.097,0.096,0.094,0.093,0.091,0.09,0.088,0.087,0.085,0.084,0.082,0.081,0.08,0.078,0.077,0.076,0.079,0.093,0.162,0.485,0.855,0.524,0.292,0.534,0.944,0.88,0.938,0.48,0.15,0.079,0.062,0.059,0.06,0.075,0.142,0.457,0.821,0.508,0.291,0.536,0.988,0.987,0.492,0.179,0.172,0.454,0.788,0.436,0.13,0.064,0.049,0.046,0.044,0.044,0.044],"gp":[0.0,0.0,0.004,0.874,0.969,0.051,0.754,0.004,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.004,0.62,0.008,0.002,0.014,0.773,0.041,0.681,0.005,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.002,0.61,0.006,0.001,0.008,0.858,0.903,0.007,0.001,0.001,0.004,0.613,0.004,0.0,0.0,0.0,0.0,0.0,0.0,0.0]},{"name":"Autumn 2024","start":"2024-09-15","rain":[0.0,0.0,21.5,8.7,6.5,12.3,13.6,0.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.8,0.0,0.0,0.0,0.2,0.0,0.0,0.4,12.6,0.2,0.2,0.0,null,0.0,0.0,15.2,2.8,0.0,15.2,null,23.0,6.6,1.3,0.0,0.3,0.0,0.0,18.9,0.0,0.0,0.0,null,0.0,0.0,0.0,0.0,0.0,8.2,0.2,0.0,0.0,null,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"on":[0.169,0.495,0.9,0.636,0.633,0.992,0.99,0.508,0.186,0.118,0.105,0.102,0.103,0.103,0.104,0.105,0.106,0.106,0.107,0.107,0.107,0.107,0.107,0.107,0.107,0.107,0.11,0.125,0.194,0.522,0.893,0.52,0.197,0.146,0.163,0.212,0.522,0.911,0.644,0.644,0.975,0.929,0.967,0.503,0.176,0.108,0.107,0.172,0.495,0.859,0.489,0.166,0.106,0.1,0.083,0.071,0.068,0.066,0.065,0.064,0.063,0.063,0.07,0.078,0.068,0.059,0.057,0.055,0.054,0.054,0.053,0.052,0.051,0.051,0.05,0.049,0.049],"gp":[0.001,0.006,0.748,0.016,0.014,0.918,0.896,0.009,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.001,0.008,0.695,0.006,0.001,0.001,0.0,0.001,0.007,0.737,0.014,0.02,0.882,0.467,0.845,0.006,0.001,0.0,0.0,0.001,0.004,0.639,0.006,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]}],"dry":[[1,1],[2,2],[3,4],[5,7],[8,14],[15,30],[31,400]],"groups":[{"days":427,"came":0.2201,"error":0.0201,"regimes":0.211,"season":0.0409,"hawkes":0.209,"cox":0.2014},{"days":336,"came":0.0655,"error":0.0135,"regimes":0.0727,"season":0.041,"hawkes":0.0723,"cox":0.0742},{"days":619,"came":0.0614,"error":0.0096,"regimes":0.0356,"season":0.0406,"hawkes":0.0368,"cox":0.0431},{"days":811,"came":0.0345,"error":0.0064,"regimes":0.0307,"season":0.0404,"hawkes":0.0313,"cox":0.033},{"days":1586,"came":0.034,"error":0.0046,"regimes":0.0301,"season":0.0397,"hawkes":0.0306,"cox":0.0305},{"days":2684,"came":0.0246,"error":0.003,"regimes":0.029,"season":0.0379,"hawkes":0.0292,"cox":0.0291},{"days":6015,"came":0.0229,"error":0.0019,"regimes":0.0236,"season":0.0297,"hawkes":0.0239,"cox":0.0237}]}`);
const COLOURS = `html { --paper: #ffffff; --panel: #E4ECEF; --ink: #0E1E28; --muted: #4E616C; --rule: #C6D3D9; --f1: #eb6834; --f2: #8a5cd0; --f3: #1baa7a; --f4: #2a78d6; }
html.dark { --paper: #1c1917; --panel: #12212A; --ink: #DAE5EA; --muted: #8DA1AB; --rule: #23353F; --f1: #e76624; --f2: #9887ef; --f3: #00a888; --f4: #338ced; }`;
// ---- small tools
const make = (tag, parent, name = "", text = "") => { const e = document.createElement(tag); e.className = name; e.textContent = text; parent.append(e); return e; };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const num = (v, d = 1) => v.toFixed(d).replace(/^-(?=[0.]*$)/, "").replace("-", "−");
const count = (v) => (Math.round(v) || 0).toLocaleString("en-US").replace("-", "−");
const ink = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function say(node, ...parts) {   // strings, and [value] in bold
  node.replaceChildren();
  for (const p of parts) Array.isArray(p) ? make("b", node, "", p[0]) : node.append(p);
}
function slider(parent, words, low, high, step, value, show) {
  const label = make("label", parent), text = make("span", label), input = make("input", label);
  Object.assign(input, { type: "range", min: low, max: high, step }); input.value = value;
  const put = () => say(text, words + " ", [show(+input.value)]);
  input.setAttribute("aria-label", words); put();
  return { input, get value() { return +input.value; }, set value(v) { input.value = v; put(); }, put };
}
const button = (parent, words, act) => { const b = make("button", parent, "", words); b.type = "button"; b.onclick = act; return b; };
function key(parent, entries) {   // [colour, words, "dot" | "band"]
  const row = make("div", parent, "key");
  for (const [colour, words, kind] of entries) { const s = make("span", row, kind === "dot" ? "dot" : "", words); s.style.setProperty("--k", `var(--${colour})`); if (kind === "band") { s.style.setProperty("--h", "9px"); s.style.setProperty("--o", "0.25"); } }
  return row;
}
// an SVG that is drawn again when its width changes; `draw(W)` returns [height, markup]
function plot(parent, alt, draw) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); parent.append(svg);
  svg.setAttribute("role", "img"); svg.setAttribute("aria-label", alt);
  let width = 0;
  const redraw = () => { const W = svg.clientWidth || svg.parentNode.clientWidth; if (!W) return; width = W; const [H, inside] = draw(W); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px"; svg.innerHTML = inside; };
  new ResizeObserver(() => { if (svg.clientWidth !== width) redraw(); }).observe(svg);
  return { svg, redraw };
}
const at = (svg, e) => { const b = svg.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
function hover(svg, move, leave) { svg.style.touchAction = "pan-y"; const go = (e) => move(...at(svg, e)); svg.addEventListener("pointermove", go); svg.addEventListener("pointerdown", go); svg.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") leave(); }); }
const path = (xs, ys) => { let s = "M"; for (let i = 0; i < xs.length; i++) s += (i ? "L" : "") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); return s; };
const area = (xs, lo, hi) => path([...xs, ...[...xs].reverse()], [...hi, ...[...lo].reverse()]) + "Z";
const line = (d, colour, w = 2, more = "") => `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linejoin="round" ${more}/>`;
const fill = (d, colour, o = 0.18) => `<path d="${d}" fill="var(--${colour})" opacity="${o}"/>`;
const dot = (x, y, colour = "ink", r = 3.2) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="var(--${colour})" stroke="var(--paper)" stroke-width="1"/>`;
const text = (x, y, s, anchor = "middle", name = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" class="${name}">${s}</text>`;

// axes for a height (cm) against a distance (km); returns the two scales and the markup
function frame(W, H, [x0, x1], [y0, y1], o = {}) {
  const L = o.left ?? 36, R = 6, T = o.top ?? 18, B = o.bottom ?? 34;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  let s = "";
  for (const v of o.yticks || [-20, 0, 20]) if (v >= y0 && v <= y1) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(L - 6, Y(v) + 4, num(v, o.digits || 0), "end");
  const span = x1 - x0, step = [50, 100, 200, 250, 500, 1000, 2000, 5000].find((k) => span / k <= Math.max(3, W / 95)) || 5000;
  for (let v = Math.ceil(x0 / step - 1e-9) * step; !o.xticks && v <= x1 + 1e-9; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + (X(v) < W - 12 ? text(X(v), H - B + 16, count(v)) : "");
  for (const [v, w] of o.xticks || []) s += text(X(v), H - B + 16, w);
  s += text((L + W) / 2, H - 2, o.x || "distance along the ring, km") + text(0, 11, o.y || "sea level, cm from the mean", "start");
  return { X, Y, s, L, R, T, B, back: (px) => x0 + ((px - L) / (W - L - R)) * (x1 - x0), up: (py) => y1 - ((py - T) / (H - T - B)) * (y1 - y0) };
}


function normals(seed) { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); }
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const dice = (seed) => { let a = seed; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], dateOf = (start, i) => new Date(Date.parse(start + "T00:00Z") + i * 864e5), dayWords = (d) => `${d.getUTCDate()} ${MONTH[d.getUTCMonth()]}`;
const rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
// ---- wet days and their hidden rate: the record in ink, the season f3, a Hawkes process f4, the hidden rate f1
const pct = (v, d = 0) => `${num(100 * v, d)} %`;
// the rain of some weeks as bars on top of a plot: returns the markup and the width of a day
function rainBars(w, f, W, cut) {
  const big = Math.max(40, ...w.rain.map((v) => v ?? 0)), up = (v) => cut - 4 - (v / big) * (cut - 24), wide = Math.max(1, f.X(1) - f.X(0) - 0.6); let s = `<line x1="${f.L}" x2="${W - f.R}" y1="${up(DATA.wet).toFixed(1)}" y2="${up(DATA.wet).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="3 3"/>` + text(f.L - 6, up(DATA.wet) + 4, String(DATA.wet), "end") + text(f.L - 6, up(big) + 6, num(big, 0), "end");
  w.rain.forEach((v, d) => { if (v) s += `<rect x="${f.X(d).toFixed(1)}" y="${up(v).toFixed(1)}" width="${wide.toFixed(1)}" height="${(cut - 4 - up(v)).toFixed(1)}" fill="var(--ink)" opacity="${v >= DATA.wet ? 1 : 0.35}"/>`; }); return [s, wide];
}
const monthTicks = (w, f, W, H) => w.rain.map((_, d) => { const t = dateOf(w.start, d); return t.getUTCDate() === 1 ? text(Math.min(f.X(d), W - 14), H - 16, MONTH[t.getUTCMonth()]) : ""; }).join("");

// ---- a rate that is off or on, and its events
function toy(box, alt) {
  const N = 180, T = DATA.toy; let seed = 5; const tools = make("div", box, "tools"), out = quiet(box), on = slider(tools, "days on, on average", 0.5, 15, 0.5, T.days_on, (v) => num(v, 1)), off = slider(tools, "days off, on average", 2, 60, 1, T.days_off, (v) => num(v, 0)), rate = slider(tools, "events a day when it's on", 0.1, 3, 0.1, T.rate, (v) => num(v, 1)); let spells, hits;
  const draw = () => { const u = dice(seed), wait = (m) => -m * Math.log(1 - u()); let t = 0, is = u() < on.value / (on.value + off.value); spells = []; hits = []; while (t < N) { const end = Math.min(N, t + wait(is ? on.value : off.value)); if (is) { spells.push([t, end]); for (let e = t + wait(1 / rate.value); e < end; e += wait(1 / rate.value)) hits.push(e); } t = end; is = !is; } };
  const p = plot(box, alt, (W) => {
    const H = 200, f = frame(W, H, [0, N], [0, 1.15], { yticks: [], top: 14, bottom: 58, left: 34, xticks: [], x: "days", y: " " }); let m = rows(f, W, [[0, "off"], [1, "on"]]) + f.s, d = `M${f.X(0)} ${f.Y(0)}`; spells.forEach(([a, b]) => { m += `<rect x="${f.X(a).toFixed(1)}" y="${f.Y(1).toFixed(1)}" width="${(f.X(b) - f.X(a)).toFixed(1)}" height="${(f.Y(0) - f.Y(1)).toFixed(1)}" fill="var(--f1)" opacity="0.2"/>`; d += `H${f.X(a).toFixed(1)}V${f.Y(1).toFixed(1)}H${f.X(b).toFixed(1)}V${f.Y(0).toFixed(1)}`; }); m += line(d + `H${f.X(N)}`, "f1", 2);
    hits.forEach((t) => { m += dot(f.X(t), H - 44, "ink", 3); }); for (const k of [0, 30, 60, 90, 120, 150]) m += text(f.X(k) + (k ? 0 : 4), H - 18, k); return [H, m];
  });
  key(box, [["f1", "the state"], ["ink", "events", "dot"]]); const go = () => { draw(); p.redraw(); const empty = spells.filter(([a, b]) => !hits.some((t) => t >= a && t < b)).length; say(out, `It was on ${spells.length} times, with `, [`${hits.length} events`], `. ${empty === 1 ? "One time" : empty + " times"} nothing came, and you'd never know.`); };
  for (const q of [on, off, rate]) q.input.oninput = () => { q.put(); go(); }; button(tools, "Another draw", () => { seed++; go(); }); go();
}

// ---- some weeks: the chance that it was on, and the hidden rate of 17.1
function states(box, alt) {
  let i = DATA.weeks.length - 1, show = false, spot = null, f; const pick = choose(box, DATA.weeks.map((w, n) => [n, w.name]), i, (n) => { i = n; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const w = DATA.weeks[i], n = w.rain.length, H = 310, cut = 92; f = frame(W, H, [0, n], [0, 1], { yticks: [], top: cut + 24, left: 34, xticks: [], x: " ", y: "rain, mm" }); const [bars, wide] = rainBars(w, f, W, cut), xs = w.rain.map((_, d) => f.X(d) + wide / 2);
    let s = text(0, cut + 14, "chance, %", "start") + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)])) + f.s + bars + monthTicks(w, f, W, H) + w.on.map((v, d) => `<rect x="${(xs[d] - wide / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${wide.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f1)" opacity="0.45"/>`).join("") + line(path(xs, w.gp.map(f.Y)), "f4", 1.8);
    if (spot !== null) s += line(`M${xs[spot].toFixed(1)} ${H - f.B}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  key(box, [["ink", "rain"], ["f1", "it was on"], ["f4", "a wet day, from the curve of 17.1"]]); const out = quiet(box), go = () => { p.redraw(); const w = DATA.weeks[i]; if (spot === null) say(out, [`${w.rain.filter((v) => v >= DATA.wet).length} wet days`], " in these weeks. Touch the plot to read one."); else say(out, `${dayWords(dateOf(w.start, spot))}: ${w.rain[spot] === null ? "no data" : num(w.rain[spot], 1) + " mm"}. It was on with a chance of `, [pct(w.on[spot])], "."); };
  hover(p.svg, (x) => { spot = clamp(Math.floor(f.back(x)), 0, DATA.weeks[i].rain.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- the chance of a wet day after so many dry ones: what came, and three stories
const STORY = { season: ["Season", "f3", "the season"], hawkes: ["Rain before", "f4", "the Hawkes process"], cox: ["Hidden curve", "f2", "the hidden curve"], regimes: ["Regimes", "f1", "the regimes"] };
function dry(box, alt) {
  const G = DATA.groups; let m = "regimes", spot = 0, show = false, f; const pick = choose(box, Object.entries(STORY).map(([k, v]) => [k, v[0]]), m, (k) => { m = k; if (show) go(); }), names = DATA.dry.map(([a, b]) => (a === b ? `${a}` : b > 99 ? `${a}+` : `${a}–${b}`));
  const p = plot(box, alt, (W) => {
    const H = 270, top = 0.27; f = frame(W, H, [-0.5, G.length - 0.5], [0, top], { yticks: [], top: 26, left: 34, xticks: names.map((v, k) => [k, v]), x: "days since the last wet day", y: "chance of a wet day, %" }); const xs = G.map((_, k) => f.X(k)); let s = rows(f, W, [0, 0.05, 0.1, 0.15, 0.2].map((v) => [v, num(100 * v, 0)])) + f.s + line(path(xs, G.map((g) => f.Y(g[m]))), STORY[m][1], 2.2) + G.map((g, k) => dot(xs[k], f.Y(g[m]), STORY[m][1], 3.5)).join("");
    G.forEach((g, k) => { s += line(`M${xs[k].toFixed(1)} ${f.Y(Math.max(0, g.came - 1.645 * g.error)).toFixed(1)}V${f.Y(Math.min(top, g.came + 1.645 * g.error)).toFixed(1)}`, "ink", 1.6) + dot(xs[k], f.Y(g.came), "ink", k === spot ? 6 : 4); }); return [H, s];
  });
  key(box, [["ink", "what came, 1990 to 2024", "dot"], ...Object.values(STORY).map(([w, c]) => [c, w.toLowerCase()])]); const out = quiet(box), go = () => { p.redraw(); const g = G[spot]; say(out, `${names[spot]} ${names[spot] === "1" ? "day" : "days"} after the last wet day, `, [pct(g.came, 1)], ` of the days were wet. ${STORY[m][2][0].toUpperCase() + STORY[m][2].slice(1)} said ${pct(g[m], 1)}.`); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)), 0, G.length - 1); go(); }, () => {}); show = true; pick();
}

const FIGURES = { toy, states, dry };

export default {
  async render({ model, el }) {
    if (!document.getElementById("gp-colours")) document.head.append(Object.assign(document.createElement("style"), { id: "gp-colours", textContent: COLOURS }));
    const style = el.querySelector("link");   // the plots measure themselves, so wait for their styles
    if (style && !style.sheet) await new Promise((go) => { style.onload = style.onerror = go; });
    const box = make("div", el, "fig"), alt = model.get("alt") || "";
    box.setAttribute("role", "group"); box.setAttribute("aria-label", alt);
    box.style.minHeight = "22rem";   // hold the place until the figure is drawn
    new IntersectionObserver((list, me) => { if (list.some((e) => e.isIntersecting)) { me.disconnect(); box.style.minHeight = ""; FIGURES[model.get("figure")](box, alt, model.get("solved")); } }, { rootMargin: "900px" }).observe(box);
  },
};
