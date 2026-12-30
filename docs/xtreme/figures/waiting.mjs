// The figures of 'xev_waiting.md': written by geobench's reports/xev-checked-events/draw.py.
const DATA = JSON.parse(`{"heavy":30.0,"usual":142.0,"rate":[2.5157,2.5055,2.495,2.4842,2.4731,2.4616,2.4498,2.4375,2.4249,2.4118,2.3982,2.3842,2.3697,2.3547,2.3393,2.3234,2.307,2.2903,2.273,2.2554,2.2374,2.2191,2.2004,2.1815,2.1623,2.1428,2.1232,2.1034,2.0835,2.0636,2.0436,2.0236,2.0038,1.984,1.9643,1.9449,1.9256,1.9067,1.8881,1.8698,1.8519,1.8344,1.8174,1.8009,1.785,1.7696,1.7548,1.7406,1.7271,1.7143,1.7022,1.6908,1.6802,1.6703,1.6612,1.653,1.6455,1.639,1.6332,1.6284,1.6244,1.6214,1.6192,1.618,1.6177,1.6183,1.6199,1.6224,1.6258,1.6302,1.6356,1.6419,1.6491,1.6573,1.6664,1.6765,1.6875,1.6994,1.7122,1.7259,1.7404,1.7558,1.772,1.789,1.8068,1.8252,1.8444,1.8642,1.8846,1.9055,1.927,1.9488,1.971,1.9935,2.0162,2.039,2.0618,2.0846,2.1073,2.1297,2.1517,2.1733,2.1943,2.2147,2.2342,2.2529,2.2704,2.2869,2.3021,2.3159,2.3282,2.3388,2.3478,2.355,2.3603,2.3635,2.3648,2.3639,2.3608,2.3554,2.3478,2.3379,2.3257,2.3112,2.2945,2.2754,2.2542,2.2307,2.2052,2.1777,2.1482,2.1169,2.0838,2.0492,2.013,1.9755,1.9368,1.8969,1.8562,1.8146,1.7724,1.7296,1.6865,1.6432,1.5997,1.5563,1.513,1.4701,1.4274,1.3853,1.3438,1.3029,1.2628,1.2235,1.1852,1.1478,1.1114,1.076,1.0418,1.0086,0.9766,0.9458,0.9161,0.8876,0.8603,0.8342,0.8093,0.7855,0.7629,0.7414,0.7211,0.7019,0.6837,0.6667,0.6506,0.6357,0.6217,0.6087,0.5968,0.5857,0.5756,0.5665,0.5582,0.5508,0.5444,0.5388,0.534,0.5302,0.5272,0.525,0.5237,0.5233,0.5238,0.5251,0.5273,0.5304,0.5345,0.5395,0.5455,0.5525,0.5605,0.5696,0.5798,0.5911,0.6037,0.6175,0.6326,0.6491,0.667,0.6864,0.7074,0.7301,0.7545,0.7807,0.8089,0.8391,0.8714,0.906,0.9429,0.9823,1.0243,1.069,1.1166,1.1671,1.2207,1.2776,1.3378,1.4015,1.4688,1.5398,1.6147,1.6936,1.7765,1.8635,1.9547,2.0502,2.15,2.2541,2.3626,2.4754,2.5924,2.7135,2.8388,2.9679,3.1008,3.2373,3.377,3.5197,3.6652,3.8129,3.9626,4.1139,4.2662,4.4191,4.5721,4.7246,4.8761,5.026,5.1737,5.3186,5.4601,5.5976,5.7306,5.8585,5.9807,6.0966,6.2059,6.308,6.4025,6.4891,6.5674,6.6371,6.6981,6.7501,6.793,6.8268,6.8515,6.8672,6.8739,6.8718,6.8611,6.8421,6.815,6.7802,6.7381,6.689,6.6334,6.5716,6.5042,6.4316,6.3543,6.2728,6.1874,6.0988,6.0073,5.9133,5.8174,5.72,5.6213,5.5219,5.4221,5.3221,5.2224,5.1233,5.0249,4.9275,4.8314,4.7368,4.6438,4.5527,4.4635,4.3763,4.2913,4.2086,4.1283,4.0503,3.9748,3.9017,3.8311,3.763,3.6975,3.6344,3.5737,3.5156,3.4598,3.4064,3.3553,3.3066,3.2601,3.2157,3.1735,3.1334,3.0952,3.059,3.0247,2.9922,2.9615,2.9324,2.9049,2.879,2.8545,2.8315,2.8097,2.7892,2.7699,2.7518,2.7346,2.7184,2.7032,2.6887,2.675,2.662,2.6497,2.6378,2.6265,2.6156,2.605,2.5947,2.5847,2.5748,2.565,2.5552,2.5455,2.5357,2.5258],"days":[0.0,5.0,10.0,15.0,20.0,25.0,30.0,35.0,40.0,45.0,50.0,55.0,60.0,65.0,70.0,75.0,80.0,85.0,90.0,95.0,100.0,105.0,110.0,115.0,120.0,125.0,130.0,135.0,140.0,145.0,150.0,155.0,160.0,165.0,170.0,175.0,180.0,185.0,190.0,195.0,200.0,205.0,210.0,215.0,220.0,225.0,230.0,235.0,240.0,245.0,250.0,255.0,260.0,265.0,270.0,275.0,280.0,285.0,290.0,295.0,300.0,305.0,310.0,315.0,320.0,325.0,330.0,335.0,340.0,345.0,350.0,355.0,360.0],"wait":[171.6,172.5,173.2,173.9,174.3,174.6,174.6,174.4,174.0,173.3,172.4,171.4,170.2,169.0,167.7,166.5,165.4,164.4,163.5,163.0,162.6,162.5,162.6,162.8,163.1,163.3,163.3,162.9,162.1,160.9,159.1,156.8,154.1,151.0,147.6,144.0,140.2,136.3,132.2,128.2,124.1,120.1,116.1,112.3,108.7,105.3,102.3,99.8,97.8,96.6,96.3,96.9,98.6,101.5,105.4,110.3,115.9,122.0,128.2,134.4,140.1,145.3,149.9,153.8,157.2,159.9,162.2,164.1,165.8,167.2,168.4,169.6,170.6],"band":[[152.0,152.8,154.0,154.4,154.8,155.0,155.2,155.3,155.0,154.5,153.7,152.7,151.7,150.5,149.2,147.8,146.9,146.2,145.7,145.3,145.3,145.4,145.2,145.4,146.3,147.4,147.6,147.5,147.0,145.9,144.1,142.1,139.5,136.6,133.3,129.8,126.0,122.2,118.2,114.2,110.1,106.3,102.3,98.5,95.0,91.7,88.4,85.6,83.5,82.1,81.4,82.0,83.6,86.1,89.7,94.1,99.7,105.2,110.1,116.2,121.2,126.3,130.9,134.4,137.6,140.5,143.0,144.9,146.2,147.7,148.7,149.8,151.0],[193.6,194.8,194.9,195.0,195.1,195.5,195.1,194.8,193.9,192.8,191.9,191.0,189.8,188.6,187.2,186.4,185.6,184.7,183.7,182.7,182.3,181.9,181.9,182.2,181.7,181.4,180.8,180.2,179.5,177.7,175.6,173.4,170.7,167.7,164.3,160.7,156.9,153.0,149.1,145.0,140.8,136.8,132.8,128.9,125.1,121.8,118.9,116.5,114.8,114.0,114.3,115.3,117.3,120.7,125.1,130.5,136.5,143.0,149.7,156.0,162.5,168.5,173.3,177.4,180.5,183.3,185.2,186.7,188.2,189.2,190.8,191.7,192.9]],"real":[162.0,157.7,156.9,155.4,157.6,156.8,157.9,153.6,153.2,154.6,153.0,148.0,156.3,151.6,150.4,156.3,162.6,160.1,158.6,153.6,148.6,144.6,144.5,146.7,149.3,148.9,151.5,149.5,147.3,145.5,140.5,141.6,136.6,132.8,131.5,126.5,121.5,122.1,118.0,113.0,108.0,103.0,99.9,94.9,89.9,85.7,82.7,77.7,74.1,78.3,76.7,85.1,92.0,97.8,106.5,111.2,107.8,108.5,112.4,117.9,131.9,130.8,140.1,145.2,146.9,146.3,145.3,143.9,158.8,157.3,162.4,161.2,164.5],"off":[[-20.2,-20.0,-19.8,-19.2,-20.0,-20.8,-19.8,-20.1,-20.1,-18.8,-18.2,-18.5,-18.7,-20.6,-19.0,-19.7,-20.1,-19.8,-18.5,-18.9,-18.2,-16.7,-17.0,-16.8,-16.3,-15.8,-16.5,-17.3,-15.9,-16.5,-16.9,-17.4,-16.4,-16.7,-16.8,-16.7,-17.5,-18.0,-17.8,-17.5,-18.1,-17.8,-18.2,-18.8,-18.4,-19.3,-17.8,-18.0,-19.1,-19.5,-19.0,-20.1,-20.5,-21.3,-19.6,-20.6,-21.5,-21.7,-23.6,-24.1,-23.2,-22.6,-23.0,-21.7,-21.2,-22.2,-22.7,-22.6,-21.7,-21.0,-20.6,-19.4,-21.5],[19.4,21.1,22.0,21.9,21.8,19.8,20.2,19.7,18.8,20.0,19.6,19.6,19.4,19.7,19.7,20.1,20.0,19.5,19.5,19.6,18.2,18.2,18.6,19.6,19.2,18.3,17.6,18.9,18.0,17.9,18.5,18.6,18.6,17.8,19.3,18.1,19.5,19.3,19.2,19.1,18.2,18.9,17.7,18.0,18.5,18.7,17.9,20.5,21.3,20.0,19.7,23.4,23.0,22.4,21.7,21.4,21.9,23.2,21.4,22.2,21.8,21.3,21.8,21.5,22.0,20.9,21.9,20.1,21.5,21.8,20.2,20.2,20.7]],"storms":{"30":226,"50":98,"75":43,"100":25},"years":88}`);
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


const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
// ---- waits for the next storm: a rate that never changes f1, the season f4, the record in ink
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], FIRSTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], YEAR = 365;
const dayWords = (d) => { d = ((Math.floor(d) % YEAR) + YEAR) % YEAR; let m = 11; while (FIRSTS[m] > d) m--; return `${d - FIRSTS[m] + 1} ${MONTH[m]}`; }, monthTicks = (W) => FIRSTS.map((d, m) => [d, MONTH[m]]).filter((_, m) => m % (W > 560 ? 1 : 2) === 0);
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const MEAN = DATA.rate.reduce((a, v) => a + v, 0) / YEAR, nearest = (x) => DATA.days.reduce((b, v, i) => (Math.abs(v - x) < Math.abs(DATA.days[b] - x) ? i : b), 0);
// the chance that nothing comes until each day after a date, when the rate is `times` as high, and the mean wait from every date
const quiet_until = (from, times, days) => { const out = [1]; for (let i = 0; i < days; i++) out.push(out[i] * Math.exp((-times * DATA.rate[(from + i) % YEAR]) / YEAR)); return out; };
function meanWaits(times) { const S = quiet_until(0, times, 2 * YEAR), whole = S[YEAR], out = []; let sum = 0; for (let i = 0; i < YEAR; i++) sum += (S[i] + S[i + 1]) / 2; for (let d = 0; d < YEAR; d++) { out.push(sum / S[d] / (1 - whole)); sum += (S[d + YEAR] + S[d + YEAR + 1]) / 2 - (S[d] + S[d + 1]) / 2; } return out; }

// ---- the mean wait from every date
function wait(box, alt) {
  let spot = null, f; const p = plot(box, alt, (W) => {
    const H = 320, X = DATA.days; f = frame(W, H, [0, YEAR], [0, 210], { yticks: [0, 50, 100, 150, 200], left: 34, xticks: monthTicks(W), x: "today", y: "mean wait for the next storm, days" }); let s = f.s;
    s += fill(area(X.map(f.X), DATA.band[0].map(f.Y), DATA.band[1].map(f.Y)), "f4", 0.2) + line(`M${f.X(0)} ${f.Y(DATA.usual).toFixed(1)}H${f.X(YEAR)}`, "f1", 1.8, dashed) + line(path(X.map(f.X), DATA.wait.map(f.Y)), "f4", 2.6);
    const hi = Math.max(...DATA.rate), base = f.Y(0); s += fill(area(range(0, YEAR - 1, 1).map(f.X), DATA.rate.map(() => base), DATA.rate.map((r) => base - (r / hi) * 46)), "muted", 0.28); if (spot !== null) s += line(`M${f.X(X[spot]).toFixed(1)} ${f.T}V${base}`, "muted", 1) + dot(f.X(X[spot]), f.Y(DATA.wait[spot]), "f4", 5); return [H, s];
  });
  key(box, [["f4", "the season, with 90 %"], ["f1", "a rate that never changes"], ["muted", "how often storms come", "band"]]); const out = quiet(box), go = () => { p.redraw(); const i = spot ?? DATA.wait.indexOf(Math.min(...DATA.wait)); say(out, spot === null ? "The shortest wait: on " : "On ", `${dayWords(DATA.days[i])} it's `, [`${num(DATA.wait[i], 0)} days`], ` on average (${num(DATA.band[0][i], 0)} to ${num(DATA.band[1][i], 0)}). ${spot === null ? "Touch a date." : ""}`); };
  hover(p.svg, (x) => { spot = nearest(clamp(((x - f.X(0)) / (f.X(YEAR) - f.X(0))) * YEAR, 0, YEAR)); go(); }, () => { spot = null; go(); }); go();
}

// ---- the whole law of the wait, in steps of 15 days
function law(box, alt) {
  const tools = make("div", box, "tools"), day = slider(tools, "Today is", 0, 364, 1, 243, dayWords), step = 15, LONG = 540;
  const p = plot(box, alt, (W) => {
    const S = quiet_until(day.value, 1, LONG), H = 290, f = frame(W, H, [0, LONG], [0, 0.26], { yticks: [], left: 34, xticks: [0, 120, 240, 360, 480].map((v) => [v, v]), x: "days until the next storm", y: `chance for each ${step} days, %` }), w = f.X(step) - f.X(0) - 1.5; let s = f.s + rows(f, W, [0, 0.1, 0.2].map((v) => [v, num(100 * v, 0)]));
    for (let a = 0; a < LONG; a += step) { const v = S[a] - S[a + step]; s += `<rect x="${(f.X(a) + 0.75).toFixed(1)}" width="${w.toFixed(1)}" y="${f.Y(v).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)" opacity="0.8"/>`; }
    const m = meanWaits(1)[day.value], half = S.findIndex((v) => v <= 0.5); return [H, s + line(`M${f.X(m).toFixed(1)} ${f.Y(0)}V${f.Y(0.24)}`, "f1", 2, dashed) + line(`M${f.X(half).toFixed(1)} ${f.Y(0)}V${f.Y(0.24)}`, "ink", 1.6)];
  });
  key(box, [["f4", "chance", "band"], ["ink", "the median"], ["f1", "the mean"]]); const out = quiet(box), go = () => { day.put(); p.redraw(); const S = quiet_until(day.value, 1, LONG); say(out, "The mean is ", [`${num(meanWaits(1)[day.value], 0)} days`], `, and half of the waits are over after ${S.findIndex((v) => v <= 0.5)}.`); }; day.input.oninput = go; go();
}

// ---- the record
function record(box, alt) {
  let spot = null, f; const X = DATA.days, inside = X.filter((_, i) => DATA.real[i] >= DATA.wait[i] + DATA.off[0][i] && DATA.real[i] <= DATA.wait[i] + DATA.off[1][i]).length;
  const p = plot(box, alt, (W) => { const H = 320; f = frame(W, H, [0, YEAR], [0, 230], { yticks: [0, 50, 100, 150, 200], left: 34, xticks: monthTicks(W), x: "today", y: "mean wait, days" }); const at = (k) => DATA.wait.map((v, i) => f.Y(v + DATA.off[k][i])); let s = f.s + fill(area(X.map(f.X), at(0), at(1)), "muted", 0.25) + line(path(X.map(f.X), DATA.wait.map(f.Y)), "f4", 2.4); X.forEach((x, i) => (s += dot(f.X(x), f.Y(DATA.real[i]), "ink", i === spot ? 5 : 2.6))); return [H, s]; });
  key(box, [["ink", "the record", "dot"], ["f4", "the season's rate"], ["muted", "90 % of made records", "band"]]); const out = quiet(box), go = () => { p.redraw(); if (spot === null) say(out, [`${inside} of ${X.length} dates`], " are inside the band. Touch one."); else say(out, `From ${dayWords(X[spot])} on the ${DATA.years} years had to wait `, [`${num(DATA.real[spot], 0)} days`], ` on average. The rate says ${num(DATA.wait[spot], 0)}.`); };
  hover(p.svg, (x) => { spot = nearest(clamp(((x - f.X(0)) / (f.X(YEAR) - f.X(0))) * YEAR, 0, YEAR)); go(); }, () => { spot = null; go(); }); go();
}

// ---- the same season, for storms that are rarer or more common: the wait as a share of the usual one
function rarer(box, alt) {
  const tools = make("div", box, "tools"), often = slider(tools, "Storms a year", -1.3, 1.7, 0.05, Math.log10(MEAN), (v) => num(10 ** v, 10 ** v < 1 ? 2 : 1)), xs = range(0, YEAR - 1, 1); let m, n;
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, YEAR], [Math.log2(0.25), Math.log2(3)], { yticks: [], left: 40, xticks: monthTicks(W), x: "today", y: "mean wait, times the usual one" }), Y = (v) => f.Y(Math.log2(clamp(v, 0.25, 3))); return [H, f.s + rows(f, W, [0.25, 0.5, 1, 2].map((v) => [Math.log2(v), v])) + line(path(xs.map(f.X), DATA.rate.map((r) => Y(MEAN / r))), "muted", 1.6, dashed) + line(path(xs.map(f.X), m.map((v) => Y((v * n) / YEAR))), "f4", 2.6)]; });
  key(box, [["f4", "the mean wait"], ["muted", "one over the rate of today"]]); const out = quiet(box), go = () => { often.put(); n = 10 ** often.value; m = meanWaits(n / MEAN); p.redraw(); const lo = Math.min(...m), hi = Math.max(...m); say(out, `Usually ${num(YEAR / n, 0)} days. Between `, [`${num(lo, 0)} and ${num(hi, 0)} days`], `, and shortest on ${dayWords(m.indexOf(lo))}.`); }; often.input.oninput = go; go();
}

const FIGURES = { wait, law, record, rarer };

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
