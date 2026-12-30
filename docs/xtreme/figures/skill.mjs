// The figures of 'xev_event_skill.md': written by geobench's reports/xev-checked-events/draw.py.
const DATA = JSON.parse(`{"wet":10.0,"usual":20,"spells":346,"seasons":[{"name":"Autumn 2018","first":243,"rain":[0.0,2.6,2.6,0.0,13.0,0.0,0.0,0.1,18.2,4.0,5.0,0.0,0.0,0.0,43.8,0.0,43.0,2.3,0.0,0.0,0.0,0.0,0.0,0.0,5.3,8.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3,1.1,0.0,0.1,0.0,0.0,5.8,0.0,0.0,0.0,136.0,12.7,2.2,0.1,0.0,0.0,0.0,0.0,1.7,20.1,0.0,0.0,9.6,0.0,0.5,0.2,0.0,0.0,0.2,0.0,0.0,4.0,0.0,0.1,0.0,0.0,1.6,2.6,22.2,115.3,15.5,14.5,7.0,3.9,0.0,1.1,2.4,0.0,1.3,0.0,0.0,0.0,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.4,9.7,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"warned":{"season":"00000000000000000000000000000000001111111111111111111100000000000000000000000000000000000000000000000000000000000000000000","rain":"00000110011000011110000000000000000000000000000011100000011000000000000000001111100000000000000000000000000000000000000000","lows":"00000100010000011110000000000000000000000000100011100000011001100000000000001111100000000000000000000000000000000000000000","seen":"00000100010000010100000000000000000000000001000011000000010011000000000000001111000000000000000000000000000000000000000000"}},{"name":"Autumn 1991","first":243,"rain":[0.0,13.7,0.0,0.0,2.0,28.8,0.0,0.0,0.0,0.0,5.4,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.0,0.0,0.0,1.2,0.0,0.0,0.0,0.0,0.0,74.3,0.0,0.0,0.0,0.8,0.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,24.9,0.6,0.0,1.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,6.6,14.3,2.1,2.2,3.4,7.9,15.8,0.0,0.0,0.0,0.0,1.9,0.6,6.7,18.9,78.2,9.8,0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"warned":{"season":"00000000000000000000000000000000001111111111111111111100000000000000000000000000000000000000000000000000000000000000000000","rain":"00110011000000000000000000000000001100000000000000001100000000000000000000000000000000000011000110000001110000000000000000","lows":"00100010000000000000000000000000001100001000000000001101000000000000000000000000000000000010000100000001100000000000000000","seen":"00100010000000000000000000000000001000010000000000001010000000000000000000000000000000000010000100000001100000000000000000"}},{"name":"Autumn 2019","first":243,"rain":[8.4,0.0,0.0,0.0,0.0,31.5,0.0,0.0,0.0,8.0,29.3,18.5,18.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.5,0.0,0.0,0.0,0.0,2.0,1.5,12.5,10.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.9,0.0,0.0,0.0,0.3,0.0,0.0,1.1,0.0,1.4,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,23.1,19.4,29.3,15.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"warned":{"season":"00000000000000000000000000000000001111111111111111111100000000000000000000000000000000000000000000000000000000000000000000","rain":"00000011000111100000000000000000000000000000000000011100000000000000000000000000000000000000011111000000000000000000000000","lows":"00000010000111100000000000000000000000000000000000011100000000000000000000000000000000000000011110000000000110000000000000","seen":"00000010001111000000000000000000000000000000000000011000000000000000000000000000000000000000111110000000001100000000000000"}}],"rules":{"day":{"season":[0.091,0.059],"rain":[0.255,0.162],"lows":[0.264,0.163],"seen":[0.352,0.224]},"near":{"season":[0.072,0.714],"rain":[0.939,1.0],"lows":[0.939,0.799],"seen":[0.954,0.722]},"first":{"season":[0.095,0.049],"rain":[0.052,0.03],"lows":[0.064,0.036],"seen":[0.176,0.102]},"ready":{"season":[0.101,0.052],"rain":[0.113,0.06],"lows":[0.15,0.073],"seen":[0.275,0.142]}},"ratios":[0.01,0.0108,0.0116,0.0125,0.0135,0.0145,0.0156,0.0168,0.0181,0.0195,0.021,0.0226,0.0244,0.0263,0.0283,0.0305,0.0328,0.0353,0.0381,0.041,0.0442,0.0476,0.0512,0.0552,0.0594,0.064,0.069,0.0743,0.08,0.0862,0.0928,0.1,0.1077,0.116,0.1249,0.1346,0.1449,0.1561,0.1682,0.1811,0.1951,0.2101,0.2263,0.2438,0.2626,0.2828,0.3046,0.3281,0.3534,0.3807,0.41,0.4416,0.4757,0.5123,0.5518,0.5944,0.6402,0.6896,0.7427,0.8],"worth":{"season":[0.0,0.0,0.0,0.041,0.064,0.062,0.061,0.066,0.089,0.108,0.106,0.112,0.113,0.122,0.137,0.123,0.14,0.162,0.113,0.077,0.056,0.044,0.024,0.009,-0.014,-0.031,-0.015,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"rain":[0.0,0.0,0.0,0.044,0.06,0.066,0.068,0.091,0.115,0.109,0.135,0.134,0.154,0.162,0.167,0.186,0.215,0.251,0.243,0.224,0.206,0.191,0.187,0.178,0.169,0.165,0.158,0.155,0.145,0.139,0.134,0.13,0.122,0.114,0.106,0.096,0.085,0.074,0.061,0.046,0.031,0.015,0.01,-0.005,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"lows":[0.0,0.0,0.012,0.057,0.057,0.067,0.069,0.093,0.103,0.144,0.15,0.163,0.178,0.218,0.243,0.265,0.29,0.323,0.297,0.277,0.239,0.222,0.211,0.189,0.181,0.168,0.162,0.158,0.145,0.145,0.137,0.13,0.121,0.11,0.102,0.094,0.083,0.07,0.058,0.041,0.031,0.011,0.004,-0.001,-0.002,-0.002,0.001,-0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"seen":[0.0,0.0,0.041,0.054,0.063,0.086,0.126,0.125,0.174,0.193,0.219,0.273,0.282,0.31,0.339,0.346,0.382,0.406,0.389,0.369,0.347,0.333,0.311,0.3,0.298,0.292,0.273,0.26,0.254,0.239,0.228,0.213,0.207,0.184,0.173,0.151,0.14,0.105,0.098,0.08,0.063,0.04,0.031,0.028,0.019,0.007,-0.007,-0.024,-0.024,-0.014,-0.016,-0.017,-0.018,-0.012,-0.012,-0.005,-0.01,-0.005,0.0,0.0]},"fixed":{"season":[-2.343,-2.105,-1.884,-1.679,-1.489,-1.312,-1.148,-0.995,-0.854,-0.723,-0.601,-0.488,-0.383,-0.285,-0.194,-0.11,-0.032,0.038,0.034,0.029,0.024,0.018,0.013,0.006,-0.001,-0.008,-0.017,-0.025,-0.035,-0.046,-0.057,-0.07,-0.084,-0.099,-0.116,-0.135,-0.155,-0.177,-0.202,-0.23,-0.261,-0.295,-0.333,-0.377,-0.425,-0.481,-0.544,-0.617,-0.702,-0.8,-0.917,-1.056,-1.224,-1.432,-1.695,-2.034,-2.489,-3.13,-4.095,-5.709],"rain":[-1.746,-1.551,-1.369,-1.201,-1.045,-0.9,-0.766,-0.641,-0.525,-0.417,-0.317,-0.225,-0.138,-0.058,0.016,0.085,0.149,0.206,0.202,0.198,0.194,0.189,0.183,0.178,0.171,0.165,0.157,0.149,0.14,0.13,0.12,0.108,0.096,0.082,0.067,0.05,0.031,0.011,-0.011,-0.037,-0.064,-0.096,-0.13,-0.17,-0.214,-0.264,-0.322,-0.388,-0.465,-0.554,-0.66,-0.786,-0.939,-1.128,-1.366,-1.674,-2.087,-2.669,-3.545,-5.009],"lows":[-1.714,-1.521,-1.343,-1.177,-1.022,-0.879,-0.746,-0.623,-0.508,-0.402,-0.303,-0.212,-0.127,-0.048,0.026,0.094,0.157,0.214,0.21,0.206,0.201,0.196,0.19,0.184,0.178,0.171,0.163,0.155,0.146,0.136,0.125,0.113,0.1,0.086,0.07,0.053,0.034,0.013,-0.011,-0.036,-0.065,-0.097,-0.133,-0.174,-0.219,-0.271,-0.331,-0.399,-0.478,-0.57,-0.679,-0.809,-0.967,-1.162,-1.407,-1.725,-2.151,-2.75,-3.654,-5.164],"seen":[-1.389,-1.219,-1.062,-0.916,-0.78,-0.654,-0.537,-0.429,-0.328,-0.234,-0.148,-0.067,0.008,0.077,0.142,0.202,0.258,0.307,0.304,0.3,0.296,0.291,0.286,0.281,0.275,0.269,0.262,0.254,0.246,0.237,0.227,0.216,0.205,0.192,0.178,0.162,0.145,0.126,0.105,0.082,0.056,0.027,-0.005,-0.042,-0.083,-0.13,-0.183,-0.245,-0.316,-0.399,-0.497,-0.615,-0.757,-0.932,-1.153,-1.439,-1.823,-2.364,-3.178,-4.539]},"toy":{"days":21,"wet":[4,5,6,12,17,18]}}`);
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
// ---- warnings of wet days: hits f4, false alarms f1, misses f2, the rain in ink
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], FIRSTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"';
const WHO = { season: "Season", rain: "Rain before", lows: "Yesterday's low", seen: "Today's low" }, HUE = { season: "f1", rain: "f3", lows: "f4", seen: "f2" }, RULE = { day: "Day by day", near: "Spells, one day off is fine", first: "The first day" };
const rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const runs = (days) => { const out = []; days.forEach((v, i) => { if (v && !days[i - 1]) out.push([i, i]); if (v) out[out.length - 1][1] = i; }); return out; };
// what each rule makes of the warnings: for each day "hit", "false", "miss" or nothing, and the counts
function judge(rule, warned, wet) {
  const n = wet.length, sign = new Array(n).fill(""); let hits = 0, wrong = 0, missed = 0; const W = runs(warned), S = runs(wet);
  if (rule === "near") { let j = 0; const good = new Set(), took = new Set(); W.forEach(([a, b], i) => { while (j < S.length && S[j][1] < a - 1) j++; if (j < S.length && S[j][0] <= b + 1) { good.add(i); took.add(j); j++; } }); W.forEach(([a, b], i) => { for (let d = a; d <= b; d++) sign[d] = good.has(i) ? "hit" : "false"; }); S.forEach(([a, b], k) => { if (!took.has(k)) for (let d = a; d <= b; d++) if (!warned[d]) sign[d] = "miss"; }); hits = good.size; wrong = W.length - hits; missed = S.length - took.size; }
  else for (let d = 0; d < n; d++) { const event = rule === "day" ? wet[d] : wet[d] && !wet[d - 1]; if (rule === "first" && wet[d] && !event) continue; if (warned[d] && event) { sign[d] = "hit"; hits++; } else if (warned[d]) { sign[d] = "false"; wrong++; } else if (event) { sign[d] = "miss"; missed++; } }
  return { sign, hits, wrong, missed };
}
const SIGN = { hit: "f4", false: "f1", miss: "f2" }, LEGEND = [["f4", "hit", "band"], ["f1", "false alarm", "band"], ["f2", "miss", "band"]], one = (n, w) => `${num(n, 0)} ${w}${n === 1 ? "" : w.endsWith("s") ? "es" : "s"}`;
const verdict = (out, j) => say(out, [one(j.hits, "hit")], `, ${one(j.missed, "miss")}, ${one(j.wrong, "false alarm")}. `, j.hits + j.missed ? `${pct(j.hits / (j.hits + j.missed))} of what came was warned` : "", j.hits + j.wrong ? `, and ${pct(j.hits / (j.hits + j.wrong))} of the warnings were right.` : ".");

// ---- one autumn, a day a column
function days(box, alt) {
  let k = 0, who = "rain", rule = "day", show = false; const A = choose(box, DATA.seasons.map((s, i) => [i, s.name]), 0, (i) => { k = i; if (show) go(); }), B = choose(box, Object.entries(WHO), who, (w) => { who = w; if (show) go(); }), C = choose(box, Object.entries(RULE), rule, (r) => { rule = r; if (show) go(); }); let j;
  const p = plot(box, alt, (W) => {
    const s0 = DATA.seasons[k], n = s0.rain.length, H = 226, X = (d) => 4 + (d / n) * (W - 8), w = Math.max(1.6, (W - 8) / n - 0.8), base = 130, top = 14, Y = (v) => base - (Math.min(v, 100) / 100) * (base - top); let s = text(0, 10, "rain, mm a day", "start") + `<line x1="4" x2="${W - 4}" y1="${Y(DATA.wet).toFixed(1)}" y2="${Y(DATA.wet).toFixed(1)}" stroke="var(--muted)" ${dashed}/>`;
    s0.rain.forEach((v, d) => { if (v > 0) s += `<rect x="${X(d).toFixed(1)}" width="${w.toFixed(1)}" y="${Y(v).toFixed(1)}" height="${(base - Y(v)).toFixed(1)}" fill="var(--${v >= DATA.wet ? "ink" : "muted"})" opacity="${v >= DATA.wet ? 1 : 0.5}"/>`; }); s += line(`M4 ${base}H${W - 4}`, "muted", 1) + text(0, 160, "warnings", "start");
    [...s0.warned[who]].forEach((c, d) => { const q = j.sign[d]; if (c === "1") s += `<rect x="${X(d).toFixed(1)}" width="${w.toFixed(1)}" y="168" height="24" fill="var(--${q ? SIGN[q] : "muted"})" opacity="${q ? 1 : 0.5}"/>`; else if (q === "miss") s += `<rect x="${X(d).toFixed(1)}" width="${w.toFixed(1)}" y="184" height="8" fill="var(--f2)"/>`; }); s += line(`M4 192H${W - 4}`, "muted", 1); FIRSTS.forEach((d, m) => { const q = d - s0.first; if (q >= 0 && q < n) s += line(`M${X(q).toFixed(1)} 192v5`, "muted", 1) + text(X(q) + 4, 210, MONTH[m], "start"); }); return [H, s];
  });
  key(box, [...LEGEND, ["muted", "doesn't count", "band"]]); const out = quiet(box), go = () => { const s0 = DATA.seasons[k]; j = judge(rule, [...s0.warned[who]].map((c) => c === "1"), s0.rain.map((v) => v >= DATA.wet)); p.redraw(); verdict(out, j); }; j = { sign: [] }; show = true; A(); B(); C();
}

// ---- be the forecaster: touch a day to warn or not
function play(box, alt) {
  const n = DATA.toy.days, wet = Array.from({ length: n }, (_, d) => DATA.toy.wet.includes(d)); let warned = wet.map((_, d) => !!wet[d - 1]), C = 1;
  const p = plot(box, alt, (W) => { const w = Math.min(34, W / n), H = 96; C = w; let s = text(0, 10, "it rained", "start") + text(0, 62, "you warned", "start"); for (let d = 0; d < n; d++) { const x = d * w + 1; s += `<rect x="${x.toFixed(1)}" y="16" width="${(w - 2).toFixed(1)}" height="26" fill="${wet[d] ? "var(--ink)" : "none"}" stroke="var(--rule)"/><rect x="${x.toFixed(1)}" y="68" width="${(w - 2).toFixed(1)}" height="26" fill="${warned[d] ? "var(--f4)" : "none"}" stroke="var(--muted)"/>`; } return [H, s]; });
  const tools = make("div", box, "tools"); for (const [w, f] of [["The day after", (d) => !!wet[d - 1]], ["All the time", () => true], ["Perfect", (d) => wet[d]], ["Clear", () => false]]) make("button", tools, "", w).onclick = () => { warned = wet.map((_, d) => f(d)); go(); };
  const table = make("div", box); const go = () => { p.redraw(); table.replaceChildren(); const t = make("table", table), head = make("tr", make("thead", t)); for (const w of ["Counted", "Hit", "Right"]) make("th", head, "", w).style.cssText = "text-align:left;padding:2px 14px 2px 0"; const body = make("tbody", t); for (const [r, w] of Object.entries(RULE)) { const j = judge(r, warned, wet), tr = make("tr", body); for (const c of [w, `${j.hits} of ${j.hits + j.missed}`, j.hits + j.wrong ? `${j.hits} of ${j.hits + j.wrong}` : "—"]) make("td", tr, "", c).style.padding = "2px 14px 2px 0"; } };
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const r = p.svg.getBoundingClientRect(), d = Math.floor((e.clientX - r.left) / C); if (d >= 0 && d < n) { warned[d] = !warned[d]; go(); } }); go();
}

// ---- the same warnings by three rules: what share of the events is hit, what share of the warnings is right
const LONG = { day: "Day by day", near: "One day off is fine", first: "The first day", ready: "First day, own threshold" };
function rules(box, alt) {
  let rule = "day", show = false; const pick = choose(box, Object.entries(LONG), rule, (r) => { rule = r; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = Math.min(380, W), f = frame(W, H, [0, 1.02], [0, 1.02], { yticks: [], left: 34, xticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]), x: "warnings that were right, %", y: "events that were warned, %" }); let s = f.s + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)]));
    for (const c of [0.05, 0.1, 0.2, 0.4, 0.7]) { const xs = range(0, 200, 1).map((i) => c + ((1 - c) * i) / 200), ys = xs.map((x) => 1 / (1 / c + 1 - 1 / x)); s += line(path(xs.map(f.X), ys.map(f.Y)), "muted", 1, `opacity="0.5" ${dashed}`) + text(f.X(1) - 2, f.Y(ys[200]) - 4, pct(c), "end"); }
    for (const k of Object.keys(WHO)) { const [y, x] = DATA.rules[rule][k]; s += dot(f.X(x), f.Y(y), HUE[k], 7); } return [H, s];
  });
  key(box, Object.keys(WHO).map((k) => [HUE[k], WHO[k], "dot"])); const out = quiet(box), go = () => { p.redraw(); const [h, r] = DATA.rules[rule].rain; say(out, "The rain before warns of ", [pct(h, h < 0.1 ? 1 : 0)], ` of the events, and ${pct(r, r < 0.1 ? 1 : 0)} of its warnings are right.`); }; show = true; pick();
}

// ---- what a warning is worth, by the cost of acting on it
function worth(box, alt) {
  let how = "own", show = false, R = DATA.ratios; const pick = choose(box, [["own", "Each user has a threshold"], ["fixed", `Everybody gets the same ${DATA.usual} days`]], how, (h) => { how = h; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 300, ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], f = frame(W, H, [Math.log(R[0]), Math.log(R[R.length - 1])], [-0.2, 0.4], { yticks: [], left: 40, xticks: ticks.map((v) => [Math.log(v), num(100 * v, 0)]), x: "cost of acting, % of the loss that it saves", y: "saved, % of what a perfect forecast saves" }), xs = R.map((r) => f.X(Math.log(r))); let s = f.s + rows(f, W, [-0.2, 0, 0.2, 0.4].map((v) => [v, num(100 * v, 0)])); for (const k of Object.keys(WHO)) { let d = "", on = false; DATA[how === "own" ? "worth" : "fixed"][k].forEach((v, i) => { if (v < -0.2) { on = false; return; } d += `${on ? "L" : "M"}${xs[i].toFixed(1)},${f.Y(Math.min(v, 0.4)).toFixed(1)}`; on = true; }); s += line(d, HUE[k], 2.4); } return [H, s]; });
  key(box, Object.keys(WHO).map((k) => [HUE[k], WHO[k]])); const out = quiet(box), go = () => { p.redraw(); const D = DATA[how === "own" ? "worth" : "fixed"].lows, best = D.indexOf(Math.max(...D)); say(out, "With yesterday's low you save at most ", [pct(D[best])], `, when acting costs ${pct(R[best])} of the loss. ${how === "own" ? "" : "To others the same warnings do harm: they're below zero."}`); }; show = true; pick();
}

const FIGURES = { days, play, rules, worth };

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
