// The figures of 'xev_cox_process.md': written by geobench's reports/xev-valencia-hidden-rate/draw.py.
const DATA = JSON.parse(`{"wet":10.0,"toy":{"rate":0.12,"spread":1.2,"memory":12},"windows":[1,2,3,5,7,10,14,21,30,45,61,91,182,365],"lags":[1,2,3,4,5,6,7,8,9,10,11,12,13,14],"looks":{"record":{"spread":[[0.958,0.958,0.958],[1.125,1.125,1.125],[1.227,1.227,1.227],[1.314,1.314,1.314],[1.384,1.384,1.384],[1.379,1.379,1.379],[1.479,1.479,1.479],[1.469,1.469,1.469],[1.467,1.467,1.467],[1.421,1.421,1.421],[1.48,1.48,1.48],[1.569,1.569,1.569],[1.54,1.54,1.54],[1.495,1.495,1.495]],"again":[[5.16,5.16,5.16],[2.378,2.378,2.378],[1.535,1.535,1.535],[1.613,1.613,1.613],[1.153,1.153,1.153],[1.026,1.026,1.026],[1.027,1.027,1.027],[0.9,0.9,0.9],[0.85,0.85,0.85],[0.954,0.954,0.954],[0.775,0.775,0.775],[0.881,0.881,0.881],[1.247,1.247,1.247],[1.067,1.067,1.067]]},"season":{"spread":[[0.957,0.913,1.005],[0.956,0.911,1.005],[0.956,0.91,1.007],[0.957,0.905,1.012],[0.956,0.903,1.02],[0.957,0.896,1.027],[0.957,0.889,1.032],[0.953,0.881,1.044],[0.956,0.869,1.059],[0.954,0.852,1.077],[0.958,0.847,1.08],[0.958,0.828,1.119],[0.949,0.777,1.15],[0.948,0.715,1.232]],"again":[[0.996,0.74,1.277],[0.997,0.742,1.279],[0.998,0.716,1.279],[0.998,0.742,1.28],[0.999,0.743,1.307],[0.975,0.718,1.257],[1.001,0.744,1.309],[1.003,0.72,1.26],[1.004,0.747,1.288],[1.006,0.748,1.264],[1.008,0.724,1.292],[1.01,0.725,1.269],[1.0,0.727,1.299],[0.989,0.729,1.275]]},"hawkes":{"spread":[[0.964,0.904,1.026],[1.135,1.054,1.218],[1.239,1.143,1.338],[1.347,1.226,1.472],[1.401,1.267,1.548],[1.444,1.303,1.593],[1.468,1.313,1.641],[1.495,1.325,1.682],[1.512,1.328,1.706],[1.521,1.319,1.752],[1.525,1.315,1.779],[1.534,1.291,1.824],[1.514,1.23,1.899],[1.515,1.138,1.984]],"again":[[5.109,4.368,5.85],[2.659,2.147,3.248],[1.663,1.279,2.123],[1.254,0.922,1.613],[1.089,0.769,1.435],[1.026,0.718,1.334],[1.001,0.693,1.309],[1.003,0.694,1.286],[0.979,0.721,1.288],[0.98,0.722,1.289],[0.982,0.698,1.292],[0.984,0.725,1.269],[0.987,0.701,1.299],[0.989,0.703,1.301]]},"cox":{"spread":[[0.956,0.869,1.057],[1.13,1.015,1.259],[1.233,1.103,1.385],[1.346,1.19,1.537],[1.403,1.232,1.619],[1.457,1.268,1.691],[1.486,1.297,1.741],[1.514,1.309,1.784],[1.539,1.322,1.826],[1.552,1.318,1.864],[1.557,1.324,1.912],[1.56,1.305,1.92],[1.559,1.256,2.018],[1.549,1.142,2.151]],"again":[[5.135,4.164,6.361],[2.659,2.046,3.478],[1.765,1.303,2.328],[1.357,0.997,1.819],[1.204,0.87,1.614],[1.103,0.77,1.488],[1.052,0.743,1.438],[1.029,0.72,1.389],[1.017,0.721,1.391],[1.006,0.696,1.393],[0.982,0.698,1.396],[1.01,0.699,1.373],[1.013,0.701,1.352],[1.015,0.703,1.353]]}},"weeks":[{"name":"Autumn 1957","start":"1957-09-15","rain":[0.0,2.7,0.3,0.0,0.0,1.7,0.0,0.0,0.0,0.0,0.0,0.0,1.6,0.3,0.0,3.4,26.3,24.1,38.7,0.6,0.0,0.0,0.0,0.0,0.0,0.0,2.9,57.1,2.8,125.1,7.2,0.0,0.0,0.0,10.9,10.6,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,0.0,0.0,6.1,0.0,0.0,0.5,0.0,0.0,20.3,2.9,0.0,0.0,0.0,0.0,2.2,2.5,0.5,0.0,0.0,0.0,0.0,0.0,1.3,0.0,0.5,0.0,0.0,0.0,0.0,0.0,0.0],"middle":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.001,0.008,0.963,1.0,0.96,0.01,0.001,0.0,0.0,0.0,0.0,0.001,0.009,0.783,0.035,0.769,0.009,0.002,0.001,0.009,0.911,0.934,0.008,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.005,0.7,0.004,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"low":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.124,0.217,0.112,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.067,0.0,0.03,0.0,0.0,0.0,0.0,0.091,0.137,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.036,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"high":[0.068,0.048,0.033,0.045,0.045,0.036,0.049,0.077,0.086,0.074,0.039,0.052,0.096,0.127,0.151,0.369,1.0,1.0,1.0,0.384,0.103,0.054,0.063,0.088,0.102,0.114,0.361,1.0,0.54,1.0,0.396,0.263,0.224,0.442,1.0,1.0,0.34,0.093,0.125,0.101,0.102,0.085,0.06,0.054,0.052,0.06,0.058,0.045,0.075,0.034,0.031,0.08,0.12,0.267,1.0,0.303,0.128,0.071,0.064,0.049,0.065,0.053,0.051,0.062,0.052,0.037,0.048,0.082,0.028,0.062,0.039,0.038,0.036,0.038,0.035,0.044,0.073],"season":[0.051,0.052,0.053,0.055,0.056,0.057,0.058,0.059,0.06,0.061,0.062,0.063,0.064,0.065,0.066,0.066,0.067,0.068,0.068,0.069,0.069,0.069,0.07,0.07,0.07,0.07,0.07,0.07,0.07,0.069,0.069,0.069,0.069,0.068,0.068,0.067,0.067,0.066,0.066,0.065,0.064,0.064,0.063,0.062,0.061,0.061,0.06,0.059,0.058,0.057,0.057,0.056,0.055,0.054,0.053,0.053,0.052,0.051,0.05,0.05,0.049,0.048,0.047,0.047,0.046,0.045,0.045,0.044,0.044,0.043,0.042,0.042,0.041,0.041,0.04,0.04,0.04]},{"name":"Autumn 1989","start":"1989-09-01","rain":[0.0,0.0,1.7,134.4,60.5,5.0,37.4,0.4,0.5,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.4,0.6,1.1,9.8,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,5.9,0.0,0.0,0.0,0.0,0.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,9.6,0.0,0.0,8.4,0.0,2.9,0.0,0.0,0.0,0.0,0.0,2.1,0.0,0.0,0.0,5.7,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.9,18.3,0.0,0.0,0.0,13.1,8.7,27.5,0.1,0.0,1.4,0.8,4.3,0.3,0.9,0.0,0.3,40.4,2.2,0.0,9.3,63.5,39.5,0.4,6.7,1.2,2.3,42.8,3.4,0.0,0.0,0.1,0.0,0.0,0.0,0.0],"middle":[0.0,0.0,0.004,0.874,0.969,0.051,0.754,0.004,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.004,0.62,0.008,0.002,0.014,0.773,0.041,0.681,0.005,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.002,0.61,0.006,0.001,0.008,0.858,0.903,0.007,0.001,0.001,0.004,0.613,0.004,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"low":[0.0,0.0,0.0,0.073,0.094,0.0,0.032,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.016,0.0,0.0,0.0,0.051,0.0,0.038,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.015,0.0,0.0,0.0,0.073,0.098,0.0,0.0,0.0,0.0,0.025,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"high":[0.055,0.132,0.321,1.0,1.0,0.61,1.0,0.212,0.118,0.09,0.06,0.071,0.099,0.037,0.024,0.034,0.044,0.037,0.044,0.037,0.035,0.053,0.039,0.069,0.083,0.08,0.084,0.096,0.06,0.096,0.064,0.056,0.057,0.048,0.043,0.046,0.065,0.06,0.07,0.068,0.128,0.097,0.062,0.058,0.046,0.057,0.06,0.046,0.071,0.063,0.046,0.065,0.032,0.035,0.071,0.055,0.05,0.039,0.029,0.082,0.053,0.049,0.092,0.044,0.039,0.055,0.072,0.093,0.11,0.366,1.0,0.37,0.224,0.418,1.0,0.454,1.0,0.269,0.101,0.088,0.068,0.077,0.085,0.104,0.152,0.306,1.0,0.295,0.202,0.365,1.0,1.0,0.385,0.159,0.185,0.306,1.0,0.355,0.145,0.039,0.054,0.055,0.054,0.032,0.061],"season":[0.033,0.034,0.036,0.037,0.038,0.039,0.041,0.042,0.043,0.044,0.046,0.047,0.048,0.05,0.051,0.052,0.053,0.055,0.056,0.057,0.058,0.059,0.06,0.061,0.062,0.063,0.064,0.065,0.066,0.066,0.067,0.068,0.068,0.069,0.069,0.069,0.07,0.07,0.07,0.07,0.07,0.07,0.07,0.069,0.069,0.069,0.069,0.068,0.068,0.067,0.067,0.066,0.066,0.065,0.064,0.064,0.063,0.062,0.061,0.061,0.06,0.059,0.058,0.057,0.057,0.056,0.055,0.054,0.053,0.053,0.052,0.051,0.05,0.05,0.049,0.048,0.047,0.047,0.046,0.045,0.045,0.044,0.044,0.043,0.042,0.042,0.041,0.041,0.04,0.04,0.04,0.039,0.039,0.038,0.038,0.038,0.037,0.037,0.037,0.036,0.036,0.036,0.035,0.035,0.035]},{"name":"Autumn 2024","start":"2024-09-15","rain":[0.0,0.0,21.5,8.7,6.5,12.3,13.6,0.2,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,2.8,0.0,0.0,0.0,0.2,0.0,0.0,0.4,12.6,0.2,0.2,0.0,null,0.0,0.0,15.2,2.8,0.0,15.2,null,23.0,6.6,1.3,0.0,0.3,0.0,0.0,18.9,0.0,0.0,0.0,null,0.0,0.0,0.0,0.0,0.0,8.2,0.2,0.0,0.0,null,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"middle":[0.001,0.006,0.748,0.016,0.014,0.918,0.896,0.009,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.001,0.008,0.695,0.006,0.001,0.001,0.0,0.001,0.007,0.737,0.014,0.02,0.882,0.467,0.845,0.006,0.001,0.0,0.0,0.001,0.004,0.639,0.006,0.001,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"low":[0.0,0.0,0.042,0.0,0.0,0.113,0.077,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.036,0.0,0.0,0.0,0.0,0.0,0.0,0.047,0.0,0.0,0.064,0.001,0.089,0.0,0.0,0.0,0.0,0.0,0.0,0.035,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"high":[0.119,0.258,1.0,0.51,0.447,1.0,1.0,0.266,0.168,0.083,0.064,0.085,0.084,0.083,0.071,0.073,0.033,0.062,0.053,0.066,0.067,0.059,0.063,0.087,0.064,0.087,0.068,0.107,0.234,0.415,1.0,0.502,0.118,0.091,0.266,0.172,0.404,1.0,0.44,0.414,1.0,1.0,1.0,0.32,0.135,0.072,0.096,0.15,0.385,1.0,0.324,0.12,0.139,0.087,0.027,0.034,0.048,0.037,0.035,0.048,0.043,0.051,0.034,0.072,0.034,0.049,0.038,0.029,0.028,0.033,0.034,0.014,0.041,0.03,0.022,0.031,0.029],"season":[0.052,0.053,0.055,0.056,0.057,0.058,0.059,0.06,0.061,0.062,0.063,0.064,0.065,0.066,0.066,0.067,0.068,0.068,0.069,0.069,0.069,0.07,0.07,0.07,0.07,0.07,0.07,0.07,0.069,0.069,0.069,0.069,0.068,0.068,0.067,0.067,0.066,0.066,0.065,0.064,0.064,0.063,0.062,0.061,0.061,0.06,0.059,0.058,0.057,0.057,0.056,0.055,0.054,0.053,0.053,0.052,0.051,0.05,0.05,0.049,0.048,0.047,0.047,0.046,0.045,0.045,0.044,0.044,0.043,0.042,0.042,0.041,0.041,0.04,0.04,0.04,0.039]}]}`);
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

const MODEL = { season: ["Season only", "f3", "the season"], hawkes: ["Rain before", "f4", "the Hawkes process"], cox: ["Hidden rate", "f1", "the hidden rate"] };

// ---- a hidden rate and its events
function toy(box, alt) {
  const N = 180, T = DATA.toy; let seed = 3; const tools = make("div", box, "tools"), out = quiet(box);
  const s = slider(tools, "spread of the log-rate, s", 0, 2, 0.1, T.spread, (v) => num(v, 1)), l = slider(tools, "memory ℓ, days", 1, 60, 1, T.memory, (v) => num(v, 0)); let g, hits;
  const draw = () => { const z = normals(seed), u = dice(seed + 99), keep = Math.exp(-1 / l.value), fresh = Math.sqrt(1 - keep * keep); g = [z()]; for (let d = 1; d < N; d++) g.push(keep * g[d - 1] + fresh * z()); hits = g.map((v) => { const r = T.rate * Math.exp(s.value * v - s.value ** 2 / 2); let k = 0, p = Math.exp(-r), c = p; const x = u(); while (x > c && k < 9) { k++; p *= r / k; c += p; } return k; }); };
  const p = plot(box, alt, (W) => {
    const H = 270, rate = g.map((v) => T.rate * Math.exp(s.value * v - s.value ** 2 / 2)), top = 1.2, f = frame(W, H, [0, N], [0, top], { yticks: [0, 0.5, 1], digits: 1, top: 26, bottom: 62, left: 30, xticks: [], x: "days", y: "events a day" }); let m = f.s; const xs = rate.map((_, d) => f.X(d));
    m += `<clipPath id="toy${W}"><rect x="${f.L}" y="${f.T - 4}" width="${W - f.L - f.R}" height="${H - f.T - f.B + 4}"/></clipPath><g clip-path="url(#toy${W})">` + fill(area(xs, xs.map(() => f.Y(0)), rate.map(f.Y)), "f1", 0.18) + line(path(xs, rate.map(f.Y)), "f1", 2.2) + line(`M${f.L} ${f.Y(T.rate).toFixed(1)}H${W - f.R}`, "f3", 1.8, 'stroke-dasharray="5 4"') + "</g>";
    hits.forEach((k, d) => { for (let i = 0; i < k; i++) m += dot(f.X(d), H - f.B + 11 + 8 * i, "ink", 3); }); for (const d of [0, 30, 60, 90, 120, 150]) m += text(f.X(d) + (d ? 0 : 4), H - 18, d); return [H, m];
  });
  key(box, [["f1", "the hidden rate"], ["f3", "its mean"], ["ink", "events", "dot"]]);
  const go = () => { draw(); p.redraw(); const D = 30; let more = 0; for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) more += T.rate * T.rate * (Math.exp(s.value ** 2 * Math.exp(-Math.abs(a - b) / l.value)) - 1); say(out, `Here are ${hits.reduce((a, b) => a + b, 0)} events in half a year. In many such records the count of a month has a variance of `, [`${num(1 + more / (T.rate * D), 1)} times`], " its mean."); };
  for (const q of [s, l]) q.input.oninput = () => { q.put(); go(); }; button(tools, "Another draw", () => { seed++; go(); }); go();
}

// ---- a measure of bunching against a time, for the record and what three models make
function against(box, alt, o) {
  let m = "season", i = o.at, show = false, f; const pick = choose(box, Object.entries(MODEL).map(([k, v]) => [k, v[0]]), m, (k) => { m = k; if (show) go(); }), lg = o.log ? Math.log10 : (v) => v;
  const p = plot(box, alt, (W) => {
    const H = 280, R = DATA.looks; f = frame(W, H, [lg(o.xs[0]), lg(o.xs.at(-1))], [o.from, o.top], { yticks: o.yticks, digits: o.digits, top: 28, left: 30, xticks: o.xticks.map((v) => [lg(v), v]), x: o.x, y: o.y }); const xs = o.xs.map((v) => f.X(lg(v))), hue = MODEL[m][1], cap = (v) => f.Y(clamp(v, o.from, o.top)); let s = f.s + line(`M${f.L} ${f.Y(1).toFixed(1)}H${W - f.R}`, "muted", 1.2, 'stroke-dasharray="4 4"');
    s += fill(area(xs, R[m][o.what].map((r) => cap(r[1])), R[m][o.what].map((r) => cap(r[2]))), hue, 0.22) + line(path(xs, R[m][o.what].map((r) => cap(r[0]))), hue, 2.2); R.record[o.what].forEach((r, n) => { s += dot(xs[n], cap(r[0]), "ink", n === i ? 5.5 : 3.6); }); return [H, s];
  });
  key(box, [["ink", "the record", "dot"], ["muted", "no bunching"]]); const out = quiet(box), go = () => { p.redraw(); const r = DATA.looks[m][o.what][i], c = DATA.looks.record[o.what][i][0]; say(out, o.words(o.xs[i]), [num(c, o.say)], `. ${MODEL[m][2][0].toUpperCase() + MODEL[m][2].slice(1)} makes ${num(r[0], o.say)} (${num(r[1], o.say)} to ${num(r[2], o.say)}).`); };
  hover(p.svg, (x) => { const v = f.back(x); i = o.xs.reduce((a, d, n) => (Math.abs(lg(d) - v) < Math.abs(lg(o.xs[a]) - v) ? n : a), 0); go(); }, () => {}); show = true; pick();
}
const spread = (box, alt) => against(box, alt, { what: "spread", xs: DATA.windows, log: true, at: 8, from: 0.8, top: 2.2, yticks: [1, 1.5, 2], digits: 1, say: 2, xticks: [1, 3, 7, 30, 91, 365], x: "length of the window, days", y: "variance of the counts over their mean", words: (d) => (d === 1 ? "On single days the record has " : `In windows of ${d} days the record has `) });
const again = (box, alt) => against(box, alt, { what: "again", xs: DATA.lags, at: 0, from: 0, top: 7, yticks: [0, 2, 4, 6], digits: 0, say: 1, xticks: [1, 3, 5, 7, 10, 14], x: "days after a wet day", y: "times the season's chance", words: (d) => `${d === 1 ? "One day" : d + " days"} after a wet day another one comes more often than the season says, by a factor of ` });

// ---- some weeks, and the chance of rain that the model sees behind them
function hidden(box, alt) {
  let i = DATA.weeks.length - 1, show = false, spot = null, f; const pick = choose(box, DATA.weeks.map((w, n) => [n, w.name]), i, (n) => { i = n; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const w = DATA.weeks[i], n = w.rain.length, H = 330, cut = 92; f = frame(W, H, [0, n], [0, 1], { yticks: [], top: cut + 24, left: 34, xticks: [], x: " ", y: "rain, mm" }); const [bars, wide] = rainBars(w, f, W, cut), xs = w.rain.map((_, d) => f.X(d) + wide / 2);
    let s = text(0, cut + 14, "chance of a wet day, %", "start") + rows(f, W, [0, 0.25, 0.5, 0.75, 1].map((v) => [v, num(100 * v, 0)])) + f.s + bars + monthTicks(w, f, W, H) + fill(area(xs, w.low.map(f.Y), w.high.map(f.Y)), "f1", 0.2) + line(path(xs, w.middle.map(f.Y)), "f1", 2.2) + line(path(xs, w.season.map(f.Y)), "f3", 2, 'stroke-dasharray="5 4"');
    if (spot !== null) s += line(`M${xs[spot].toFixed(1)} ${H - f.B}V20`, "ink", 1.2, 'stroke-dasharray="3 3"'); return [H, s];
  });
  key(box, [["ink", "rain"], ["f1", "the hidden chance, with its 90 % range"], ["f3", "the season"]]); const out = quiet(box), go = () => { p.redraw(); const w = DATA.weeks[i]; if (spot === null) say(out, [`${w.rain.filter((v) => v >= DATA.wet).length} wet days`], " in these weeks. Touch the plot to read one."); else say(out, `${dayWords(dateOf(w.start, spot))}: ${w.rain[spot] === null ? "no data" : num(w.rain[spot], 1) + " mm"}. The hidden chance is `, [pct(w.middle[spot])], ` (${num(100 * w.low[spot], 0)} to ${num(100 * w.high[spot], 0)}), and the season says ${pct(w.season[spot])}.`); };
  hover(p.svg, (x) => { spot = clamp(Math.floor(f.back(x)), 0, DATA.weeks[i].rain.length - 1); go(); }, () => { spot = null; go(); }); show = true; pick();
}

const FIGURES = { toy, spread, again, hidden };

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
