// The figures of 'gp_chain.md'. DRAFT: result and score are filler.
const DATA = JSON.parse(`{"buoy":[25.77,25.74,25.66,25.61,25.57,25.56,25.56,25.57,25.6,25.58,25.58,25.59,25.55,25.46,25.36,25.28,25.28,25.29,25.31,25.23,25.23,25.26,25.28,25.24,25.18,25.12,25.18,25.17,25.17,25.14,25.12,25.05,24.99,24.97,25.04,25.04,24.9,24.82,24.82,24.88,24.91,24.94,25.0,24.87,24.83,24.79,24.75,24.7,24.69,24.7,24.71,24.7,24.7,24.67,24.64,24.59,24.52,24.4,24.31,24.2,24.16,24.18,24.14,24.1,24.07,24.08,24.06,24.08,24.06,24.07,24.03,24.15,24.19,24.22,24.25,24.28,24.36,24.42,24.38,24.45,24.48,24.51,24.53,24.53,24.55,24.55,24.49,24.46,24.52,24.51,24.44,24.4,24.35,24.35,24.35,24.31,24.27,24.28,24.27,24.28,24.28,24.29,24.24,24.17,24.12,24.11,24.15,24.16,24.22,24.28,24.39,24.35,24.49,24.53,24.55,24.56,24.65,24.36,24.39,24.39,24.51,24.63,24.7,24.65,24.66,24.69,24.75,24.89,24.84,25.1,24.92,24.78,24.85,24.85,24.86,24.93,24.9,24.82,24.84,24.84,24.89,24.96,24.99,25.0,25.0,24.97,24.94,24.93,24.86,24.88,24.86,24.89,24.86,24.81,24.9,24.9,24.92,24.91,24.94,24.96,24.99,25.02,25.11,25.16,25.13,25.16,25.17,25.17,25.24,25.28,25.35,25.41,25.42,25.46,25.42,25.61,25.79,25.8,25.79,25.88,25.92,25.98,25.98,26.0,26.0,25.99,26.02,26.03,26.04,26.0,26.01,26.0,26.07,26.05,25.96,25.95,26.01,26.09,26.12,26.17,26.29,26.5,26.46,26.33,26.32,26.48,26.72,26.81,26.78,26.85,26.88,26.85,26.8,26.86,26.78,26.78,26.84,26.94,27.19,27.2,27.08,27.13,27.07,26.99,27.33,27.44,27.31,27.26,27.39,27.27,27.32,27.28,27.42,27.45,27.23,27.05,27.36,27.11,27.59,27.58,27.79,27.44,27.43,27.84,27.54,27.46,27.61,27.75,27.81,27.81,27.82,27.86,27.88,27.89,27.9,28.05,28.04,28.1,28.15,28.14,28.09,28.16,28.19,28.16,28.17,28.17,28.21,28.21,28.23,28.19,28.18,28.17,28.14,28.17,28.13,28.06,28.02,28.19,28.35,28.41,28.25,28.2,28.19,28.21,28.18,28.16,28.15,28.12,28.02,27.91,27.85,27.77,27.62,27.84,27.95,27.96,27.95,27.94,27.9,27.89,27.87,27.9,27.98,28.17,28.26,28.18,28.4,28.07,28.04,28.05,28.02,28.03,27.98,28.02,28.06,28.05,28.1,28.25,28.18,28.07,28.06,27.98,27.97,27.9,27.78,27.79,27.75,27.65,27.53,27.42,27.36,27.34,27.29,27.21,27.27,27.4,27.4,27.36,27.31,27.27,27.27,27.32,27.36,27.3,27.27,27.19,27.08,26.97,26.88,26.78,26.72,26.68,26.65,26.57,26.52,26.56,26.51,26.42,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,25.43,25.44,25.41,25.43,25.4,25.46,25.43,25.4,25.4,25.4,25.44,25.43,25.42,25.45,25.47,25.47,25.44,25.48,25.51,25.51,25.63,25.74,25.74,25.74,25.77,25.76,25.82,25.88,26.03,26.1,26.03,26.02,26.04,26.02,26.03,26.12,26.21,26.07,26.14,26.09,26.17,26.18,26.27,26.24,26.39,26.33,26.36,26.35,26.32,26.32,26.43,26.59,26.67,26.64,26.6,26.62,26.57,26.6,26.61,26.59,26.59,26.72,26.74,26.78,27.28,27.72,27.38,27.2,27.17,27.3,27.67,27.42,27.44,27.46,27.53,27.51,27.49,27.5,27.5,27.49,27.47,27.56,27.55,27.53,27.49,27.46,27.58,27.9,27.66,27.69,28.21,28.19,28.08,27.88,27.9,27.93,27.94,27.81,27.71,27.87,28.14,27.92,27.84,27.87,27.89,27.86,27.84,27.86,27.79,27.8,27.92,28.23,28.05,27.97,27.97,27.93,28.0,27.91,27.89,27.78,27.65,27.64,27.62,27.7,27.78,27.82,27.82,27.78,27.77,27.77,27.72,27.7,27.68,27.65,27.63,27.62,27.59,27.51,27.41,27.34,27.24,27.09,27.05,26.98,26.97,26.93,26.94,26.93,26.89,26.87,26.86,26.86,26.87,26.87,26.87,26.84,26.79,26.76,26.7,26.63,26.56,26.55,26.51,26.5,26.47,26.57,26.57,26.56,26.58,26.62,26.64,26.6,26.6,26.62,26.64,26.62,26.63,26.86,26.8,26.65,26.57,26.49,26.38,26.25,26.12,25.95,25.82,25.83,25.83,25.83,25.78,25.8,25.77,25.76,25.71,25.69,25.61,25.62,25.6,25.61,25.6],"season":[25.68,25.647,25.613,25.58,25.548,25.515,25.484,25.452,25.421,25.39,25.359,25.329,25.299,25.27,25.241,25.212,25.184,25.157,25.13,25.103,25.077,25.051,25.025,25.0,24.976,24.952,24.929,24.906,24.883,24.862,24.84,24.819,24.799,24.779,24.76,24.741,24.722,24.704,24.687,24.67,24.654,24.638,24.623,24.608,24.594,24.58,24.567,24.554,24.542,24.53,24.519,24.508,24.498,24.488,24.478,24.47,24.461,24.453,24.446,24.439,24.432,24.426,24.42,24.415,24.41,24.405,24.401,24.398,24.394,24.392,24.389,24.387,24.385,24.384,24.383,24.382,24.382,24.382,24.383,24.383,24.384,24.386,24.387,24.389,24.392,24.394,24.397,24.401,24.404,24.408,24.412,24.416,24.421,24.426,24.431,24.436,24.442,24.447,24.453,24.46,24.466,24.473,24.48,24.487,24.495,24.502,24.51,24.518,24.527,24.535,24.544,24.553,24.562,24.571,24.581,24.591,24.601,24.611,24.621,24.632,24.642,24.653,24.665,24.676,24.688,24.699,24.711,24.724,24.736,24.749,24.762,24.775,24.788,24.802,24.815,24.829,24.843,24.858,24.873,24.887,24.903,24.918,24.934,24.949,24.966,24.982,24.998,25.015,25.032,25.05,25.067,25.085,25.103,25.122,25.141,25.16,25.179,25.198,25.218,25.238,25.258,25.279,25.3,25.321,25.342,25.364,25.386,25.408,25.431,25.454,25.477,25.5,25.524,25.548,25.572,25.597,25.621,25.646,25.671,25.697,25.723,25.749,25.775,25.802,25.828,25.855,25.882,25.91,25.937,25.965,25.993,26.022,26.05,26.079,26.107,26.136,26.165,26.195,26.224,26.254,26.283,26.313,26.343,26.373,26.403,26.433,26.463,26.493,26.524,26.554,26.584,26.614,26.645,26.675,26.705,26.735,26.765,26.795,26.825,26.855,26.885,26.914,26.944,26.973,27.002,27.031,27.06,27.088,27.116,27.144,27.172,27.199,27.226,27.253,27.28,27.306,27.332,27.357,27.382,27.407,27.431,27.455,27.478,27.501,27.523,27.545,27.567,27.588,27.608,27.628,27.647,27.666,27.684,27.702,27.719,27.735,27.751,27.766,27.78,27.794,27.807,27.82,27.832,27.843,27.853,27.863,27.872,27.88,27.887,27.894,27.9,27.905,27.91,27.914,27.917,27.919,27.92,27.921,27.921,27.92,27.918,27.915,27.912,27.908,27.903,27.897,27.891,27.884,27.876,27.867,27.857,27.847,27.836,27.824,27.811,27.798,27.783,27.768,27.753,27.736,27.719,27.701,27.683,27.664,27.644,27.623,27.602,27.58,27.557,27.534,27.51,27.486,27.461,27.435,27.409,27.382,27.355,27.327,27.299,27.27,27.241,27.211,27.181,27.15,27.119,27.087,27.055,27.023,26.99,26.957,26.924,26.891,26.857,26.822,26.788,26.753,26.718,26.683,26.648,26.613,26.577,26.541,26.505,26.469,26.433,26.397,26.361,26.325,26.289,26.253,26.217,26.181,26.144,26.109,26.073,26.037,26.001,25.966,25.93,25.895,25.86,25.825,25.791,25.757,25.722,25.689,25.655,25.622,25.589,25.556,25.524,25.491,25.46,25.428,25.397,25.367,25.337,25.307,25.277,25.248,25.22,25.191,25.164,25.136,25.109,25.083,25.057,25.032,25.007,24.982,24.958,24.935,24.912,24.889,24.867,24.845,24.824,24.804,24.784,24.764,24.745,24.727,24.709,24.691,24.674,24.658,24.642,24.627,24.612,24.597,24.583,24.57,24.557,24.545,24.533,24.522,24.511,24.5,24.49,24.481,24.472,24.463,24.455,24.447,24.44,24.434,24.427,24.421,24.416,24.411,24.406,24.402,24.399,24.395,24.392,24.39,24.387,24.386,24.384,24.383,24.382,24.382,24.382,24.382,24.383,24.384,24.385,24.387,24.389,24.391,24.394,24.397,24.4,24.403,24.407,24.411,24.415,24.42,24.424,24.429,24.435,24.44,24.446,24.452,24.458,24.465,24.471,24.478,24.485,24.493,24.5,24.508,24.516,24.525,24.533,24.542,24.551,24.56,24.569,24.578,24.588,24.598,24.608,24.618,24.629,24.64,24.651,24.662,24.673,24.685,24.696,24.708,24.721,24.733,24.746,24.758,24.771,24.785,24.798,24.812,24.826,24.84,24.854,24.869,24.884,24.899,24.914,24.93,24.945,24.961,24.978,24.994,25.011,25.028,25.045,25.063,25.081,25.099,25.117,25.136,25.155,25.174,25.193,25.213,25.233,25.253,25.274,25.295,25.316,25.337,25.359,25.381,25.403,25.425,25.448,25.471,25.494,25.518,25.542,25.566,25.59,25.615,25.64,25.665,25.691,25.716,25.742,25.768,25.795,25.822,25.848,25.876,25.903,25.931,25.958,25.986,26.015,26.043,26.071,26.1,26.129,26.158,26.187,26.217,26.246,26.276,26.306,26.335,26.365,26.395,26.425,26.456,26.486,26.516,26.546,26.577,26.607,26.637,26.667,26.698,26.728,26.758,26.788,26.818,26.848,26.877,26.907,26.936,26.966,26.995,27.024,27.052,27.081,27.109,27.137,27.165,27.193,27.22,27.247,27.273,27.299,27.325,27.351,27.376,27.401,27.425,27.449,27.472,27.495,27.518,27.54,27.562,27.583,27.603,27.623,27.643,27.661,27.68,27.697,27.715,27.731,27.747,27.762,27.777,27.791,27.804,27.817,27.829,27.84,27.851,27.86,27.87,27.878,27.886,27.893,27.899,27.904,27.909,27.913,27.916,27.918,27.92,27.921,27.921,27.92,27.918,27.916,27.913,27.909,27.904,27.899,27.893,27.885,27.878,27.869,27.86,27.849,27.838,27.827,27.814,27.801,27.787,27.772,27.757,27.741,27.724,27.706,27.688,27.669,27.649,27.628,27.607,27.585,27.563,27.54,27.516,27.492,27.467,27.442,27.416,27.389,27.362,27.334,27.306,27.277,27.248,27.218,27.188,27.158,27.127,27.095,27.063,27.031,26.999,26.966,26.932,26.899,26.865,26.831,26.797,26.762,26.727,26.692,26.657,26.621,26.586,26.55,26.514,26.478,26.442,26.406,26.37,26.334,26.298,26.262,26.226,26.19,26.153,26.118,26.082,26.046,26.01,25.975,25.939,25.904,25.869,25.834,25.799,25.765,25.731,25.697],"sat":[[17,24.94],[18,24.86],[36,24.52],[43,24.6],[54,24.15],[62,24.02],[76,23.65],[100,23.85],[101,24.4],[104,23.98],[112,24.37],[130,24.09],[131,24.15],[132,24.32],[167,24.77],[196,24.97],[206,25.36],[225,26.56],[233,26.75],[256,25.77],[263,27.53],[265,27.89],[271,28.06],[279,28.26],[303,27.31],[312,27.97],[335,27.23],[336,26.73],[356,26.18],[359,25.55],[366,25.34],[376,24.77],[404,24.4],[419,24.14],[421,24.23],[423,24.43],[439,24.51],[440,24.91],[442,24.69],[443,24.33],[467,23.61],[477,24.48],[486,24.36],[487,25.37],[488,25.38],[497,24.51],[498,24.86],[504,24.79],[509,23.82],[551,25.77],[571,25.48],[573,25.58],[588,25.33],[591,25.65],[598,26.23],[600,27.02],[601,27.43],[627,27.34],[629,27.11],[637,27.55],[643,27.65],[644,27.85],[647,27.14],[648,26.8],[663,27.27],[670,26.58],[682,26.63],[685,26.98],[700,25.66],[709,26.2],[710,26.2],[711,25.34]]}`);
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


const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
function palette() { const low = rgb("f4"), mid = rgb("paper"), high = rgb("f1"), deep = rgb("ink"); return (v) => { const t = clamp(v, -1, 1), a = Math.abs(t), end = t < 0 ? low : high; return mid.map((m, i) => { const c = m + (end[i] - m) * Math.min(1, a * 1.25); return a > 0.8 ? c + (deep[i] - c) * (a - 0.8) * 1.6 : c; }); }; }
const css = (c) => `rgb(${c.map(Math.round).join(",")})`, themed = (draw) => new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
const spot = (g, x, y, r, colour, edge, w = 1.3) => { g.beginPath(); g.arc(x, y, r, 0, 7); if (colour) { g.fillStyle = colour; g.fill(); } if (edge) { g.strokeStyle = edge; g.lineWidth = w; g.stroke(); } };
// ---- the chain itself: three diagonals, one sweep forward, one back
const SIZE = 0.3, BUOY = 0.05, NIGHT = 0.45, deg = (v, d = 2) => `${num(v, d)} °C`;
function chain(N, memory, size = SIZE) {   // Λ: the diagonal d and the one number e beside it
  const rho = Math.exp(-1 / memory), kick = size * size * (1 - rho * rho);
  return { d: Array.from({ length: N }, (_, t) => (t === 0 || t === N - 1 ? 1 : 1 + rho * rho) / kick), e: -rho / kick, rho, kick, logdet: -N * Math.log(size * size) - (N - 1) * Math.log(1 - rho * rho) };
}
function sweep(d, e, b) {   // pivots ℓ², then mean and variance backwards
  const N = d.length, pivot = [d[0]], c = [b[0]], mean = Array(N), variance = Array(N);
  for (let t = 1; t < N; t++) { pivot[t] = d[t] - (e * e) / pivot[t - 1]; c[t] = b[t] - (e * c[t - 1]) / pivot[t - 1]; }
  for (let t = N - 1; t >= 0; t--) { const g = -e / pivot[t], last = t === N - 1; mean[t] = c[t] / pivot[t] + (last ? 0 : g * mean[t + 1]); variance[t] = 1 / pivot[t] + (last ? 0 : g * g * variance[t + 1]); }
  return { pivot, mean, variance, logdet: pivot.reduce((s, v) => s + Math.log(v), 0) };
}
const random = (seed) => { let a = seed; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); };
const MONTHS = ["Jan", "Apr", "Jul", "Oct"].flatMap((m, i) => [[[0, 91, 182, 274][i], i ? m : "2012"], [366 + [0, 90, 181, 273][i], i ? m : "2013"]]);
const GAP = [358, 529], SAT = new Map(DATA.sat);
function filler(box, words) {
  Object.assign(box.style, { border: "2px dashed var(--f1)", borderRadius: "8px", padding: "0.8rem" });
  const p = make("p", box, "line"); p.style.color = "var(--ink)"; const b = make("b", p, "", "FILLER. "); b.style.color = "var(--f1)"; p.append(words);
}
const toggles = (box, entries, act) => { const g = spaced(box), on = {}; for (const [k, w, first] of entries) { on[k] = first; const b = button(g, w, () => { on[k] = !on[k]; b.setAttribute("aria-pressed", on[k]); act(on); }); b.setAttribute("aria-pressed", first); } return on; };
const pieces = (xs, ys) => { let s = "", pen = false; for (let i = 0; i < xs.length; i++) { if (ys[i] == null) { pen = false; continue; } s += (pen ? "L" : "M") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); pen = true; } return s; };

// ---- what we have (real readings)
function data(box, alt) {
  let less = false; const T = range(0, 730, 1);
  const shown = (v, t) => (v == null ? null : less ? v - DATA.season[t] : v);
  const p = plot(make("div", box), alt, (W) => {
    const f = frame(W, 270, [0, 730], less ? [-2.6, 1.2] : [23, 29], { yticks: less ? [-2, -1, 0, 1] : [24, 26, 28], xticks: W < 520 ? MONTHS.filter(([t]) => [0, 182, 366, 547].includes(t)) : MONTHS, x: "date", y: less ? "°C from the usual temperature of the day" : "temperature of the sea, °C" }), xs = T.map(f.X);
    return [270, `<rect x="${f.X(GAP[0])}" y="18" width="${f.X(GAP[1]) - f.X(GAP[0])}" height="${270 - 18 - 34}" fill="var(--muted)" opacity="0.13"/>` + f.s + text((f.X(GAP[0]) + f.X(GAP[1])) / 2, 32, "silent") + line(path(xs, T.map((t) => f.Y(shown(DATA.season[t], t)))), "muted", 1.4, 'stroke-dasharray="5 4"') + line(pieces(xs, T.map((t) => { const v = shown(DATA.buoy[t], t); return v == null ? null : f.Y(v); })), "f1", 2) + DATA.sat.map(([t, v]) => dot(f.X(t), f.Y(shown(v, t)), "f4", 3.4)).join("")];
  });
  key(box, [["f1", "buoy, 1 m deep, every day"], ["f4", "satellite, clear nights", "dot"], ["muted", "the usual temperature of the day"]]);
  const go = choose(box, [["raw", "The readings"], ["less", "Without the season"]], "raw", (k) => { less = k === "less"; p.redraw(); say(out, ...(less ? ["This is what the chain describes: the anomaly. The satellite reads ", ["0.55 °C"], " colder on the 52 shared days."] : [["559"], " daily means from the buoy, ", ["72"], " nights from the satellite, 20 of them while the buoy was silent."])); });
  const out = make("div", box, "say"); out.style.minHeight = "2.8em"; go();
}

// ---- the same chain, as a covariance and as a precision (exact)
function matrices(box, alt) {
  const N = 12, tools = make("div", box, "tools"), memory = slider(tools, "Memory", 1, 60, 1, 10, (v) => `${v} days`); let pick = [6, 3];
  const row = make("div", box, "row keep"), out = make("div", box, "say"); out.style.minHeight = "4.2em";
  const value = (which, i, j) => { const c = chain(N, memory.value); return which ? (i === j ? c.d[i] : Math.abs(i - j) === 1 ? c.e : 0) : SIZE * SIZE * c.rho ** Math.abs(i - j); };
  const draw = (which) => { const cell = make("div", row); make("b", cell, "", which ? "Precision, Λ" : "Covariance, K"); return plot(make("div", cell), alt, (W) => {
    const q = W / N, top = which ? value(1, 5, 5) : value(0, 0, 0); let s = "";
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const v = value(which, i, j); s += `<rect x="${(j * q).toFixed(1)}" y="${(i * q).toFixed(1)}" width="${(q - 1).toFixed(1)}" height="${(q - 1).toFixed(1)}" fill="var(--${v === 0 ? "panel" : v > 0 ? "f1" : "f4"})" opacity="${v === 0 ? 0.7 : (0.12 + 0.88 * Math.min(1, Math.abs(v) / top)).toFixed(2)}"/>`; }
    return [W, s + `<rect x="${pick[1] * q}" y="${pick[0] * q}" width="${q - 1}" height="${q - 1}" fill="none" stroke="var(--ink)" stroke-width="2.5"/>`];
  }); };
  const all = [draw(0), draw(1)];
  const tell = () => { all.forEach((p) => p.redraw()); const [i, j] = pick, v = value(1, i, j); say(out, `Days ${i + 1} and ${j + 1}. Covariance: `, [`${num(value(0, i, j), 4)} °C²`], ". Precision: ", [v ? `${num(v, 1)} per °C²` : "exactly zero"], i === j ? ". The diagonal: how firmly the neighbours hold this day." : v ? ". Neighbours: negative, because they pull each other to the same value." : ". They do vary together, but all of it passes through the days in between."); };
  all.forEach((p) => { p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), q = p.svg.clientWidth / N; pick = [clamp(Math.floor(y / q), 0, N - 1), clamp(Math.floor(x / q), 0, N - 1)]; tell(); }); });
  memory.input.oninput = () => { memory.put(); tell(); }; key(box, [["f1", "positive", "dot"], ["f4", "negative", "dot"], ["panel", "zero", "dot"]]); tell();
}

// ---- who has something to say about day 8 (exact)
function solveDense(A, b) { const n = b.length, M = A.map((r, i) => [...r, b[i]]); for (let k = 0; k < n; k++) { for (let i = k + 1; i < n; i++) { const g = M[i][k] / M[k][k]; for (let j = k; j <= n; j++) M[i][j] -= g * M[k][j]; } } const x = Array(n); for (let i = n - 1; i >= 0; i--) { x[i] = M[i][n]; for (let j = i + 1; j < n; j++) x[i] -= M[i][j] * x[j]; x[i] /= M[i][i]; } return x; }
function neighbours(box, alt) {
  const N = 15, C = 7; let known = new Set([C - 1, C + 1]); const tools = make("div", box, "tools"), memory = slider(tools, "Memory", 2, 60, 1, 30, (v) => `${v} days`);
  const g = spaced(box), set = (list) => { known = new Set(list); draw(); }, days = range(0, N - 1, 1).filter((t) => t !== C);
  button(g, "Yesterday and tomorrow", () => set([C - 1, C + 1])); button(g, "All other days", () => set(days)); button(g, "Only the past", () => set(days.filter((t) => t < C))); button(g, "Three silent days around it", () => set(days.filter((t) => Math.abs(t - C) > 3)));
  const weights = () => { const rho = Math.exp(-1 / memory.value), k = (i, j) => rho ** Math.abs(i - j), B = [...known].sort((a, b) => a - b), w = B.length ? solveDense(B.map((i) => B.map((j) => k(i, j))), B.map((i) => k(i, C))) : []; return { B, w, sd: SIZE * Math.sqrt(Math.max(0, 1 - w.reduce((s, v, i) => s + v * k(B[i], C), 0))) }; };
  const p = plot(make("div", box), alt, (W) => {
    const { B, w } = weights(), q = W / N, base = 150; let s = `<line x1="0" x2="${W}" y1="${base}" y2="${base}" stroke="var(--rule)"/>` + text(0, 11, "weight of each known day in the guess of day 8", "start");
    B.forEach((t, i) => { const h = Math.max(0, w[i]) * 125; if (h > 0.5) s += `<rect x="${t * q + q * 0.2}" y="${base - h}" width="${q * 0.6}" height="${h}" rx="2" fill="var(--f4)"/>`; if (W > 420 || w[i] > 0.01) s += text((t + 0.5) * q, base - h - 6, w[i] > 0.005 ? num(w[i], 2) : "0", "middle", "ink"); });
    for (let t = 0; t < N; t++) { const x = (t + 0.5) * q, on = known.has(t); s += `<circle cx="${x}" cy="${base + 24}" r="${Math.min(11, q * 0.38)}" fill="var(--${t === C ? "f1" : on ? "f4" : "paper"})" stroke="var(--${t === C ? "f1" : on ? "f4" : "muted"})" stroke-width="1.5"/>` + text(x, base + 52, t + 1); }
    return [base + 58, s];
  });
  p.svg.style.cursor = "pointer"; p.svg.addEventListener("click", (e) => { const t = Math.floor(at(p.svg, e)[0] / (p.svg.clientWidth / N)); if (t === C || t < 0 || t >= N) return; known.has(t) ? known.delete(t) : known.add(t); draw(); });
  key(box, [["f1", "the day we ask about", "dot"], ["f4", "a day that we know", "dot"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const { B, w, sd } = weights(), n = w.filter((v) => v > 0.005).length; say(out, [`${B.length}`], ` days are known and `, [`${n}`], ` of them count. Error bar of day 8: `, [deg(sd, 3)], `, from ${deg(SIZE)} without any of them.`); };
  memory.input.oninput = () => { memory.put(); draw(); }; draw();
}

// ---- forty days, two instruments (exact, with the first guesses of the settings)
const FORTY = 40, B40 = range(0, 39, 1).filter((t) => t < 8 || t > 31), S40 = [4, 13, 18, 26, 35];
const forty = (buoy, night, noise = NIGHT) => { const c = chain(FORTY, 30); if (buoy) for (const t of B40) c.d[t] += 1 / BUOY ** 2; if (night) for (const t of S40) c.d[t] += 1 / noise ** 2; return { c, ...sweep(c.d, c.e, c.d.map(() => 0)) }; };
const bars40 = (W, H = 190) => frame(W, H, [1, 40], [0, 0.32], { yticks: [0, 0.1, 0.2, 0.3], digits: 1, xticks: [[1, "1"], [10, "10"], [20, "20"], [30, "30"], [39.4, "40"]], x: "day", y: "error bar (one standard deviation), °C" });
function add(box, alt) {
  const on = toggles(box, [["buoy", "+ buoy", true], ["night", "+ satellite", false]], () => draw()), tools = make("div", box, "tools"), noise = slider(tools, "Noise of the satellite", 0.05, 0.9, 0.05, 0.45, (v) => deg(v)), row = make("div", box, "row"), left = make("div", row), right = make("div", row);
  make("b", left, "", "What is added to Λ"); make("b", right, "", "What it does to the error bars");
  const m = plot(make("div", left), alt, (W) => { const S = Math.min(W, 340), q = S / FORTY; let s = `<rect x="0" y="0" width="${S}" height="${S}" fill="var(--panel)" opacity="0.55"/>`; const put = (i, j, col, o = 1, r = 0) => `<rect x="${(j * q - r).toFixed(1)}" y="${(i * q - r).toFixed(1)}" width="${(q + 2 * r - 0.4).toFixed(1)}" height="${(q + 2 * r - 0.4).toFixed(1)}" fill="var(--${col})" opacity="${o}"/>`;
    for (let t = 0; t < FORTY; t++) { s += put(t, t, "muted", 0.8); if (t) s += put(t, t - 1, "muted", 0.4) + put(t - 1, t, "muted", 0.4); } if (on.buoy) for (const t of B40) s += put(t, t, "f1"); if (on.night) for (const t of S40) s += put(t, t, "f4", 1, on.buoy && B40.includes(t) ? -q / 4 : 1.5); return [S, s]; });
  const p = plot(make("div", right), alt, (W) => { const f = bars40(W, 230), r = forty(on.buoy, on.night, noise.value), xs = range(1, 40, 1).map(f.X); return [230, f.s + line(path(xs, xs.map(() => f.Y(SIZE))), "muted", 1.4, 'stroke-dasharray="5 4"') + fill(area(xs, xs.map(() => f.Y(0)), r.variance.map((v) => f.Y(Math.sqrt(v)))), "f3") + line(path(xs, r.variance.map((v) => f.Y(Math.sqrt(v)))), "f3", 2.4) + (on.buoy ? B40.map((t) => dot(f.X(t + 1), f.Y(0), "f1", 3)).join("") : "") + (on.night ? S40.map((t) => dot(f.X(t + 1), f.Y(0) - (on.buoy && B40.includes(t) ? 8 : 0), "f4", 3.6)).join("") : "")]; });
  key(box, [["muted", "the chain", "dot"], ["f1", "a day with the buoy", "dot"], ["f4", "a night with the satellite", "dot"], ["f3", "error bar"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { m.redraw(); p.redraw(); const r = forty(on.buoy, on.night, noise.value); say(out, "Middle of the silent weeks, day 20: ", [deg(Math.sqrt(r.variance[19]), 2)], ". Each satellite night adds ", [num(1 / noise.value ** 2, 1)], " per °C² to one entry of the diagonal, each buoy day adds ", ["400"], "."); };
  noise.input.oninput = () => { noise.put(); draw(); }; draw();
}
function sweepFigure(box, alt) {
  const r = forty(true, true), N = FORTY, tools = make("div", box, "tools"), done = slider(tools, "Days done", 0, 2 * N, 1, 26, (v) => (v <= N ? `${v} forward` : `40 forward, ${v - N} back`)), quick = r.pivot.map((v) => Math.sqrt(1 / v)), full = r.variance.map(Math.sqrt); let timer = 0;
  button(tools, "Play", () => { clearInterval(timer); if (still()) { done.value = 2 * N; return draw(); } done.value = 0; draw(); timer = setInterval(() => { done.value = done.value + 1; draw(); if (done.value >= 2 * N) clearInterval(timer); }, 70); });
  const p = plot(make("div", box), alt, (W) => { const f = bars40(W, 230), k = Math.min(done.value, N), b = Math.max(0, done.value - N), xs = range(1, N, 1).map(f.X); let s = f.s; if (k > 1) s += line(path(xs.slice(0, k), quick.slice(0, k).map(f.Y)), "f1", 2.2); if (b > 0) s += dot(xs[N - b], f.Y(full[N - b]), "f3", 4.5) + (b > 1 ? line(path(xs.slice(N - b), full.slice(N - b).map(f.Y)), "f3", 2.6) : ""); else if (k) s += dot(xs[k - 1], f.Y(quick[k - 1]), "f1", 4.5); return [230, s + B40.map((t) => dot(xs[t], f.Y(0), "f1", 2.6)).join("") + S40.map((t) => dot(xs[t], f.Y(0) - (B40.includes(t) ? 8 : 0), "f4", 3.4)).join("")]; });
  key(box, [["f1", "forward: the error bar if somebody told us tomorrow"], ["f3", "back: the real error bar"]]); const out = make("div", box, "say"); out.style.minHeight = "2.8em";
  const draw = () => { p.redraw(); const k = done.value, t = k <= N ? Math.max(0, k - 1) : 2 * N - k; say(out, ...(k <= N ? [`Forward, day ${t + 1}: `, [deg(quick[t], 3)], " if tomorrow were known. This is only half of the answer."] : [`Back, day ${t + 1}: `, [deg(full[t], 3)], ` is the real error bar, after adding what we don't know about day ${Math.min(N, t + 2)}.`])); };
  done.input.oninput = () => { clearInterval(timer); done.put(); draw(); }; draw();
}

// ---- invented readings on the real days: FILLER until the experiments are run
const INVENTED = (() => { const z = random(4), rho = Math.exp(-1 / 30); let f = 0.3 * z(); return range(0, 730, 1).map((t) => { if (t) f = rho * f + 0.3 * Math.sqrt(1 - rho * rho) * z(); return { truth: f, buoy: DATA.buoy[t] == null ? null : f + BUOY * z(), night: SAT.has(t) ? f + NIGHT * z() : null }; }); })();
function invented(buoy, night, memory = 30) {
  const N = 731, c = chain(N, memory), b = Array(N).fill(0); let misfit = 0;
  INVENTED.forEach((r, t) => { for (const [on, y, s] of [[buoy, r.buoy, BUOY], [night, r.night, NIGHT]]) if (on && y != null) { c.d[t] += 1 / s ** 2; b[t] += y / s ** 2; misfit += (y / s) ** 2 + Math.log(2 * Math.PI * s * s); } });
  const r = sweep(c.d, c.e, b), pull = r.mean.reduce((s, v, t) => s + v * b[t], 0); return { ...r, volume: 0.5 * (c.logdet - r.logdet), fit: 0.5 * (pull - misfit) };
}
function result(box, alt) {
  filler(box, "Invented readings on the real days. The real figure will show the anomaly at 15° N, 38° W with the fitted settings.");
  let r = null; const T = range(0, 730, 1), p = plot(make("div", box), alt, (W) => { if (!r) return [260, ""]; const f = frame(W, 260, [250, 640], [-1.6, 1.6], { yticks: [-1, 0, 1], xticks: MONTHS.filter(([t]) => t > 250 && t < 640), x: "date", y: "°C from the usual temperature of the day" }), t = T.slice(250, 641), xs = t.map(f.X), sd = t.map((i) => Math.sqrt(r.variance[i])), Y = (v) => f.Y(clamp(v, -1.6, 1.6)); return [260, `<rect x="${f.X(GAP[0])}" y="18" width="${f.X(GAP[1]) - f.X(GAP[0])}" height="${260 - 52}" fill="var(--muted)" opacity="0.13"/>` + f.s + fill(area(xs, t.map((i, n) => Y(r.mean[i] - 2 * sd[n])), t.map((i, n) => Y(r.mean[i] + 2 * sd[n]))), "f3", 0.25) + line(path(xs, t.map((i) => Y(r.mean[i]))), "f3", 2.2) + (r.night ? t.filter((i) => INVENTED[i].night != null).map((i) => dot(f.X(i), Y(INVENTED[i].night), "f4", 3.4)).join("") : "")]; });
  const go = choose(box, [["b", "Buoy"], ["s", "Satellite"], ["bs", "Both"]], "bs", (k) => { r = { ...invented(k.includes("b"), k.includes("s")), night: k.includes("s") }; p.redraw(); say(out, "Error bar in the middle of the gap: ", ["▢▢ °C"], ". Hidden days of the buoy, error: ", ["▢▢ °C"], "."); });
  key(box, [["f3", "the best guess"], ["f3", "two error bars", "band"], ["f4", "satellite, clear nights", "dot"]]); const out = make("div", box, "say"); go();
}
function score(box, alt) {
  filler(box, "Invented readings on the real days. The real figure will show the score of the buoy and the satellite.");
  const tools = make("div", box, "tools"), memory = slider(tools, "Memory", 5, 120, 1, 45, (v) => `${v} days`), M = range(5, 120, 2.5), all = M.map((m) => invented(true, true, m)), top = Math.max(...all.map((r) => r.fit + r.volume));
  const p = plot(make("div", box), alt, (W) => { const f = frame(W, 220, [5, 120], [-160, 10], { yticks: [-150, -100, -50, 0], xticks: [[5, "5"], [30, "30"], [60, "60"], [90, "90"], [118, "120"]], x: "memory, days", y: "score, nats below the best" }), Y = (v) => f.Y(clamp(v, -160, 10)), r = invented(true, true, memory.value), v = r.fit + r.volume - top; return [220, f.s + line(path(M.map(f.X), all.map((a) => Y(a.fit + a.volume - top))), "f3", 2.6) + dot(f.X(memory.value), Y(v), "f1", 5)]; });
  memory.input.oninput = () => { memory.put(); p.redraw(); }; make("div", box, "say", "Best memory: ▢▢ days. Best score: ▢▢ nats.");
}
const FIGURES = { data, matrices, neighbours, add, sweep: sweepFigure, result, score };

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
