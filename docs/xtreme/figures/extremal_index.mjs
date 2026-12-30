// The figures of 'xev_extremal_index.md': written by geobench's reports/xev-valencia-clumps/draw.py.
const DATA = JSON.parse(`{"chain":{"days":730,"seed":155,"start":0.3,"share":0.99},"start":{"rain":0.85,"nights":0.17},"year":{"rain":{"z":[11.4,11.5,11.6,11.7,11.74438,11.8,11.9,12.0,12.1,12.16044,12.2,12.3,12.4,12.45826,12.5,12.6,12.7,12.85607,13.0,13.1,13.27432,13.4,13.5,13.6,13.7,13.8517,13.93126,14.0,14.1,14.2,14.22908,14.3,14.4882,14.5,14.6,14.7,14.8,14.9,15.0,15.1,15.2,15.3,15.4,15.5,15.6,15.7,15.8,15.9,16.0,16.2,16.4,16.5,16.59771,16.6,16.75683,16.8,16.9,17.0,17.1,17.2,17.3,17.4,17.5,17.6,17.7,17.8,18.0,18.17071,18.3,18.4,18.5,18.6,18.8,19.0,19.2,19.3,19.4,19.6,19.7,20.2,20.3,20.4,20.6,20.8,20.9,21.0,21.1,21.4,21.5,21.7,21.98022,22.1,22.23935,22.4,22.7,22.8,23.0,23.13716,23.3,23.5,23.7,23.75541,23.9,24.1,24.4,24.67366,24.8,25.0,25.2,25.3,25.4,25.6,25.6306,25.9,26.08973,26.2,26.5,26.7,26.80798,27.0,27.2,27.54667,27.75246,28.20579,28.4,28.76492,28.94448,29.3,29.8,30.16634,30.46273,30.88459,31.26558,32.0,32.48098,32.76055,33.38022,33.81967,34.29771,34.7,35.63345,36.37585,36.91749,37.4,37.97661,38.4,38.57148,39.0306,39.98459,40.37443,40.65399,41.0,41.71312,43.0,43.77224,44.81082,46.03137,47.11093,47.69049,48.79039,50.59847,51.62918,52.21749,54.14153,56.77148,57.44743,59.42699,61.60656,63.58612,65.3941,66.4,70.97366,72.54372,76.56787,79.53345,92.74306,96.72262,101.40219,110.57071,124.28754,135.05399,154.89552,262.6],"share":[0.02996,0.02974,0.02949,0.02911,0.02911,0.02873,0.02848,0.02798,0.02776,0.02776,0.02757,0.02738,0.027,0.027,0.02675,0.02653,0.02634,0.02625,0.02587,0.02575,0.02565,0.02546,0.02521,0.02502,0.02486,0.02474,0.02458,0.02436,0.0242,0.02383,0.02383,0.02364,0.02354,0.02336,0.02314,0.02301,0.02282,0.02257,0.02235,0.0221,0.02191,0.02169,0.02153,0.02134,0.02119,0.02109,0.02087,0.02078,0.02065,0.0205,0.02009,0.01993,0.01993,0.01971,0.01962,0.01943,0.01927,0.01899,0.01883,0.01864,0.01852,0.01836,0.0182,0.01807,0.01782,0.01773,0.01757,0.01751,0.01726,0.0171,0.01701,0.01688,0.01672,0.01653,0.01635,0.01622,0.01613,0.01578,0.01565,0.01547,0.01537,0.01521,0.01496,0.01484,0.01474,0.01455,0.01443,0.01424,0.01408,0.01399,0.01389,0.01367,0.01358,0.01339,0.01323,0.01311,0.01292,0.01283,0.01264,0.01251,0.01223,0.01223,0.01201,0.01188,0.01169,0.01163,0.01144,0.01122,0.01107,0.01097,0.01084,0.01056,0.01056,0.01037,0.01028,0.01009,0.0099,0.00968,0.00965,0.00946,0.00934,0.00921,0.00905,0.0089,0.00871,0.00861,0.00846,0.00824,0.00805,0.00802,0.00786,0.0077,0.00754,0.00736,0.00726,0.0071,0.00695,0.00679,0.00666,0.00648,0.00635,0.00619,0.00604,0.00588,0.00575,0.00556,0.00544,0.00528,0.00516,0.005,0.00484,0.00465,0.00453,0.00437,0.00424,0.00409,0.00393,0.00377,0.00365,0.00349,0.00333,0.00317,0.00302,0.00289,0.00273,0.00258,0.00242,0.00226,0.00214,0.00198,0.00179,0.00167,0.00151,0.00138,0.00123,0.00107,0.00091,0.00075,0.00063,0.00047,0.00031,0.00016,0.0],"below":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.01136,0.02273,0.02273,0.02273,0.02273,0.02273,0.02273,0.02273,0.02273,0.02273,0.03409,0.03409,0.03409,0.03409,0.03409,0.03409,0.04545,0.04545,0.04545,0.04545,0.04545,0.04545,0.04545,0.04545,0.05682,0.05682,0.05682,0.05682,0.05682,0.05682,0.05682,0.05682,0.05682,0.05682,0.05682,0.06818,0.06818,0.06818,0.06818,0.06818,0.09091,0.09091,0.10227,0.11364,0.11364,0.125,0.13636,0.15909,0.15909,0.17045,0.17045,0.18182,0.19318,0.19318,0.20455,0.21591,0.21591,0.22727,0.22727,0.25,0.26136,0.26136,0.26136,0.28409,0.30682,0.32955,0.36364,0.38636,0.39773,0.42045,0.44318,0.46591,0.48864,0.5,0.5,0.53409,0.55682,0.57955,0.59091,0.63636,0.67045,0.69318,0.73864,0.78409,0.82955,0.88636,0.94318,1.0]},"nights":{"z":[23.2,23.3,23.4,23.5,23.6,23.7,23.8,23.82688,23.9,24.0,24.1,24.2,24.3,24.4,24.43005,24.5,24.6,24.64736,24.7,24.8,24.9,25.0,25.1,25.2,25.3,25.4,25.5,25.56608,25.7,25.8,25.81626,26.0,26.2,26.34982,26.5,26.81661,27.5],"share":[0.0286,0.02747,0.02461,0.02289,0.01971,0.01893,0.01659,0.01659,0.01597,0.01294,0.01235,0.0102,0.00973,0.00845,0.00845,0.00764,0.0068,0.0068,0.00639,0.00518,0.00511,0.00374,0.00356,0.00281,0.0024,0.00181,0.00153,0.00153,0.00125,0.00106,0.00106,0.00075,0.0005,0.00047,0.00025,0.00016,0.0],"below":[0.26136,0.26136,0.29545,0.29545,0.32955,0.32955,0.39773,0.39773,0.40909,0.48864,0.48864,0.54545,0.54545,0.57955,0.57955,0.60227,0.63636,0.63636,0.65909,0.68182,0.68182,0.72727,0.72727,0.73864,0.77273,0.82955,0.82955,0.82955,0.875,0.88636,0.88636,0.92045,0.93182,0.93182,0.94318,0.95455,1.0]}},"lines":{"rain":{"one":{"seen":{"runs 1":0.887,"runs 2":0.846,"runs 3":0.828,"runs 10":0.743,"gaps":0.869},"forget":{"runs 1":0.979,"runs 2":0.958,"runs 3":0.945,"runs 10":0.86,"gaps":0.906}},"month":{"seen":{"runs 1":0.905,"runs 2":0.871,"runs 3":0.865,"runs 10":0.812,"gaps":0.99},"forget":{"runs 1":0.985,"runs 2":0.973,"runs 3":0.966,"runs 10":0.908,"gaps":0.982}},"both":{"seen":{"runs 1":0.921,"runs 2":0.892,"runs 3":0.881,"runs 10":0.831,"gaps":0.911},"forget":{"runs 1":0.987,"runs 2":0.976,"runs 3":0.967,"runs 10":0.906,"gaps":0.995}}},"nights":{"one":{"seen":{"runs 1":0.558,"runs 2":0.462,"runs 3":0.397,"runs 10":0.221,"gaps":0.071},"forget":{"runs 1":0.815,"runs 2":0.678,"runs 3":0.576,"runs 10":0.295,"gaps":0.072}},"month":{"seen":{"runs 1":0.713,"runs 2":0.688,"runs 3":0.662,"runs 10":0.548,"gaps":0.346},"forget":{"runs 1":0.948,"runs 2":0.912,"runs 3":0.882,"runs 10":0.757,"gaps":0.5}},"both":{"seen":{"runs 1":0.843,"runs 2":0.822,"runs 3":0.801,"runs 10":0.721,"gaps":0.702},"forget":{"runs 1":0.978,"runs 2":0.967,"runs 3":0.957,"runs 10":0.903,"gaps":0.993}}}},"heights":{"rain":[{"share":0.95,"line":6.2,"days":1585,"runs 1":0.756,"runs 2":0.692,"runs 3":0.643,"runs 10":0.474,"gaps":0.66},{"share":0.96,"line":8.4,"days":1267,"runs 1":0.781,"runs 2":0.73,"runs 3":0.684,"runs 10":0.524,"gaps":0.682},{"share":0.97,"line":11.4,"days":953,"runs 1":0.81,"runs 2":0.758,"runs 3":0.72,"runs 10":0.562,"gaps":0.698},{"share":0.98,"line":16.5,"days":634,"runs 1":0.834,"runs 2":0.784,"runs 3":0.76,"runs 10":0.65,"gaps":0.762},{"share":0.985,"line":20.6,"days":476,"runs 1":0.855,"runs 2":0.805,"runs 3":0.782,"runs 10":0.685,"gaps":0.806},{"share":0.99,"line":26.489,"days":319,"runs 1":0.887,"runs 2":0.846,"runs 3":0.828,"runs 10":0.743,"gaps":0.869},{"share":0.9925,"line":31.5,"days":238,"runs 1":0.882,"runs 2":0.845,"runs 3":0.832,"runs 10":0.777,"gaps":0.915},{"share":0.995,"line":40.294,"days":160,"runs 1":0.887,"runs 2":0.85,"runs 3":0.85,"runs 10":0.812,"gaps":0.921},{"share":0.9965,"line":48.232,"days":112,"runs 1":0.902,"runs 2":0.875,"runs 3":0.875,"runs 10":0.848,"gaps":0.974},{"share":0.998,"line":64.938,"days":64,"runs 1":0.922,"runs 2":0.906,"runs 3":0.906,"runs 10":0.891,"gaps":0.947}],"nights":[{"share":0.95,"line":22.5,"days":1584,"runs 1":0.345,"runs 2":0.257,"runs 3":0.202,"runs 10":0.085,"gaps":0.108},{"share":0.96,"line":22.8,"days":1256,"runs 1":0.377,"runs 2":0.281,"runs 3":0.232,"runs 10":0.103,"gaps":0.103},{"share":0.97,"line":23.2,"days":917,"runs 1":0.438,"runs 2":0.338,"runs 3":0.273,"runs 10":0.125,"gaps":0.118},{"share":0.98,"line":23.6,"days":632,"runs 1":0.491,"runs 2":0.4,"runs 3":0.334,"runs 10":0.146,"gaps":0.117},{"share":0.985,"line":24.0,"days":415,"runs 1":0.523,"runs 2":0.441,"runs 3":0.364,"runs 10":0.171,"gaps":0.061},{"share":0.99,"line":24.3,"days":312,"runs 1":0.558,"runs 2":0.462,"runs 3":0.397,"runs 10":0.221,"gaps":0.071},{"share":0.9925,"line":24.6,"days":218,"runs 1":0.532,"runs 2":0.445,"runs 3":0.408,"runs 10":0.248,"gaps":0.064},{"share":0.995,"line":25.0,"days":120,"runs 1":0.592,"runs 2":0.508,"runs 3":0.433,"runs 10":0.317,"gaps":0.232},{"share":0.9965,"line":25.2,"days":90,"runs 1":0.656,"runs 2":0.622,"runs 3":0.511,"runs 10":0.367,"gaps":0.29},{"share":0.998,"line":25.4,"days":58,"runs 1":0.655,"runs 2":0.638,"runs 3":0.534,"runs 10":0.362,"gaps":0.226}]},"known":{"1.0":{"plain, runs 1":{"mean":0.989,"spread":[0.978,0.997]},"plain, runs 2":{"mean":0.979,"spread":[0.966,0.991]},"plain, runs 3":{"mean":0.97,"spread":[0.953,0.984]},"plain, runs 10":{"mean":0.904,"spread":[0.879,0.929]},"plain, gaps":{"mean":0.979,"spread":[0.904,1.0]},"season, runs 1":{"mean":0.967,"spread":[0.95,0.984]},"season, runs 2":{"mean":0.935,"spread":[0.91,0.957]},"season, runs 3":{"mean":0.903,"spread":[0.876,0.929]},"season, runs 10":{"mean":0.721,"spread":[0.683,0.761]},"season, gaps":{"mean":0.684,"spread":[0.643,0.723]},"months, runs 1":{"mean":0.988,"spread":[0.979,0.997]},"months, runs 2":{"mean":0.977,"spread":[0.963,0.991]},"months, runs 3":{"mean":0.967,"spread":[0.948,0.982]},"months, runs 10":{"mean":0.901,"spread":[0.872,0.927]},"months, gaps":{"mean":0.98,"spread":[0.919,1.0]}},"0.6":{"plain, runs 1":{"mean":0.596,"spread":[0.553,0.64]},"plain, runs 2":{"mean":0.593,"spread":[0.546,0.637]},"plain, runs 3":{"mean":0.589,"spread":[0.54,0.63]},"plain, runs 10":{"mean":0.564,"spread":[0.522,0.606]},"plain, gaps":{"mean":0.606,"spread":[0.53,0.682]},"season, runs 1":{"mean":0.584,"spread":[0.537,0.63]},"season, runs 2":{"mean":0.572,"spread":[0.528,0.618]},"season, runs 3":{"mean":0.56,"spread":[0.515,0.606]},"season, runs 10":{"mean":0.49,"spread":[0.447,0.531]},"season, gaps":{"mean":0.512,"spread":[0.454,0.565]},"months, runs 1":{"mean":0.612,"spread":[0.565,0.657]},"months, runs 2":{"mean":0.606,"spread":[0.562,0.651]},"months, runs 3":{"mean":0.602,"spread":[0.556,0.648]},"months, runs 10":{"mean":0.577,"spread":[0.535,0.617]},"months, gaps":{"mean":0.622,"spread":[0.541,0.707]}},"0.3":{"plain, runs 1":{"mean":0.302,"spread":[0.258,0.342]},"plain, runs 2":{"mean":0.301,"spread":[0.258,0.342]},"plain, runs 3":{"mean":0.3,"spread":[0.258,0.339]},"plain, runs 10":{"mean":0.294,"spread":[0.252,0.332]},"plain, gaps":{"mean":0.307,"spread":[0.242,0.374]},"season, runs 1":{"mean":0.295,"spread":[0.252,0.335]},"season, runs 2":{"mean":0.292,"spread":[0.251,0.332]},"season, runs 3":{"mean":0.289,"spread":[0.245,0.329]},"season, runs 10":{"mean":0.271,"spread":[0.233,0.307]},"season, gaps":{"mean":0.296,"spread":[0.242,0.353]},"months, runs 1":{"mean":0.336,"spread":[0.292,0.374]},"months, runs 2":{"mean":0.332,"spread":[0.292,0.371]},"months, runs 3":{"mean":0.33,"spread":[0.286,0.371]},"months, runs 10":{"mean":0.321,"spread":[0.279,0.359]},"months, gaps":{"mean":0.337,"spread":[0.27,0.407]}}}}`);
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
const inBox = (id, f, W, H, inside) => `<clipPath id="${id}"><rect x="${f.L}" y="${f.T}" width="${W - f.L - f.R}" height="${H - f.T - f.B}"/></clipPath><g clip-path="url(#${id})">${inside}</g>`;
const upright = (f, H, x, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--${colour})" stroke-width="1.5" ${more}/>`;
const arrows = (svg, move) => { svg.setAttribute("tabindex", "0"); svg.addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); move(d); } }); };
// ---- how much the days above a line clump: a day above the line is f4, a clump f2, θ of a record f4, of a record without weather ink
const KINDS = { rain: ["Rain", "mm", "days"], nights: ["Hot nights", "°C", "nights"] }, two = (v) => num(v, 2), kinds = (box, start, act) => choose(box, Object.entries(KINDS).map(([k, w]) => [k, w[0]]), start, act);
const rowsOf = (above) => { const all = []; let last = -9; above.forEach((on, i) => { if (!on) return; i - last === 1 ? all.at(-1).push(i) : all.push([i]); last = i; }); return all; };
const waysOf = (o) => Object.keys(o), wayName = (w) => (w === "gaps" ? "from the gaps" : w.replace("runs ", "runs, r = "));

// ---- the same days, with more or less memory: X_t = max((1 − θ) X_{t−1}, θ Z_t)
function chain(box, alt) {
  const C = DATA.chain, n = C.days, theta = slider(make("div", box, "tools"), "Extremal index θ", 0.1, 1, 0.05, C.start, two); let seed = C.seed; button(spaced(box), "Draw other days", () => { seed++; go(); });
  const draw = (s) => { let a = (s * 2654435761) >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; }; return Array.from({ length: n + 1 }, () => -1 / Math.log(u())); }, LINE = -1 / Math.log(C.share); let x;
  const p = plot(box, alt, (W) => {
    const H = 280, f = frame(W, H, [0, n], [-0.8, 3.6], { yticks: [], left: 8, xticks: [0, 200, 400, 600].map((v) => [v, String(v)]), x: "day", y: "size, in steps that multiply" }), Y = (v) => f.Y(clamp(Math.log10(v), -0.8, 3.6)); let s = f.s;
    x.forEach((v, i) => { s += `<path d="M${f.X(i).toFixed(1)} ${f.Y(-0.8).toFixed(1)}V${Y(v).toFixed(1)}" stroke="var(--${v > LINE ? "f4" : "muted"})" stroke-width="${v > LINE ? 1.8 : 0.8}" opacity="${v > LINE ? 1 : 0.45}"/>`; });
    rowsOf(x.map((v) => v > LINE)).forEach((c) => { s += `<path d="M${f.X((c[0] + c.at(-1)) / 2).toFixed(1)} 26l-5 -9h10z" fill="var(--f2)"/>`; });
    return [H, s + `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(LINE)}" y2="${Y(LINE)}" stroke="var(--f1)" stroke-width="2"/>`];
  });
  const out = quiet(box); key(box, [["f4", "a day above the line", "dot"], ["f1", "the line"], ["f2", "a clump", "dot"]]);
  const go = () => { theta.put(); const z = draw(seed), t = theta.value; x = []; let last = z[n]; for (let i = 0; i < n; i++) { last = Math.max((1 - t) * last, t * z[i]); x.push(last); } p.redraw(); const above = x.map((v) => v > LINE), many = above.filter(Boolean).length, c = rowsOf(above).length; say(out, [`${many} days`], " above the line in ", [`${c} clump${c === 1 ? "" : "s"}`], `. In the long run it's ${num(n * (1 - C.share))} days in two years, for every θ, and ${num(1 / t)} days in a clump.`); };
  theta.input.oninput = go; go();
}

// ---- how often does a year stay below?
function year(box, alt) {
  let k = "rain", q = 0, f; const one = kinds(box, k, (v) => { k = v; theta.value = DATA.start[k]; q = DATA.year[k].share.findIndex((v) => v <= 1 - DATA.chain.share); go(); }), theta = slider(make("div", box, "tools"), "Extremal index θ", 0.05, 1, 0.01, DATA.start.rain, two), below = (p, t) => 100 * (1 - p) ** (365.25 * t);
  const p = plot(box, alt, (W) => {
    const Y = DATA.year[k], H = 300, rain = k === "rain"; f = frame(W, H, rain ? [15, 180] : [23, 27.6], [0, 100], { left: 44, yticks: [0, 25, 50, 75, 100], xticks: (rain ? [25, 50, 75, 100, 125, 150, 175] : [23, 24, 25, 26, 27]).map((v) => [v, String(v)]), x: rain ? "amount of rain, mm" : "temperature of the night, °C", y: "% of the years that stay below" }); const px = Y.z.map(f.X), steps = Y.z.flatMap((_, i) => (i ? [[px[i], f.Y(100 * Y.below[i - 1])], [px[i], f.Y(100 * Y.below[i])]] : [[px[0], f.Y(100 * Y.below[0])]]));
    return [H, f.s + inBox("yr", f, W, H, line(path(steps.map((s) => s[0]), steps.map((s) => s[1])), "ink", 2) + line(path(px, Y.share.map((s) => f.Y(below(s, 1)))), "f1", 2, 'stroke-dasharray="5 4"') + line(path(px, Y.share.map((s) => f.Y(below(s, theta.value)))), "f4", 2.6)) + upright(f, H, f.X(Y.z[q]), "muted")];
  });
  const out = quiet(box); key(box, [["ink", "in the record"], ["f1", "if every day forgets, θ = 1"], ["f4", "with your θ"]]);
  const go = () => { theta.put(); p.redraw(); const Y = DATA.year[k]; say(out, `Years that stay below ${num(Y.z[q])} ${KINDS[k][1]}: `, [`${num(100 * Y.below[q], 0)} %`], " in the record, ", [`${num(below(Y.share[q], 1), 0)} %`], " if every day forgets, and ", [`${num(below(Y.share[q], theta.value), 0)} %`], " with your θ."); };
  theta.input.oninput = go; hover(p.svg, (x) => { const v = f.back(x); q = DATA.year[k].z.reduce((b, z, i, a) => (Math.abs(z - v) < Math.abs(a[b] - v) ? i : b), 0); go(); }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 0, DATA.year[k].z.length - 1); go(); }); one();
}

// ---- weather, season, climate
function layers(box, alt) {
  const LINES = { one: ["One line for all days", "one line"], month: ["A line for each month", "a line a month"], both: ["Each month of 11 years", "each month of 11 years"] }; let k = "nights", at = 0, l = "one", f; const kind = kinds(box, k, (v) => { k = v; go(); }), which = choose(box, Object.entries(LINES).map(([q, w]) => [q, w[0]]), l, (v) => { l = v; go(); });
  const p = plot(box, alt, (W) => {
    const o = DATA.lines[k][l], names = waysOf(o.seen), B = 36, H = 20 + names.length * B + 34, X = (v) => 104 + v * (W - 104 - 14); let s = ""; f = { B }; for (const v of [0, 0.25, 0.5, 0.75, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="12" y2="${H - 34}" stroke="var(--rule)"/>` + text(X(v), H - 18, String(v)); s += text(X(0.5), H - 2, "θ: 1 is no clumps");
    names.forEach((n, i) => { const y = 20 + i * B + B / 2 - 6; s += text(96, y + 4, wayName(n), "end") + `<line x1="${X(o.seen[n])}" x2="${X(o.forget[n])}" y1="${y}" y2="${y}" stroke="var(--f4)" stroke-width="${i === at ? 6 : 4}" opacity="0.3"/>` + dot(X(o.forget[n]), y, "ink", i === at ? 6 : 4.5) + dot(X(o.seen[n]), y, "f4", i === at ? 7.5 : 6); }); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "the record", "dot"], ["ink", "the same record without its weather", "dot"]]);
  const go = () => { p.redraw(); const o = DATA.lines[k][l], n = waysOf(o.seen)[at]; say(out, `With ${LINES[l][1]}, ${wayName(n)}: θ is `, [two(o.seen[n])], " in the record and ", [two(o.forget[n])], " without the weather."); };
  p.svg.addEventListener("pointermove", (e) => { at = clamp(Math.floor((e.clientY - p.svg.getBoundingClientRect().top - 14) / f.B), 0, waysOf(DATA.lines[k][l].seen).length - 1); go(); }); arrows(p.svg, (d) => { at = clamp(at + d, 0, waysOf(DATA.lines[k][l].seen).length - 1); go(); }); kind(); which();
}

// ---- θ against the height of the line
function heights(box, alt) {
  const COLOURS_ = { "runs 1": "f4", "runs 3": "f2", "runs 10": "f3", gaps: "f1" }; let k = "rain", q = 5, f; const one = kinds(box, k, (v) => { k = v; go(); });
  const p = plot(box, alt, (W) => { const h = DATA.heights[k], X = h.map((_, i) => i), H = 290; f = frame(W, H, [-0.3, h.length - 0.7], [0, 1.04], { yticks: [0, 0.25, 0.5, 0.75, 1], digits: 2, xticks: h.map((o, i) => [i, W < 480 && i % 2 ? "" : num(100 * o.share, 100 * o.share % 1 > 0.01 ? (Math.abs((1000 * o.share) % 1) > 0.01 ? 2 : 1) : 0)]), x: "percentile of the line", y: "θ: 1 is no clumps" }); let s = f.s + upright(f, H, f.X(q)); for (const [w, c] of Object.entries(COLOURS_)) s += line(path(X.map(f.X), h.map((o) => f.Y(o[w]))), c, 2.3) + dot(f.X(q), f.Y(h[q][w]), c, 4.5); return [H, s]; });
  const out = quiet(box); key(box, Object.entries(COLOURS_).map(([w, c]) => [c, wayName(w)]));
  const go = () => { p.redraw(); const o = DATA.heights[k][q]; say(out, `Above ${num(o.line)} ${KINDS[k][1]} (${o.days} ${KINDS[k][2]}): θ is `, [two(o["runs 1"])], ", ", [two(o["runs 3"])], " or ", [two(o["runs 10"])], " by runs, and ", [two(o.gaps)], " from the gaps."); };
  hover(p.svg, (x) => { q = clamp(Math.round(f.back(x)), 0, DATA.heights[k].length - 1); go(); }, () => {}); arrows(p.svg, (d) => { q = clamp(q + d, 0, DATA.heights[k].length - 1); go(); }); one();
}

// ---- can a known θ be found?
function known(box, alt) {
  const HOW = { plain: "No season", season: "With a season", months: "A season, and a line for each month" }, T = Object.keys(DATA.known), C = { "1.0": "f4", 0.6: "f2", 0.3: "f3" }, names = [...new Set(waysOf(DATA.known[T[0]]).map((k) => k.split(", ")[1]))].filter((n) => n !== "runs 2"); let how = "plain", at = 3, f; const one = choose(box, Object.entries(HOW), how, (v) => { how = v; go(); });
  const p = plot(box, alt, (W) => {
    const B = 48, H = 16 + names.length * B + 34, X = (v) => 104 + v * (W - 104 - 14); f = { B }; let s = ""; for (const v of [0, 0.25, 0.5, 0.75, 1]) s += text(X(v), H - 18, String(v)); s += text(X(0.5), H - 2, "estimate of θ");
    for (const t of T) s += `<line x1="${X(+t)}" x2="${X(+t)}" y1="8" y2="${H - 34}" stroke="var(--${C[t]})" stroke-width="1.5" stroke-dasharray="4 3"/>`;
    names.forEach((n, i) => { const y0 = 16 + i * B + 8; s += text(96, y0 + 16, wayName(n), "end"); T.forEach((t, j) => { const o = DATA.known[t][`${how}, ${n}`], y = y0 + 12 * j; s += `<line x1="${X(o.spread[0])}" x2="${X(o.spread[1])}" y1="${y}" y2="${y}" stroke="var(--${C[t]})" stroke-width="${i === at ? 6 : 4}" stroke-linecap="round" opacity="0.4"/>` + dot(X(o.mean), y, C[t], 4.5); }); }); return [H, s];
  });
  const out = quiet(box); key(box, T.map((t) => [C[t], `θ is ${+t}`]));
  const go = () => { p.redraw(); say(out, `${wayName(names[at])}, on average: `, ...T.flatMap((t, j) => [[two(DATA.known[t][`${how}, ${names[at]}`].mean)], ` where θ is ${+t}${j < T.length - 1 ? ", " : "."}`])); };
  p.svg.addEventListener("pointermove", (e) => { at = clamp(Math.floor((e.clientY - p.svg.getBoundingClientRect().top - 16) / f.B), 0, names.length - 1); go(); }); arrows(p.svg, (d) => { at = clamp(at + d, 0, names.length - 1); go(); }); one();
}

const FIGURES = { chain, year, layers, heights, known };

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
