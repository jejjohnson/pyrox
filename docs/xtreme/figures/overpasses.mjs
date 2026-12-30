// The figures of 'xev_overpasses.md': written by geobench's reports/xev-permian-looks/draw.py.
const DATA = JSON.parse(`{"lengths":[0.04,0.0439,0.0481,0.0528,0.0579,0.0635,0.0697,0.0765,0.0839,0.092,0.1009,0.1107,0.1215,0.1333,0.1462,0.1604,0.1759,0.193,0.2117,0.2322,0.2548,0.2795,0.3066,0.3363,0.3689,0.4047,0.444,0.487,0.5343,0.5861,0.6429,0.7053,0.7737,0.8488,0.9311,1.0214,1.1205,1.2291,1.3483,1.4791,1.6226,1.78,1.9526,2.142,2.3498,2.5777,2.8277,3.1019,3.4028,3.7329,4.0949,4.4921,4.9278,5.4057,5.9301,6.5052,7.1362,7.8283,8.5876,9.4206,10.3343,11.3367,12.4362,13.6424,14.9657,16.4172,18.0096,19.7564,21.6726,23.7747,26.0806,28.6103,31.3852,34.4294,37.7688,41.4321,45.4507,49.859,54.695,60.0],"coverage":{"sentinel2":[0.0057,0.00626,0.00686,0.00753,0.00826,0.00906,0.00994,0.0109,0.01196,0.01312,0.01439,0.01579,0.01732,0.019,0.02084,0.02286,0.02508,0.02751,0.03018,0.03311,0.03632,0.03985,0.04371,0.04795,0.0526,0.0577,0.0633,0.06944,0.07617,0.08356,0.09167,0.10056,0.11031,0.12101,0.13275,0.14562,0.15975,0.17524,0.19224,0.21089,0.23134,0.25378,0.27839,0.30539,0.33502,0.36751,0.40315,0.44226,0.48515,0.53221,0.58383,0.64046,0.70206,0.72656,0.74517,0.76558,0.78797,0.81253,0.83948,0.86903,0.89355,0.9054,0.91841,0.93267,0.94832,0.95715,0.96661,0.97698,0.98112,0.98451,0.98704,0.98835,0.9891,0.98917,0.9892,0.98922,0.98922,0.98922,0.98922,0.98922],"both":[0.00913,0.01002,0.01099,0.01206,0.01323,0.01451,0.01592,0.01746,0.01916,0.02101,0.02305,0.02529,0.02774,0.03043,0.03338,0.03662,0.04017,0.04407,0.04834,0.05303,0.05818,0.06382,0.07001,0.0768,0.08425,0.09242,0.10138,0.11122,0.122,0.13384,0.14682,0.16106,0.17668,0.19381,0.21261,0.23245,0.25137,0.27214,0.29491,0.3199,0.34731,0.37738,0.41036,0.44307,0.47772,0.51574,0.55743,0.60001,0.6409,0.68575,0.73174,0.77237,0.81643,0.84092,0.86324,0.88562,0.90865,0.9289,0.94392,0.95772,0.96926,0.97572,0.98238,0.98803,0.99302,0.99527,0.99662,0.9978,0.99845,0.99892,0.99907,0.99918,0.99922,0.99922,0.99922,0.99922,0.99922,0.99922,0.99922,0.99922]},"no_clouds":{"sentinel2":[0.00787,0.00863,0.00947,0.01039,0.0114,0.0125,0.01371,0.01504,0.0165,0.0181,0.01986,0.02178,0.0239,0.02622,0.02876,0.03155,0.03461,0.03796,0.04165,0.04569,0.05012,0.05498,0.06031,0.06616,0.07258,0.07962,0.08734,0.09581,0.1051,0.1153,0.12648,0.13875,0.15221,0.16697,0.18316,0.20093,0.22042,0.2418,0.26525,0.29097,0.3192,0.35016,0.38412,0.42138,0.46225,0.50708,0.55626,0.61022,0.6694,0.73433,0.80556,0.88369,0.96889,0.98401,0.98544,0.98701,0.98873,0.99062,0.9927,0.99498,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656,0.99656],"both":[0.01191,0.01307,0.01434,0.01573,0.01725,0.01892,0.02076,0.02277,0.02498,0.02741,0.03006,0.03298,0.03618,0.03969,0.04354,0.04776,0.05239,0.05747,0.06305,0.06916,0.07587,0.08323,0.0913,0.10016,0.10987,0.12053,0.13222,0.14505,0.15911,0.17455,0.19148,0.21005,0.23042,0.25277,0.27729,0.30306,0.3277,0.35472,0.38436,0.41687,0.45254,0.49167,0.5346,0.57471,0.61614,0.6616,0.71147,0.76116,0.80637,0.85596,0.9057,0.94585,0.98939,0.9976,0.99903,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925,0.99925]},"made":{"counted":[0.04918,0.06831,0.0929],"corrected":[0.34494,0.47909,0.65156],"years":200,"rate":0.5,"length":1.0},"left":[{"every":0.0,"looks":3048,"sources":497,"per_look":0.4258530183727034,"runs":1.221327967806841,"duty":[[0.64105,0.78692,0.94981],[0.0859,0.12762,0.19414]],"hours":[[206.96325,618.14899,1186.01811],[0.2315,3.09718,6.40683]],"guessed":[{"guess":3.0,"on":[0.8451076681054746,0.13482782829162152],"hours":[565.1132776011325,3.2343392176510615],"loglik":-2940.3138720030724},{"guess":24.0,"on":[0.8378625258789206,0.1359156438292634],"hours":[610.3716548273643,3.287836060636403],"loglik":-2940.319515931638},{"guess":192.0,"on":[0.8296501643450206,0.13735979708700474],"hours":[664.099918259394,3.349725083755031],"loglik":-2940.399646596641}]},{"every":0.5,"looks":1508,"sources":439,"per_look":0.5,"runs":1.1184510250569477,"duty":[[0.39561,0.5669,0.90763],[0.08681,0.15507,0.21328]],"hours":[[225.75072,1050.87017,1741.68691],[14.09284,23.65239,32.70072]],"guessed":[{"guess":3.0,"on":[0.8411144945958406,0.1344947745477103],"hours":[440.962869742933,25.312020964476282],"loglik":-1665.2217997945345},{"guess":24.0,"on":[0.7084270319509032,0.15712826394389115],"hours":[1015.2746349445356,24.204754610431323],"loglik":-1665.3982802496635},{"guess":192.0,"on":[0.4906714669569794,0.16817457192626706],"hours":[1444.8702769797333,25.7840622862169],"loglik":-1665.331798631276}]},{"every":4.0,"looks":970,"sources":379,"per_look":0.5773195876288659,"runs":1.087071240105541,"duty":[[0.25519,0.42795,0.65705],[0.10492,0.16776,0.24304]],"hours":[[547.89838,854.96405,1453.14278],[17.93493,20.27343,91.24988]],"guessed":[{"guess":3.0,"on":[0.47010108670849776,0.16438938339042003],"hours":[825.8406431691609,3.5902856058007284],"loglik":-1123.0784023468307},{"guess":24.0,"on":[0.4125799705060679,0.16804773543343335],"hours":[887.7192677351127,20.4227081331781],"loglik":-1122.9478747539913},{"guess":192.0,"on":[0.3681373643952824,0.16857504482933297],"hours":[984.9304314292226,39.62282854970143],"loglik":-1123.0328730513422}]}],"flights":{"sentinel2":{"days":[4.74,9.74,19.739,24.74,29.74,34.74,39.74,44.74,49.74,54.74,59.74,64.74,69.74,74.74,79.74,84.74,89.74,94.74,99.74,104.74,109.74,114.74,119.74,124.74,129.74,134.74,139.74,144.74,149.74,154.74,159.74,164.74,169.74,174.74,179.74,184.74,189.74,194.74,199.74,204.74,209.74,214.74,219.74,224.74,229.74,234.74,239.74,244.74,249.74,254.74,259.74,264.74,269.74,274.74,279.74,284.74,289.74,294.74,299.74,304.74,309.74,314.74,319.74,324.74,329.74,334.74,339.74,344.74,349.74,354.74,359.74,364.74],"cloud":[0.0,0.0,0.998,0.823,0.065,0.0,1.0,0.012,0.0,0.0,0.416,0.07,0.445,1.0,0.988,0.258,0.996,0.0,0.623,0.287,0.999,0.452,0.0,0.442,0.0,0.004,0.0,0.115,0.571,0.404,0.974,0.0,0.0,0.0,0.261,0.047,0.875,0.011,0.804,0.212,0.001,0.326,0.0,0.005,0.05,0.046,0.19,0.948,0.041,0.0,0.003,0.156,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.959,0.499,0.436,0.702,0.455,0.0,0.487,0.361],"mean_cloud":0.27524583333333336,"gap":5.0,"longest":9.999305555555553,"blind":30.0},"both":{"days":[4.74,5.727,9.74,13.727,19.739,21.727,24.74,29.727,34.74,37.727,39.74,44.74,45.727,49.74,53.727,54.74,59.74,61.727,64.74,69.727,74.74,77.727,79.74,84.74,85.727,89.74,93.726,94.74,99.74,101.727,104.74,109.726,114.74,117.726,119.74,124.74,125.726,129.74,133.726,134.74,139.74,141.726,144.74,149.726,154.74,157.726,159.74,164.74,165.726,169.74,173.726,174.74,179.74,181.726,184.74,189.726,194.74,197.726,199.74,204.74,205.726,209.74,213.726,214.74,219.74,221.726,224.74,229.726,234.74,237.727,239.74,244.74,245.727,249.74,253.727,254.74,259.74,261.727,264.74,269.74,274.74,277.727,279.74,284.74,285.727,289.74,293.727,294.74,299.74,301.727,304.74,309.74,314.74,317.727,319.74,324.74,325.727,329.74,333.727,334.74,339.74,341.727,344.74,349.727,354.74,357.727,359.74,364.74,365.727],"cloud":[0.0,0.049,0.0,0.151,0.998,0.032,0.823,0.038,0.0,0.84,1.0,0.012,0.326,0.0,0.028,0.0,0.416,0.599,0.07,0.2,1.0,0.688,0.988,0.258,0.405,0.996,0.0,0.0,0.623,0.0,0.287,0.969,0.452,0.37,0.0,0.442,0.568,0.0,0.0,0.004,0.0,0.618,0.115,0.513,0.404,0.001,0.974,0.0,0.0,0.0,0.025,0.0,0.261,0.053,0.047,0.837,0.011,0.001,0.804,0.212,0.024,0.001,0.0,0.326,0.0,0.006,0.005,0.014,0.046,0.0,0.19,0.948,0.352,0.041,0.0,0.0,0.003,0.008,0.156,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.198,0.0,0.0,0.002,0.0,0.0,0.0,0.001,0.0,0.0,0.0,0.959,0.014,0.499,0.436,0.851,0.702,0.174,0.0,0.105,0.487,0.361,0.003],"mean_cloud":0.23324128440366973,"gap":3.5,"longest":6.011805555555554,"blind":16.0}}}`);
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
// ---- what the figures of the chapter share: rates, winds, bars with a range
const pct = (v, d = 0) => `${num(100 * v, d)} %`, dashed = 'stroke-dasharray="4 4"', rows = (f, W, ticks) => ticks.map(([v, w]) => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v).toFixed(1)}" y2="${f.Y(v).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, w, "end")).join("");
const lg = Math.log10, ln = Math.log, windy = (v) => `${num(v, 1)} m/s`, PERCENT = [[0, "0"], [0.25, "25 %"], [0.5, "50 %"], [0.75, "75 %"], [1, "100 %"]];
const phi = (z) => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989422804 * Math.exp((-z * z) / 2), p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
const span = (x, lo, hi, colour, w = 2) => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${lo.toFixed(1)}" y2="${hi.toFixed(1)}" stroke="var(--${colour})" stroke-width="${w}"/>`, across = (lo, hi, y, colour, w = 2) => `<line x1="${lo.toFixed(1)}" x2="${hi.toFixed(1)}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--${colour})" stroke-width="${w}"/>`;
const seenAt = (x, y, seen, r = 4.2, colour = "f4") => (seen ? dot(x, y, colour, r) : `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r - 0.8}" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.6"/>`);
const uniform = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const label = (x, y, s) => text(x, y, s, "start", "ink").replace("<text", '<text style="paint-order: stroke; stroke: var(--paper); stroke-width: 5px"');
const chanceOn = (duty, memory, lag, from = 1) => duty + (from - duty) * Math.exp(-lag / memory), hoursOf = (h) => (h < 48 ? `${num(h, h < 10 ? 1 : 0)} hours` : `${num(h / 24, h < 240 ? 1 : 0)} days`);
const GAPS = ["< 1 h", "1–12 h", "½–1½ d", "1½–2½ d", "2½–5 d", "> 5 d"];
// how often the next look sees a source, by the time since the look before: the record and the models
function byGap(box, alt, record, models, words) {   // record [after empty, after a sighting][gap], models {key: [words, colour, values[gap][before][3]]}
  const names = Object.keys(models); let which = names[0], after = 1, show = false, spot = null, f;
  const one = names.length > 1 ? choose(box, names.map((k) => [k, models[k][0]]), which, (k) => { which = k; if (show) go(); }) : () => {}, two = choose(box, [[1, "After a sighting"], [0, "After an empty look"]], after, (k) => { after = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 290; f = frame(W, H, [-0.5, 5.5], [0, 1], { yticks: [], left: 46, top: 28, xticks: GAPS.map((g, i) => [i, g]), x: "time since the look before", y: "share of the next looks that see the source" }); const c = models[which][1], w = Math.min(34, (f.X(1) - f.X(0)) * 0.6);
    return [H, f.s + rows(f, W, PERCENT) + models[which][2].map((v, i) => { const [a, b, d] = v[after], x = f.X(i); return `<rect x="${(x - w / 2).toFixed(1)}" width="${w}" y="${f.Y(d).toFixed(1)}" height="${(f.Y(a) - f.Y(d)).toFixed(1)}" fill="var(--${c})" opacity="0.28"/>` + across(x - w / 2, x + w / 2, f.Y(b), c, 2.4); }).join("") + record[after].map((v, i) => dot(f.X(i), f.Y(v), i === spot ? "f1" : "ink", 5)).join("")];
  });
  key(box, [["ink", "the record", "dot"], ["f4", words, "band"]]); const out = quiet(box), go = () => { p.redraw(); const i = spot ?? 5, m = models[which][2][i][after]; say(out, `${GAPS[i]}: the record says `, [pct(record[after][i])], `, the model ${pct(m[1])} (${pct(m[0])} to ${pct(m[2])}).`); };
  hover(p.svg, (x) => { spot = clamp(Math.round(f.back(x)), 0, 5); go(); }, () => { spot = null; go(); }); show = true; one(); two();
}

// ---- a year of flights: Sentinel-2 f4, both satellites f3, a clear sky full, a cloudy one hollow
const WHO = [["sentinel2", "Sentinel-2"], ["both", "With Landsat"]], MONTHS = [[0, "Jan"], [91, "Apr"], [182, "Jul"], [274, "Oct"]], lasts = (d) => (d < 1 ? `${num(24 * d, 24 * d < 10 ? 1 : 0)} hours` : `${num(d, d < 10 ? 1 : 0)} days`);
const kept = (F, t, d) => { let miss = 1; F.days.forEach((x, i) => { if (x >= t && x <= t + d) miss *= F.cloud[i]; }); return 1 - miss; };

// ---- the chance that an event is seen, by the day on which it starts
function year(box, alt) {
  let who = "sentinel2", show = false; const pick = choose(box, WHO, who, (k) => { who = k; if (show) go(); }), tools = make("div", box, "tools"), long = slider(tools, "The event lasts", lg(0.1), lg(30), 0.01, lg(3), (v) => lasts(10 ** v)), ts = range(0, 366, 0.25); let ys;
  const p = plot(box, alt, (W) => {
    const F = DATA.flights[who], H = 300, f = frame(W, H, [0, 366], [-0.3, 1], { yticks: [], left: 46, top: 28, xticks: MONTHS, x: "2024, the day on which the event starts", y: "chance that a flight sees it" }), px = ts.map(f.X); ys = ts.map((t) => kept(F, t, 10 ** long.value));
    return [H, f.s + rows(f, W, PERCENT) + fill(area(px, ys.map(() => f.Y(0)), ys.map(f.Y)), "f4", 0.55) + F.days.map((d, i) => `<line x1="${f.X(d).toFixed(1)}" x2="${f.X(d).toFixed(1)}" y1="${f.Y(-0.24).toFixed(1)}" y2="${f.Y(-0.08).toFixed(1)}" stroke="var(--ink)" stroke-width="2" opacity="${(0.12 + 0.88 * (1 - F.cloud[i])).toFixed(2)}"/>`).join("")];
  });
  key(box, [["ink", "a flight: the paler, the cloudier"], ["f4", "chance that the event is seen", "band"]]); const out = quiet(box), go = () => { long.put(); p.redraw(); say(out, `Events of ${lasts(10 ** long.value)} are seen in `, [pct(ys.reduce((a, b) => a + b, 0) / ys.length)], ` of the cases. ${count(DATA.flights[who].days.length)} flights, ${pct(DATA.flights[who].mean_cloud)} of the sky in cloud on average.`); }; long.input.oninput = go; show = true; pick();
}

// ---- the share seen, by how long the event lasts
function lengths(box, alt) {
  let spot = null, f; const L = DATA.lengths.map(lg), of = (k, x) => { let i = 0; while (i < L.length - 2 && L[i + 1] < x) i++; const w = clamp((x - L[i]) / (L[i + 1] - L[i]), 0, 1), v = DATA.coverage[k]; return v[i] * (1 - w) + v[i + 1] * w; };
  const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [L[0], L[L.length - 1]], [0, 1], { yticks: [], left: 46, top: 28, xticks: [[lg(1 / 24), "1 h"], [lg(0.25), "6 h"], [0, "1 day"], [lg(5), "5"], [lg(28), "28"]], x: "how long the event lasts", y: "share of the events that are seen" }); const px = L.map(f.X); let s = f.s + rows(f, W, PERCENT) + line(path(px, DATA.no_clouds.sentinel2.map(f.Y)), "f4", 1.4, dashed) + line(path(px, DATA.coverage.both.map(f.Y)), "f3", 2.4) + line(path(px, DATA.coverage.sentinel2.map(f.Y)), "f4", 2.4);
    if (spot !== null) s += `<line x1="${f.X(spot)}" x2="${f.X(spot)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>` + dot(f.X(spot), f.Y(of("sentinel2", spot)), "f4", 5) + dot(f.X(spot), f.Y(of("both", spot)), "f3", 5); return [H, s];
  });
  key(box, [["f4", "Sentinel-2"], ["f4", "without any cloud (dashed)"], ["f3", "with Landsat"]]); const out = quiet(box), go = () => { p.redraw(); const x = spot ?? 0; say(out, `An event of ${lasts(10 ** x)}: Sentinel-2 sees `, [pct(of("sentinel2", x))], ", with Landsat ", [pct(of("both", x))], "."); }; hover(p.svg, (x) => { spot = clamp(f.back(x), L[0], L[L.length - 1]); go(); }, () => { spot = null; go(); }); go();
}

// ---- a made year, counted and corrected
function corrected(box, alt) {
  const p = plot(box, alt, (W) => { const D = DATA.made, H = 170, f = frame(W, H, [0, 0.8], [1.6, -0.7], { yticks: [], left: 12, xticks: [0, 0.2, 0.4, 0.6, 0.8].map((v) => [v, num(v, 1)]), x: "events a day", y: " " }); let s = f.s + `<line x1="${f.X(D.rate)}" x2="${f.X(D.rate)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" ${dashed}/>`; [["events counted, divided by the days", D.counted, "f1"], ["corrected with the schedule and the clouds", D.corrected, "f4"]].forEach(([w, v, c], i) => { const y = f.Y(i) + 8; s += label(14, y - 12, w) + across(f.X(v[0]), f.X(v[2]), y, c, 3) + dot(f.X(v[1]), y, c, 5.5); }); return [H, s]; });
  say(quiet(box), "The truth is ", [`${num(DATA.made.rate, 1)} a day`], ` (dashed). Counting gives ${num(DATA.made.counted[1], 2)}, the corrected rate `, [num(DATA.made.corrected[1], 2)], ".");
}

// ---- the same sources with fewer looks
function fewer(box, alt) {
  let what = "hours", show = false; const pick = choose(box, [["hours", "How long a spell lasts"], ["duty", "Share of the time on"]], what, (k) => { what = k; if (show) go(); }), NAMES = DATA.left.map((q) => (q.every ? `one in ${q.every === 0.5 ? "half a day" : `${q.every} days`}` : "every look"));
  const p = plot(box, alt, (W) => { const long = what === "hours", H = 300, f = frame(W, H, [-0.5, 2.5], long ? [lg(0.15), lg(3000)] : [0, 1], { yticks: [], left: 52, xticks: NAMES.map((n, i) => [i, n]), x: "looks that are kept", y: long ? "a spell lasts" : "share of the time on" }); let s = f.s + rows(f, W, long ? [[0, "1 h"], [lg(24), "1 day"], [lg(240), "10 days"], [lg(2400), "100"]] : PERCENT); DATA.left.forEach((q, i) => [["f4", 0, -9], ["f1", 1, 9]].forEach(([c, k, off]) => { const v = q[what][k].map((a) => f.Y(long ? lg(Math.max(a, 0.15)) : a)), x = f.X(i) + off; s += span(x, v[0], v[2], c, 3) + dot(x, v[1], c, 5.5); })); return [H, s]; });
  key(box, [["f4", "the steady kind", "dot"], ["f1", "the flickering kind", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const v = DATA.left.map((q) => q[what][1]); what === "hours" ? say(out, "The spells of the flickering kind last ", [hoursOf(v[0][1])], " with every look, and ", [hoursOf(v[2][1])], ` when the looks are ${DATA.left[2].every} days apart or more.`) : say(out, "The share of the time on of the flickering kind goes from ", [pct(v[0][1])], " to ", [pct(v[2][1])], "."); }; show = true; pick();
}

const FIGURES = { year, lengths, corrected, fewer };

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
