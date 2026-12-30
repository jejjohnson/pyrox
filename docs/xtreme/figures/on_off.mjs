// The figures of 'xev_on_off.md': written by geobench's reports/xev-permian-looks/draw.py.
const DATA = JSON.parse(`{"shown":[{"days":[0.0499,0.056,0.1527,0.1582,6.0932,14.0265,14.0327,14.1267,14.1323,17.1064,17.1128],"seen":[1,1,1,1,1,1,1,0,1,1,1],"curve":[[0.0499,1.0],[0.0508,0.9999],[0.0517,0.9998],[0.0525,0.9997],[0.0534,0.9996],[0.0542,0.9995],[0.0551,0.9995],[0.056,0.9994],[0.056,1.0],[0.0698,0.9985],[0.0836,0.9971],[0.0974,0.9956],[0.1112,0.9942],[0.125,0.9927],[0.1388,0.9913],[0.1527,0.9899],[0.1527,1.0],[0.1535,0.9999],[0.1543,0.9998],[0.1551,0.9997],[0.1558,0.9997],[0.1566,0.9996],[0.1574,0.9995],[0.1582,0.9994],[0.1582,1.0],[1.0061,0.917],[1.8539,0.846],[2.7018,0.7852],[3.5496,0.7332],[4.3975,0.6888],[5.2454,0.6507],[6.0932,0.6181],[6.0932,1.0],[7.2265,0.8919],[8.3599,0.8041],[9.4932,0.7328],[10.6265,0.6749],[11.7599,0.6279],[12.8932,0.5897],[14.0265,0.5587],[14.0265,1.0],[14.0274,0.9999],[14.0283,0.9998],[14.0292,0.9997],[14.03,0.9996],[14.0309,0.9995],[14.0318,0.9994],[14.0327,0.9994],[14.0327,1.0],[14.0461,0.9986],[14.0595,0.9972],[14.073,0.9958],[14.0864,0.9943],[14.0998,0.9929],[14.1133,0.9915],[14.1267,0.9901],[14.1267,0.9725],[14.1275,0.9724],[14.1283,0.9724],[14.1291,0.9723],[14.1299,0.9722],[14.1307,0.9721],[14.1315,0.972],[14.1323,0.972],[14.1323,1.0],[14.5572,0.9568],[14.9821,0.9168],[15.4069,0.8799],[15.8318,0.8457],[16.2567,0.8141],[16.6815,0.7849],[17.1064,0.7578],[17.1064,1.0],[17.1073,0.9999],[17.1082,0.9998],[17.1091,0.9997],[17.1101,0.9996],[17.111,0.9995],[17.1119,0.9994],[17.1128,0.9993],[17.1128,1.0],[17.5414,0.9564],[17.97,0.9162],[18.3985,0.879],[18.8271,0.8446],[19.2557,0.8128],[19.6842,0.7834],[20.1128,0.7562]]},{"days":[1.0336,1.0394,1.1315,1.1382,7.9846,13.0258,13.0318,13.1023,15.0232,15.0744,15.081,17.0212],"seen":[1,1,1,1,0,0,0,0,1,0,1,0],"curve":[[1.0336,1.0],[1.0344,0.9999],[1.0352,0.9998],[1.0361,0.9997],[1.0369,0.9996],[1.0377,0.9996],[1.0386,0.9995],[1.0394,0.9994],[1.0394,1.0],[1.0526,0.9986],[1.0657,0.9972],[1.0789,0.9958],[1.0921,0.9945],[1.1052,0.9931],[1.1184,0.9917],[1.1315,0.9903],[1.1315,1.0],[1.1325,0.9999],[1.1334,0.9998],[1.1344,0.9997],[1.1353,0.9996],[1.1363,0.9995],[1.1372,0.9994],[1.1382,0.9993],[1.1382,1.0],[2.1163,0.9054],[3.0943,0.8263],[4.0724,0.7603],[5.0504,0.7051],[6.0285,0.659],[7.0066,0.6205],[7.9846,0.5883],[7.9846,0.4335],[8.7048,0.4324],[9.4249,0.4315],[10.1451,0.4307],[10.8653,0.43],[11.5854,0.4293],[12.3056,0.4288],[13.0258,0.4283],[13.0258,0.183],[13.0266,0.1831],[13.0275,0.1831],[13.0283,0.1832],[13.0292,0.1832],[13.0301,0.1832],[13.0309,0.1833],[13.0318,0.1833],[13.0318,0.0763],[13.0419,0.077],[13.0519,0.0776],[13.062,0.0783],[13.0721,0.0789],[13.0822,0.0795],[13.0923,0.0802],[13.1023,0.0808],[13.1023,0.0325],[13.3768,0.0518],[13.6512,0.0702],[13.9256,0.0876],[14.2,0.1042],[14.4744,0.12],[14.7488,0.135],[15.0232,0.1492],[15.0232,1.0],[15.0305,0.9992],[15.0378,0.9985],[15.0451,0.9977],[15.0525,0.9969],[15.0598,0.9962],[15.0671,0.9954],[15.0744,0.9946],[15.0744,0.986],[15.0753,0.9859],[15.0763,0.9858],[15.0772,0.9857],[15.0781,0.9856],[15.0791,0.9855],[15.08,0.9854],[15.081,0.9853],[15.081,1.0],[15.3581,0.9714],[15.6353,0.9443],[15.9125,0.9185],[16.1896,0.894],[16.4668,0.8707],[16.744,0.8485],[17.0212,0.8275],[17.0212,0.595],[17.4497,0.5821],[17.8783,0.5702],[18.3069,0.5592],[18.7354,0.549],[19.164,0.5396],[19.5926,0.5309],[20.0212,0.5229]]},{"days":[0.0369,0.0432,0.1405,0.1462,6.0646,14.0137,14.02,14.1146,14.1205,17.1184,17.1244],"seen":[1,0,0,0,0,0,0,0,0,0,0],"curve":[[0.0369,1.0],[0.0378,0.9999],[0.0387,0.9998],[0.0396,0.9997],[0.0405,0.9996],[0.0414,0.9995],[0.0423,0.9994],[0.0432,0.9993],[0.0432,0.9976],[0.0571,0.9961],[0.071,0.9946],[0.0849,0.9932],[0.0988,0.9917],[0.1127,0.9903],[0.1266,0.9888],[0.1405,0.9874],[0.1405,0.9671],[0.1413,0.9671],[0.1421,0.967],[0.143,0.9669],[0.1438,0.9668],[0.1446,0.9667],[0.1454,0.9666],[0.1462,0.9666],[0.1462,0.9151],[0.9917,0.8445],[1.8372,0.7841],[2.6827,0.7324],[3.5282,0.6882],[4.3736,0.6503],[5.2191,0.6178],[6.0646,0.5901],[6.0646,0.4803],[7.2002,0.4698],[8.3358,0.4614],[9.4714,0.4545],[10.607,0.4489],[11.7426,0.4444],[12.8781,0.4407],[14.0137,0.4377],[14.0137,0.261],[14.0146,0.2611],[14.0155,0.2611],[14.0164,0.2611],[14.0173,0.2612],[14.0182,0.2612],[14.0191,0.2612],[14.02,0.2612],[14.02,0.1642],[14.0335,0.1648],[14.047,0.1655],[14.0605,0.1661],[14.0741,0.1667],[14.0876,0.1674],[14.1011,0.168],[14.1146,0.1687],[14.1146,0.1036],[14.1154,0.1037],[14.1163,0.1037],[14.1171,0.1038],[14.118,0.1038],[14.1188,0.1039],[14.1197,0.1039],[14.1205,0.104],[14.1205,0.0626],[14.5488,0.09],[14.977,0.1154],[15.4053,0.1388],[15.8336,0.1604],[16.2618,0.1805],[16.6901,0.199],[17.1184,0.2161],[17.1184,0.1091],[17.1192,0.1091],[17.1201,0.1092],[17.121,0.1092],[17.1218,0.1093],[17.1227,0.1093],[17.1235,0.1094],[17.1244,0.1094],[17.1244,0.0635],[17.553,0.0908],[17.9816,0.1161],[18.4101,0.1395],[18.8387,0.1611],[19.2673,0.1811],[19.6958,0.1996],[20.1244,0.2166]]}],"fit":{"on":0.41988,"spell":9.59358,"pause":13.08435},"counted":{"record":[[0.4258530183727034],[0.62615,0.65721,0.6929],[0.33865,0.41988,0.48222]],"made":[[0.40427,0.42011,0.44042],[0.64976,0.67074,0.6897],[0.35953,0.42351,0.47532]]},"truth":0.4248773926360642,"again":[[0.16052060737527116,0.189873417721519,0.3764705882352941,0.24705882352941178,0.3076923076923077,0.27],[0.7581699346405228,0.7510548523206751,0.6612903225806451,0.5833333333333334,0.5180722891566265,0.5769230769230769]],"model":[[[0.17555,0.2043,0.24626],[0.65604,0.70709,0.75154]],[[0.16981,0.20238,0.23683],[0.65084,0.70293,0.75005]],[[0.33314,0.41342,0.4828],[0.55092,0.65248,0.76123]],[[0.24588,0.31347,0.36938],[0.56344,0.625,0.69937]],[[0.2718,0.34104,0.41446],[0.43321,0.53789,0.63947]],[[0.29336,0.32822,0.3623],[0.28205,0.34419,0.40191]]]}`);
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

// ---- a source that switches: seen f4, empty looks hollow, the chance that it's on f4
const DATES = [[0, "30 Apr"], [6, "6 May"], [12, "12 May"], [17, "17 May"]];

// ---- three sources and what the looks saw, with the chance that each is on
function looks(box, alt) {
  let curve = false, show = false; const pick = choose(box, [["no", "The looks"], ["yes", "Is it on?"]], "no", (k) => { curve = k === "yes"; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.shown, tall = 88, H = 40 + tall * D.length, f = frame(W, H, [-0.4, 20.4], [0, 1], { yticks: [], left: 46, top: 12, xticks: DATES, x: "2024", y: " " }); let s = f.s;
    D.forEach((q, i) => { const base = 12 + tall * (i + 1) - 22, Y = (v) => base - v * (tall - 40); s += text(6, base - 18, "ABC"[i], "start", "ink") + across(f.L, W - f.R, base, "rule", 1) + (curve ? text(f.L - 6, Y(1) + 4, "100 %", "end") + text(f.L - 6, base + 4, "0", "end") + line(path(q.curve.map((c) => f.X(c[0])), q.curve.map((c) => Y(c[1]))), "f4", 1.8) : ""); q.days.forEach((d, k) => (s += seenAt(f.X(d), base + (curve ? 9 : -18) + ((k % 2) * 7 - 3.5), q.seen[k], 4))); });
    return [H, s];
  });
  key(box, [["f4", "a look that saw a plume", "dot"], ["muted", "a look that saw nothing (hollow)", "dot"]]); const out = quiet(box), go = () => { p.redraw(); curve ? say(out, "Right after a sighting the source is surely on. Then the chance falls back to ", [pct(DATA.fit.on)], ", its share of the time on. An empty look pushes it down.") : say(out, DATA.shown.map((q, i) => `${"ABC"[i]}: ${q.seen.reduce((a, b) => a + b, 0)} of ${q.seen.length}`).join(", ") + " looks saw a plume. How long was each of them on?"); }; show = true; pick();
}

// ---- the two numbers of a switch
function switching(box, alt) {
  const tools = make("div", box, "tools"), a = slider(tools, "A spell lasts", lg(0.1), lg(40), 0.01, lg(DATA.fit.spell), (v) => hoursOf(24 * 10 ** v)), b = slider(tools, "A pause lasts", lg(0.1), lg(40), 0.01, lg(DATA.fit.pause), (v) => hoursOf(24 * 10 ** v)); let seed = 6; button(tools, "Another source", () => { seed++; go(); }); const xs = range(0, 18, 0.05);
  const p = plot(box, alt, (W) => {
    const on = 10 ** a.value, off = 10 ** b.value, duty = on / (on + off), memory = 1 / (1 / on + 1 / off), H = 300, f = frame(W, H, [0, 18], [-0.28, 1], { yticks: [], left: 46, top: 28, xticks: [0, 6, 12, 18].map((v) => [v, v]), x: "days since a sighting", y: "chance that it's still, or again, on" }); let s = f.s + rows(f, W, PERCENT) + line(path(xs.map(f.X), xs.map((x) => f.Y(chanceOn(duty, memory, x)))), "f4", 2.6) + across(f.L, W - f.R, f.Y(duty), "muted", 1.2);
    const u = uniform(seed * 7919); let bars = ""; for (let t = 0; t < 18; ) { const end = Math.min(18, t - on * ln(1 - u())); bars += `M${f.X(t).toFixed(1)} ${f.Y(-0.16).toFixed(1)}H${f.X(end).toFixed(1)}`; t = end - off * ln(1 - u()); }
    return [H, s + across(f.L, W - f.R, f.Y(-0.16), "rule", 12) + `<path d="${bars}" stroke="var(--f1)" stroke-width="12"/>`];
  });
  key(box, [["f4", "the chance that it's on"], ["muted", "its share of the time on"], ["f1", "one made source: on", "band"]]); const out = quiet(box), go = () => { a.put(); b.put(); p.redraw(); const on = 10 ** a.value, off = 10 ** b.value; say(out, "On ", [pct(on / (on + off))], " of the time. After ", [hoursOf(24 / (1 / on + 1 / off))], " two thirds of what a sighting told us are gone."); }; a.input.oninput = b.input.oninput = go; go();
}

// ---- how often is a source on? three answers, on the record and on made sources
function counted(box, alt) {
  let which = "record", show = false; const pick = choose(box, [["record", "The record"], ["made", "Made sources, truth known"]], which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.counted[which], H = 190, f = frame(W, H, [0.2, 0.8], [2.6, -0.7], { yticks: [], left: 12, xticks: [0.2, 0.4, 0.6, 0.8].map((v) => [v, pct(v)]), x: "share of the time that a source is on", y: " " }); let s = f.s; if (which === "made") s += `<line x1="${f.X(DATA.truth)}" x2="${f.X(DATA.truth)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--ink)" ${dashed}/>`;
    ["the share of looks that saw it", "misses corrected, the list not", "misses and the list corrected"].forEach((w, i) => { const v = D[i], y = f.Y(i) + 8; s += label(14, y - 12, w) + (v.length > 1 ? across(f.X(v[0]), f.X(v[2]), y, ["muted", "f1", "f4"][i], 3) : "") + dot(f.X(v[v.length > 1 ? 1 : 0]), y, ["muted", "f1", "f4"][i], 5.5); }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const D = DATA.counted[which]; which === "made" ? say(out, "The truth is ", [pct(DATA.truth)], ` (dashed). Without the list in the model the answer is ${pct(D[1][1])}. With it, `, [pct(D[2][1])], ".") : say(out, "Counting says ", [pct(D[0][0])], " and the full model ", [pct(D[2][1])], ". Two errors of counting cancel here."); }; show = true; pick();
}

// ---- where one chain fails
const gaps = (box, alt) => byGap(box, alt, DATA.again, { one: ["", "f4", DATA.model] }, "one chain for every source, 90 % of made records");

const FIGURES = { looks, switching, counted, gaps };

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
