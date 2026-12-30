// The figures of 'xev_detection.md': written by geobench's reports/xev-permian-looks/draw.py.
const DATA = JSON.parse(`{"reference":3.0,"groups":{"size":[{"looks":99,"seen":0.7272727272727273,"name":"up to 100"},{"looks":149,"seen":0.7516778523489933,"name":"100\u2013200"},{"looks":183,"seen":0.7868852459016393,"name":"200\u2013500"},{"looks":101,"seen":0.8712871287128713,"name":"above 500"}],"wind":[{"looks":128,"seen":0.8046875,"name":"up to 2"},{"looks":138,"seen":0.7971014492753623,"name":"2\u20133"},{"looks":206,"seen":0.7524271844660194,"name":"3\u20135"},{"looks":60,"seen":0.8,"name":"above 5"}]},"lines":[{"half":3.703,"power":1.839,"blur":0.928,"ceiling":0.8165},{"half":4.038,"power":1.496,"blur":0.768,"ceiling":0.9067},{"half":4.04,"power":1.31,"blur":1.056,"ceiling":0.9063},{"half":3.587,"power":1.849,"blur":0.699,"ceiling":0.8019},{"half":3.466,"power":2.004,"blur":0.625,"ceiling":0.8122},{"half":4.036,"power":1.214,"blur":0.699,"ceiling":0.8758},{"half":3.795,"power":1.625,"blur":0.785,"ceiling":0.8163},{"half":3.953,"power":1.906,"blur":0.717,"ceiling":0.8953},{"half":3.855,"power":1.598,"blur":0.771,"ceiling":0.8754},{"half":3.781,"power":1.912,"blur":0.782,"ceiling":0.8622},{"half":3.812,"power":1.895,"blur":1.017,"ceiling":0.9064},{"half":3.468,"power":2.111,"blur":0.829,"ceiling":0.8103},{"half":3.722,"power":1.404,"blur":0.853,"ceiling":0.8522},{"half":3.88,"power":1.748,"blur":0.722,"ceiling":0.8669},{"half":3.694,"power":1.402,"blur":0.819,"ceiling":0.8589},{"half":3.899,"power":1.867,"blur":0.893,"ceiling":0.8919},{"half":4.101,"power":0.654,"blur":0.846,"ceiling":0.8697},{"half":4.009,"power":1.662,"blur":0.917,"ceiling":0.8911},{"half":3.828,"power":1.378,"blur":0.839,"ceiling":0.8658},{"half":3.966,"power":1.027,"blur":0.884,"ceiling":0.8913},{"half":3.953,"power":1.495,"blur":1.144,"ceiling":0.9304},{"half":4.01,"power":1.194,"blur":1.129,"ceiling":0.9566},{"half":3.026,"power":2.489,"blur":0.759,"ceiling":0.7765},{"half":4.288,"power":1.136,"blur":0.823,"ceiling":0.8929},{"half":4.076,"power":1.821,"blur":0.913,"ceiling":0.9158},{"half":3.645,"power":2.186,"blur":0.829,"ceiling":0.8009},{"half":3.897,"power":1.717,"blur":0.715,"ceiling":0.8578},{"half":3.655,"power":0.999,"blur":0.85,"ceiling":0.8031},{"half":4.134,"power":0.947,"blur":0.877,"ceiling":0.9311},{"half":3.764,"power":1.337,"blur":0.894,"ceiling":0.8622},{"half":3.632,"power":1.717,"blur":0.989,"ceiling":0.8394},{"half":4.084,"power":0.769,"blur":0.917,"ceiling":0.917},{"half":3.828,"power":1.309,"blur":0.812,"ceiling":0.8719},{"half":3.836,"power":1.121,"blur":1.198,"ceiling":0.8926},{"half":3.93,"power":1.836,"blur":0.66,"ceiling":0.8934},{"half":4.073,"power":1.815,"blur":1.026,"ceiling":0.9313},{"half":3.482,"power":1.675,"blur":0.769,"ceiling":0.8376},{"half":3.885,"power":1.501,"blur":0.88,"ceiling":0.8737},{"half":3.958,"power":1.482,"blur":1.097,"ceiling":0.8804},{"half":3.995,"power":0.846,"blur":0.819,"ceiling":0.8878},{"half":3.913,"power":1.607,"blur":0.796,"ceiling":0.8328},{"half":3.874,"power":1.553,"blur":0.841,"ceiling":0.8596},{"half":4.058,"power":1.131,"blur":1.252,"ceiling":0.9527},{"half":3.746,"power":1.779,"blur":0.93,"ceiling":0.8673},{"half":4.219,"power":1.05,"blur":0.814,"ceiling":0.9349},{"half":3.966,"power":1.027,"blur":0.884,"ceiling":0.8913},{"half":3.977,"power":0.728,"blur":0.864,"ceiling":0.9206},{"half":3.717,"power":1.933,"blur":0.906,"ceiling":0.8525},{"half":4.047,"power":1.041,"blur":1.163,"ceiling":0.929},{"half":3.913,"power":1.607,"blur":0.796,"ceiling":0.8328},{"half":3.992,"power":1.368,"blur":1.082,"ceiling":0.929},{"half":3.986,"power":1.36,"blur":1.248,"ceiling":0.9492},{"half":3.743,"power":1.584,"blur":0.723,"ceiling":0.8676},{"half":3.807,"power":1.802,"blur":0.729,"ceiling":0.8573},{"half":3.97,"power":1.63,"blur":1.002,"ceiling":0.904},{"half":3.77,"power":2.01,"blur":1.172,"ceiling":0.8865},{"half":3.745,"power":1.171,"blur":0.724,"ceiling":0.8698},{"half":3.584,"power":1.899,"blur":0.653,"ceiling":0.8354},{"half":3.9,"power":1.12,"blur":1.038,"ceiling":0.8807},{"half":4.142,"power":1.366,"blur":0.913,"ceiling":0.9057}],"middle":{"half":3.89597,"power":1.44847,"blur":0.8757452857668403,"ceiling":0.87298},"before":{"half":5.26280228866811,"power":1.0,"ceiling":1.0,"blur":0.8081803822642788},"law":{"mu":5.04009,"sd":0.9962769478088732},"pace":43.06341800395811,"puzzle":{"pace":[{"name":"The record","colour":"ink","v":[-1.1881,-0.6826,-0.2646]},{"name":"Hiding, with the line of 19.2","colour":"f1","v":[-1.9151,-1.6287,-1.3692]},{"name":"Hiding, with the line of the pairs","colour":"f4","v":[-1.1099,-0.7695,-0.4555]}],"size":[{"name":"The record","colour":"ink","v":[0.7747,0.9133,1.0569]},null,{"name":"Hiding, with the line of the pairs","colour":"f4","v":[0.32,0.56,0.8]}],"sum":[{"name":"The record","colour":"ink","v":[-0.6085,-0.0146,0.4325]},{"name":"Hiding, with the line of 19.2","colour":"f1","v":[-1.1064,-0.8532,-0.658]},{"name":"Hiding, with the line of the pairs","colour":"f4","v":[-0.5148,-0.3301,-0.187]}]}}`);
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

// ---- which leaks are seen: the line of the pairs f4, the line of the sizes alone f1, leaks that nobody saw hollow
const RATES = [10, 30, 100, 300, 1000, 3000].map((v) => [ln(v), count(v)]), U0 = DATA.reference;
const sees = (q, x, u) => (q.ceiling ?? 1) * phi((x - q.half - (q.power ?? 1) * ln(u / U0)) / q.blur);

// ---- does the other look see it too?
function pairs(box, alt) {
  let by = "size", show = false; const pick = choose(box, [["size", "By size"], ["wind", "By wind"]], by, (k) => { by = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.groups[by], H = 280, f = frame(W, H, [-0.5, 3.5], [0, 1], { yticks: [], left: 46, top: 28, xticks: D.map((g, i) => [i, g.name]), x: by === "size" ? "rate of the plume that one look saw, kg/h" : "wind of the other look, m/s", y: "the other look, minutes away, saw it too" }), w = Math.min(60, (f.X(1) - f.X(0)) * 0.7);
    return [H, f.s + rows(f, W, PERCENT) + D.map((g, i) => `<rect x="${(f.X(i) - w / 2).toFixed(1)}" width="${w}" y="${f.Y(g.seen).toFixed(1)}" height="${(f.Y(0) - f.Y(g.seen)).toFixed(1)}" rx="3" fill="var(--f4)" opacity="0.75"/>` + text(f.X(i), f.Y(g.seen) - 7, pct(g.seen), "middle", "ink") + text(f.X(i), f.Y(0) - 8, `${g.looks}`, "middle", "ink")).join("")];
  });
  const out = quiet(box), go = () => { p.redraw(); const D = DATA.groups[by]; say(out, by === "size" ? "A plume " + D[0].name + " kg/h is seen again in " : "With " + D[0].name + " m/s the other look sees it in ", [pct(D[0].seen)], `, and ${by === "size" ? "one " + D[3].name + " kg/h" : "with " + D[3].name + " m/s"} in `, [pct(D[3].seen)], ". The number in each bar is how many looks it rests on."); }; show = true; pick();
}

// ---- the line, against the wind
function line_of_sight(box, alt) {
  const tools = make("div", box, "tools"), blow = slider(tools, "Wind", lg(1.5), lg(10), 0.01, lg(3), (v) => windy(10 ** v)), xs = range(ln(8), ln(4000), 0.04);
  const p = plot(box, alt, (W) => {
    const u = 10 ** blow.value, H = 300, f = frame(W, H, [xs[0], xs[xs.length - 1]], [0, 1], { yticks: [], left: 46, top: 28, xticks: RATES, x: "rate of the leak, kg/h", y: "chance that a look sees it" }), px = xs.map(f.X), all = DATA.lines.map((q) => xs.map((x) => sees(q, x, u))), of = (s) => xs.map((_, i) => { const v = all.map((a) => a[i]).sort((a, b) => a - b); return f.Y(v[Math.round(s * (v.length - 1))]); });
    return [H, f.s + rows(f, W, PERCENT) + fill(area(px, of(0.05), of(0.95)), "f4", 0.22) + line(path(px, of(0.5)), "f4", 2.6) + line(path(px, xs.map((x) => f.Y(sees(DATA.before, x, u)))), "f1", 1.8, dashed)];
  });
  key(box, [["f4", "from pairs of looks, with the range"], ["f1", "19.2: from the sizes alone"]]); const out = quiet(box), go = () => { blow.put(); p.redraw(); const u = 10 ** blow.value; say(out, `At ${windy(u)} a leak with 100 kg/h is seen with a chance of `, [pct(sees(DATA.middle, ln(100), u))], `. The line of 19.2 said ${pct(sees(DATA.before, ln(100), u))}.`); }; blow.input.oninput = go; go();
}

// ---- the leaks of an hour of flight, and those that are kept
function thinned(box, alt) {
  const tools = make("div", box, "tools"), blow = slider(tools, "Wind", lg(1.5), lg(10), 0.01, lg(2), (v) => windy(10 ** v)); let seed = 1, leaks; button(tools, "Another hour", () => { seed++; draw(); go(); });
  const draw = () => { const u = uniform(seed * 9973), wait = () => -ln(1 - u()) / DATA.pace, z = () => Math.sqrt(-2 * ln(1 - u())) * Math.cos(2 * Math.PI * u()); leaks = []; for (let t = wait(); t < 1; t += wait()) leaks.push([60 * t, DATA.law.mu + DATA.law.sd * z(), u()]); };
  const p = plot(box, alt, (W) => {
    const u = 10 ** blow.value, H = 300, f = frame(W, H, [0, 60], [ln(5), ln(5000)], { yticks: [], left: 46, top: 28, xticks: [0, 15, 30, 45, 60].map((v) => [v, v]), x: "minutes of flight", y: "rate of the leak, kg/h" }), half = DATA.middle.half + DATA.middle.power * ln(u / U0);
    return [H, f.s + rows(f, W, RATES) + across(f.L, W - f.R, f.Y(half), "f4", 1.4) + leaks.map(([t, x, r]) => seenAt(f.X(t), f.Y(clamp(x, ln(5), ln(5000))), r < sees(DATA.middle, x, u), 4.6)).join("")];
  });
  key(box, [["f4", "seen", "dot"], ["muted", "there, but not seen (hollow)", "dot"], ["f4", "half are seen here, but for the ceiling"]]); const out = quiet(box), go = () => { blow.put(); p.redraw(); const u = 10 ** blow.value, kept = leaks.filter(([, x, r]) => r < sees(DATA.middle, x, u)), sum = (L) => L.reduce((a, [, x]) => a + Math.exp(x), 0); say(out, [`${kept.length} of ${leaks.length}`], ` leaks are seen, and they carry `, [pct(sum(kept) / sum(leaks))], ` of the methane. The middle one of those seen has ${count(Math.exp(kept.map((q) => q[1]).sort((a, b) => a - b)[Math.floor(kept.length / 2)]))} kg/h.`); }; blow.input.oninput = go; draw(); go();
}

// ---- what hiding explains of 19.2
function puzzle(box, alt) {
  const SAYS = { pace: ["Number of plumes", "fall in number"], size: ["Middle size", "grow in size"], sum: ["Sum of the rates", "change in sum"] }; let which = "pace", show = false; const pick = choose(box, Object.keys(SAYS).map((k) => [k, SAYS[k][0]]), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const D = DATA.puzzle[which].filter((q) => q), H = 60 + 42 * D.length, X0 = 12, f = frame(W, H, [ln(0.12), ln(3.2)], [D.length - 0.4, -0.7], { yticks: [], left: X0, xticks: [[ln(0.125), "⅛"], [ln(0.25), "¼"], [ln(0.5), "½"], [0, "same"], [ln(2), "× 2"], [ln(3), "× 3"]], x: "at 8 m/s, against 2 m/s", y: " " }); let s = f.s + `<line x1="${f.X(0)}" x2="${f.X(0)}" y1="${f.T}" y2="${H - f.B}" stroke="var(--rule)"/>`;
    D.forEach((q, i) => { const y = f.Y(i) + 8; s += label(X0 + 2, y - 12, q.name) + across(f.X(Math.max(q.v[0], ln(0.12))), f.X(q.v[2]), y, q.colour, 3) + dot(f.X(q.v[1]), y, q.colour, 5.5); }); return [H, s];
  });
  const out = quiet(box), go = () => { p.redraw(); const [record, , hiding] = DATA.puzzle[which]; say(out, "The record: ", [`× ${num(Math.exp(record.v[1]), 2)}`], `. Hiding alone, with the line of the pairs: `, [`× ${num(Math.exp(hiding.v[1]), 2)}`], ` (${num(Math.exp(hiding.v[0]), 2)} to ${num(Math.exp(hiding.v[2]), 2)}).`); }; show = true; pick();
}

const FIGURES = { pairs, line_of_sight, thinned, puzzle };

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
