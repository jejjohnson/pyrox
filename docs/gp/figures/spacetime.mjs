// The figures of 'gp_spacetime.md', DRAFT: 'data', 'field', 'dial' and 'hidden' are filler with invented numbers.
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


// ---- shared by the figures of this page
const css = (c) => `rgb(${c.map(Math.round)})`;
const dark = () => document.documentElement.classList.contains("dark");
const mix = (a, b, u) => a.map((p, k) => p + clamp(u, 0, 1) * (b[k] - p));
const PAPER = () => (dark() ? [28, 25, 23] : [255, 255, 255]), BLUE = [42, 120, 214], ORANGE = [235, 104, 52];
const signed = (u) => mix(PAPER(), u < 0 ? BLUE : ORANGE, Math.abs(u));   // −1 blue, 0 paper, 1 orange
function picture(x, y, w, h, nx, ny, colour, smooth = true) {
  const c = document.createElement("canvas"); c.width = nx; c.height = ny; const g = c.getContext("2d"), im = g.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const q = colour(i, j), k = 4 * (j * nx + i); if (q) { im.data.set(q, k); im.data[k + 3] = 255; } }
  g.putImageData(im, 0, 0);
  return `<image x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" ${smooth ? "" : 'style="image-rendering:pixelated"'} href="${c.toDataURL()}"/>`;
}
const two = (box, words, set, first = 0) => { const g = make("div", make("div", box, "tools"), "group"), all = words.map((w, i) => button(g, w, () => { all.forEach((b, k) => b.setAttribute("aria-pressed", k === i)); set(i); })); all[first].setAttribute("aria-pressed", true); };
const sheet = (n, m, v = 0) => Array.from({ length: n }, () => new Float64Array(m).fill(v));
// an orange frame around every figure with invented numbers
function filler(draw) {
  return (box, alt) => {
    const f = make("div", box); Object.assign(f.style, { border: "2px dashed var(--f1)", borderRadius: "8px", padding: "0.5rem 0.7rem" });
    const tag = make("div", f, "", "FILLER: invented numbers, only the layout is meant"); Object.assign(tag.style, { color: "var(--f1)", fontWeight: 700, fontSize: "0.8rem", marginBottom: "0.3rem" }); draw(f, alt);
  };
}
function bar(box, low, high, colour) {
  const row = make("div", box, "say"), b = document.createElement("span"), paint = () => (b.style.background = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((u) => css(colour(u))).join(",")})`);
  Object.assign(b.style, { display: "inline-block", width: "9rem", height: "9px", margin: "0 0.5rem", border: "1px solid var(--rule)" }); row.append(low, b, high); paint();
  new MutationObserver(paint).observe(document.documentElement, { attributeFilter: ["class"] }); return row;
}

// ---- FILLER: an invented sea and invented tracks, in km east and north of the corner of the box
const EAST = 1020, NORTH = 890, DAY0 = Date.UTC(2024, 1, 5), date = (d) => new Date(DAY0 + d * 864e5).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const RINGS = [[620, 330, -4.2, 2.6, 62, 105], [930, 180, -2.8, 2.2, 48, 90], [300, 640, -2.2, 1.3, 34, 95], [760, 640, -1.8, 0.6, -36, 85], [420, 90, -1.5, 1.1, -42, 100], [120, 300, -1.2, 0.8, -22, 90]];
const seaAt = (x, y, d) => RINGS.reduce((s, [a, b, u, v, h, w]) => s + h * Math.exp(-((x - a - u * d) ** 2 + (y - b - v * d) ** 2) / (2 * w * w)), 0);
const chance = (k) => { const s = Math.sin(k * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };
const TRACKS = Array.from({ length: 480 }, (_, k) => ({ day: (k + chance(k)) / 8, up: chance(k + 0.3) > 0.5 ? 1 : -1, foot: -250 + 1520 * chance(k + 0.7) }));
const along = (t, y) => (t.up > 0 ? t.foot + 0.42 * y : t.foot + 0.42 * (NORTH - y));   // where a pass is at height y
const between = (a, b) => TRACKS.filter((t) => t.day >= a && t.day < b);
const box_ = (W) => { const L = 40, w = W - L - 6, h = Math.min((w * NORTH) / EAST, 420), u = h === 420 ? (420 * EAST) / NORTH : w; return { L, w: u, h, T: 6, H: h + 34, X: (x) => L + (x / EAST) * u, Y: (y) => 6 + (1 - y / NORTH) * h }; };
const edges = (b) => { let s = `<rect x="${b.L}" y="${b.T}" width="${b.w}" height="${b.h}" fill="none" stroke="var(--rule)"/>`; for (const lon of [8, 11, 14, 17, 20]) s += text(clamp(b.X(((lon - 8) / 12) * EAST), 0, b.L + b.w - 10), b.T + b.h + 18, `${lon}° E`); for (const lat of [36, 38, 40, 42, 44]) s += text(b.L - 5, clamp(b.Y(((44 - lat) / 8) * NORTH) + 4, 14, 999), `${lat}°`, "end"); return s; };

function data(box, alt) {
  let span = 3; const tools = make("div", box, "tools"), move = slider(tools, "Day", 0, 57, 3, 24, (v) => date(v));
  two(box, ["Three days", "Nine days"], (i) => { span = i ? 9 : 3; p.redraw(); });
  const p = plot(box, alt, (W) => {
    const b = box_(W), a = clamp(move.value - (span - 3) / 2, 0, 60 - span), list = between(a, a + span); let s = "";
    for (const t of list) for (let y = 15; y < NORTH; y += 31) { const x = along(t, y); if (x > 0 && x < EAST) s += `<circle cx="${b.X(x).toFixed(1)}" cy="${b.Y(y).toFixed(1)}" r="${W < 480 ? 2.6 : 3.6}" fill="${css(mix(dark() ? [120, 116, 112] : [205, 205, 205], seaAt(x, y, t.day) < 0 ? BLUE : ORANGE, Math.abs(seaAt(x, y, t.day)) / 40))}"/>`; }
    say(out, [`${date(a)} to ${date(a + span)}`], `: ${list.length} passes. One dot is one reading.`); return [b.H, s + edges(b)];
  });
  bar(box, "40 cm low", "40 cm high", (u) => mix(dark() ? [120, 116, 112] : [205, 205, 205], u < 0.5 ? BLUE : ORANGE, Math.abs(2 * u - 1))); const out = make("div", box, "say"); move.input.oninput = () => { move.put(); p.redraw(); }; p.redraw();
}

function field(box, alt) {
  let kind = 0; const move = slider(make("div", box, "tools"), "Step", 0, 20, 1, 8, (v) => `${v + 1} of 21, ${date(3 * v)}`);
  two(box, ["The map", "Its error bar"], (i) => { kind = i; bars.forEach((e, k) => (e.style.display = k === i ? "" : "none")); p.redraw(); });
  const error = (x, y, d) => { let g = 0; for (const t of between(d - 7.5, d + 7.5)) { const q = (x - along(t, y)) / 48; g += Math.exp(-q * q - Math.abs(t.day - d) / 2.2); } return 3 + 12 / (1 + 2.2 * g); };
  const p = plot(box, alt, (W) => {
    const b = box_(W), d = 3 * move.value, n = 68, m = 60;
    return [b.H, picture(b.L, b.T, b.w, b.h, n, m, (i, j) => { const x = ((i + 0.5) / n) * EAST, y = (1 - (j + 0.5) / m) * NORTH; return kind ? mix(PAPER(), [138, 92, 208], error(x, y, d) / 15) : signed(seaAt(x, y, d) / 60); }) + edges(b)];
  });
  const bars = [bar(box, "60 cm low", "60 cm high", (u) => signed(2 * u - 1)), bar(box, "0", "15 cm, one standard deviation", (u) => mix(PAPER(), [138, 92, 208], u))]; bars[1].style.display = "none"; move.input.oninput = () => { move.put(); p.redraw(); };
}

function dial(box, alt) {
  const lows = Math.log(1), highs = Math.log(400), f_ = (u) => -900 * (1 - Math.exp(-((u - Math.log(24)) ** 2) / 1.6)) - 60 * (u - Math.log(24)) ** 2;
  const move = slider(make("div", box, "tools"), "Memory", lows, highs, 0.01, Math.log(6), (v) => `${num(Math.exp(v), Math.exp(v) < 10 ? 1 : 0)} days`);
  const p = plot(box, alt, (W) => {
    const f = frame(W, 250, [lows, highs], [-1700, 150], { yticks: [-1500, -1000, -500, 0], xticks: [1, 3, 10, 30, 100, 300].map((d) => [Math.log(d), d]), x: "memory in time, days (log scale)", y: "nats, from the best memory", left: 48 }), us = Array.from({ length: 121 }, (_, i) => lows + (i / 120) * (highs - lows));
    say(out, "Memory ", [`${num(Math.exp(move.value), 0)} days`], ": after one step of 3 days, ", [`${num(100 * Math.exp(-3 / Math.exp(move.value)), 0)} %`], " is left."); return [250, f.s + line(path(us.map(f.X), us.map((u) => f.Y(f_(u)))), "f4", 2.5) + dot(f.X(move.value), f.Y(f_(move.value)), "f1", 5) + text(f.L + 4, 30, "← each step alone", "start") + text(W - 8, 30, "a frozen sea →", "end")];
  });
  const out = make("div", box, "say"); move.input.oninput = () => { move.put(); p.redraw(); }; p.redraw();
}

function hidden(box, alt) {
  const ys = Array.from({ length: 28 }, (_, i) => 15 + 31 * i), pass = { foot: 330, up: 1 }, d = 25, km = ys.map((y) => y * 1.085), truth = ys.map((y, i) => seaAt(along(pass, y), y, d) + 5 * (chance(i + 900) - 0.5)), ours = ys.map((y) => 0.93 * seaAt(along(pass, y) + 12, y - 8, d)), alone = ys.map((y) => 0.45 * seaAt(along(pass, y) + 60, y + 30, d));
  plot(box, alt, (W) => {
    const f = frame(W, 270, [0, 950], [-40, 80], { yticks: [-40, -20, 0, 20, 40, 60, 80], x: "distance along the pass, km", y: "sea level anomaly, cm" }), xs = km.map(f.X); let s = f.s;
    s += fill(area(xs, ours.map((v) => f.Y(v - 11)), ours.map((v) => f.Y(v + 11))), "f4") + line(path(xs, alone.map(f.Y)), "f1", 2) + line(path(xs, ours.map(f.Y)), "f4", 2.4); truth.forEach((v, i) => (s += dot(xs[i], f.Y(v), "ink", 3))); return [270, s];
  });
  key(box, [["ink", "the hidden satellite", "dot"], ["f4", "space × time, with two standard deviations", "band"], ["f1", "the same step alone"]]);
}

// ---- computed: the weights of one node's neighbours, −Λ_ij / Λ_ii
function neighbours(box, alt) {
  const tools = make("div", box, "tools"), mem = slider(tools, "Memory", 0, 4.6, 0.01, Math.log(20), (v) => `${num(Math.exp(v), Math.exp(v) < 10 ? 1 : 0)} days`), ran = slider(tools, "Range", 100, 600, 10, 300, (v) => `${v} km`), h = 50, gap = 3;
  const stencil = (dx, dy) => { const a = 4 + (8 * h * h) / ran.value ** 2, x = Math.abs(dx), y = Math.abs(dy); return x + y === 0 ? a * a + 4 : x + y === 1 ? -2 * a : x === 1 && y === 1 ? 2 : x + y === 2 ? 1 : 0; };
  const weight = (dt, dx, dy) => { const r = Math.exp(-gap / Math.exp(mem.value)); return dt === 0 && !dx && !dy ? null : (-(dt ? -r : 1 + r * r) * stencil(dx, dy)) / ((1 + r * r) * stencil(0, 0)); };
  const p = plot(box, alt, (W) => {
    const small = W < 520, pad = small ? 8 : 26, u = Math.min((W - 2 * pad) / 15, 46), left = (W - 15 * u - 2 * pad) / 2; let s = "";
    [-1, 0, 1].forEach((dt, k) => {
      const x0 = left + k * (5 * u + pad); s += text(x0 + 2.5 * u, 14, small ? ["before", "now", "after"][k] : ["3 days before", "the same step", "3 days after"][k], "middle", "ink");
      for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
        const w = weight(dt, i - 2, j - 2), x = x0 + i * u, y = 24 + j * u, me = w === null;
        s += `<rect data-w="${me ? "" : w}" data-t="${dt}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(u - 1.5).toFixed(1)}" height="${(u - 1.5).toFixed(1)}" rx="2" fill="${me ? "var(--ink)" : css(signed(Math.sign(w) * Math.sqrt(Math.abs(w) / 0.5)))}" stroke="var(--rule)"/>`;
        const c = [x + u / 2 - 0.75, y + u / 2 + 3.5]; if (me) s += `<text x="${c[0]}" y="${c[1]}" text-anchor="middle" style="fill:var(--paper);font-weight:700">?</text>`; else if (Math.abs(w) < 1e-12) s += text(...c, "×"); else if (!small) s += `<text x="${c[0]}" y="${c[1]}" text-anchor="middle" style="fill:var(--ink);font-size:10.5px">${num(w, 2)}</text>`;
      }
    });
    return [24 + 5 * u + 4, s];
  });
  const out = make("div", box, "say", "Point at a node to read its weight."); p.svg.style.touchAction = "pan-y";
  const read = (e) => { const { w, t } = e.target.dataset || {}; if (w === undefined) return; if (w === "") say(out, "This is the node that we want to guess."); else if (Math.abs(+w) < 1e-12) say(out, ["Not on the list"], ": once the others are known, it has nothing to add."); else say(out, "Weight ", [num(+w, 3)], +t ? " in another step." : " in the same step."); };
  p.svg.addEventListener("pointermove", read); p.svg.addEventListener("pointerdown", read); for (const q of [mem, ran]) q.input.oninput = () => { q.put(); p.redraw(); };
}

// ---- computed: a sum of two fields has a dense precision, the two stacked a sparse one
function inverse(A) { const n = A.length, M = A.map((r, i) => [...r, ...Array.from({ length: n }, (_, j) => +(i === j))]); for (let i = 0; i < n; i++) { let q = i; for (let r = i; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[q][i])) q = r; [M[i], M[q]] = [M[q], M[i]]; const d = M[i][i]; M[i] = M[i].map((v) => v / d); for (let r = 0; r < n; r++) if (r !== i) { const f = M[r][i]; if (f) M[r] = M[r].map((v, k) => v - f * M[i][k]); } } return M.map((r) => r.slice(n)); }
function stack(box, alt) {
  const n = 12, m = 3, r = 0.8, off = 0.5, noise = 0.3, chain = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? (i % (n - 1) ? 1 + r * r : 1) : Math.abs(i - j) === 1 ? -r : 0) / (1 - r * r))), pass = (i) => Math.floor(i / 4);
  const sum = inverse(inverse(chain).map((row, i) => row.map((v, j) => v + (pass(i) === pass(j) ? off * off : 0)))), q = 1 / (noise * noise);
  const both = Array.from({ length: n + m }, (_, i) => Array.from({ length: n + m }, (_, j) => (i < n && j < n ? chain[i][j] + (i === j ? q : 0) : i >= n && j >= n ? (i === j ? 1 / (off * off) + 4 * q : 0) : pass(Math.min(i, j)) === Math.max(i, j) - n ? q : 0)));
  const V = [["the sea alone, before the readings", chain], ["sea + offsets as one field, before the readings", sum], ["sea and offsets stacked, after the readings", both]]; let k = 0;
  two(box, ["The sea alone", "The sum as one field", "The two stacked"], (i) => { k = i; p.redraw(); });
  const p = plot(box, alt, (W) => {
    const [name, A] = V[k], N = A.length, S = Math.min(W - 8, 330), u = S / 15, x0 = (W - S) / 2, scale_ = (i, j) => Math.abs(A[i][j]) / Math.sqrt(A[i][i] * A[j][j]); let s = text(W / 2, 14, name, "middle", "ink"), count_ = 0;
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const v = scale_(i, j), on = v > 1e-9; count_ += on; s += `<rect x="${(x0 + j * u).toFixed(1)}" y="${(24 + i * u).toFixed(1)}" width="${(u - 1.5).toFixed(1)}" height="${(u - 1.5).toFixed(1)}" fill="${on ? css(mix(PAPER(), i >= n || j >= n ? ORANGE : BLUE, 0.22 + 0.78 * Math.sqrt(v))) : "var(--paper)"}" stroke="var(--rule)" stroke-width="0.6"/>`; }
    say(out, [`${count_} of ${N * N}`], " entries are not zero", k === 1 ? ". Many are small, but none of them is zero." : k === 2 ? ". The three rows at the end are the offsets." : "."); return [24 + S + 4, s];
  });
  key(box, [["f4", "sea with sea"], ["f1", "with an offset"]]); const out = make("div", box, "say"); p.redraw();
}

// ---- computed: what elimination fills in, 120 nodes both times
function fillin(box, alt) {
  const near = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) <= 2 && Math.abs(a[2] - b[2]) <= 1, nodes = (nt, nx, ny) => { const out = []; for (let t = 0; t < nt; t++) for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) out.push([i, j, t]); return out; };
  const factor = (P) => { const n = P.length, L = sheet(n, n); let had = 0, all = 0; for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) if (near(P[i], P[j])) { L[i][j] = 1; had++; } for (let k = 0; k < n; k++) for (let i = k + 1; i < n; i++) if (L[i][k]) for (let j = k + 1; j <= i; j++) if (L[j][k] && !L[i][j]) L[i][j] = 2; for (const r of L) for (const v of r) all += v > 0; return { L, had, all, n }; };
  const M = [["one map, 12 × 10", factor(nodes(1, 12, 10))], ["4 steps of a map, 6 × 5", factor(nodes(4, 6, 5))]], row = make("div", box, "row keep");
  for (const [name, { L, had, all, n }] of M) { const c = make("div", row); make("b", c, "", name); const p = plot(c, alt + ": " + name, (W) => [W, `<rect width="${W}" height="${W}" fill="none" stroke="var(--rule)"/>` + picture(0, 0, W, W, n, n, (j, i) => (L[i][j] ? (L[i][j] === 1 ? BLUE : ORANGE) : null), false)]); new MutationObserver(p.redraw).observe(document.documentElement, { attributeFilter: ["class"] }); say(make("div", c, "say"), [count(had)], " entries in the precision, ", [count(all)], " in its factor"); }
  key(box, [["f4", "in the precision"], ["f1", "filled in by the factor"]]);
}

const FIGURES = { data, neighbours, stack, fillin, field, dial, hidden };
const FILLER = ["data", "field", "dial", "hidden"];   // drawn from invented numbers, until the runs are done

export default {
  async render({ model, el }) {
    if (!document.getElementById("gp-colours")) document.head.append(Object.assign(document.createElement("style"), { id: "gp-colours", textContent: COLOURS }));
    const style = el.querySelector("link");   // the plots measure themselves, so wait for their styles
    if (style && !style.sheet) await new Promise((go) => { style.onload = style.onerror = go; });
    const box = make("div", el, "fig"), alt = model.get("alt") || "";
    box.setAttribute("role", "group"); box.setAttribute("aria-label", alt);
    box.style.minHeight = "22rem";   // hold the place until the figure is drawn
    new IntersectionObserver((list, me) => { if (list.some((e) => e.isIntersecting)) { me.disconnect(); box.style.minHeight = ""; const name = model.get("figure"); (FILLER.includes(name) ? filler(FIGURES[name]) : FIGURES[name])(box, alt); } }, { rootMargin: "900px" }).observe(box);
  },
};
