// The figures of 'xev_poisson_sampling.md': written by geobench's reports/xev-valencia-made-storms/draw.py.
const DATA = JSON.parse(`{"beta":[0.72929,0.53196,-0.39502,-0.55856,-0.2611,0.22188,0.22845],"spare":1.05,"peak":6.87,"first":1938,"years":88,"made":200000,"exact":[0.1959,0.1378,0.1446,0.1814,0.1638,0.071,0.0488,0.1311,0.4114,0.5351,0.3194,0.231],"months":{"inversion":[0.1952,0.138,0.1437,0.1815,0.1649,0.0712,0.0486,0.1307,0.4092,0.5354,0.3207,0.2318],"thinning":[0.1934,0.1393,0.1442,0.1807,0.1639,0.0714,0.0486,0.1311,0.4118,0.5364,0.3196,0.2311],"low":[0.1978,0.1378,0.1424,0.1804,0.1642,0.0707,0.0489,0.1326,0.3691,0.4244,0.3178,0.2318],"coarse":[0.1488,0.1353,0.1499,0.1584,0.1629,0.1576,0.1253,0.1238,0.1185,0.3157,0.3094,0.3207]},"low":5.0,"coarse":4,"records":[[[0,272],[0,334],[1,329],[2,57],[2,362],[3,142],[3,269],[3,291],[4,304],[4,347],[5,263],[5,276],[5,288],[5,344],[6,151],[7,8],[7,137],[7,209],[8,8],[8,86],[8,284],[8,353],[9,28],[9,60],[9,154],[9,293],[10,264],[10,265],[10,326],[11,310],[12,30],[12,126],[12,265],[13,318],[13,347],[14,42],[14,268],[14,284],[14,348],[16,9],[16,237],[17,275],[17,286],[17,357],[18,99],[18,282],[18,286],[19,234],[19,260],[20,79],[21,39],[21,287],[21,342],[22,242],[22,323],[23,264],[23,268],[23,290],[24,66],[24,289],[24,300],[24,335],[25,267],[25,319],[25,349],[26,267],[27,270],[27,274],[27,276],[27,303],[27,327],[28,24],[28,207],[28,348],[29,125],[30,322],[31,273],[32,31],[32,50],[32,227],[32,282],[34,16],[34,44],[34,72],[35,356],[36,23],[36,313],[36,320],[37,40],[38,110],[38,128],[39,279],[39,297],[40,28],[40,274],[40,280],[41,62],[41,267],[41,299],[42,11],[42,249],[42,286],[43,186],[43,284],[43,300],[45,13],[45,136],[45,271],[46,246],[46,351],[47,246],[47,247],[47,275],[47,278],[47,341],[48,63],[48,294],[48,297],[48,305],[49,233],[50,312],[51,276],[51,302],[52,9],[52,256],[52,285],[53,172],[53,347],[54,277],[55,37],[55,130],[55,241],[55,272],[57,177],[57,359],[58,63],[58,286],[58,343],[59,125],[59,287],[59,335],[60,6],[60,270],[60,271],[60,289],[61,250],[61,295],[61,305],[61,357],[62,318],[63,51],[63,333],[64,228],[64,244],[64,278],[65,3],[65,184],[65,284],[65,309],[65,327],[66,75],[66,133],[66,255],[66,273],[66,352],[67,131],[67,154],[67,274],[68,42],[68,275],[68,295],[69,179],[69,222],[69,270],[70,92],[70,103],[70,242],[70,321],[71,126],[71,322],[72,278],[72,312],[72,363],[73,77],[73,125],[73,167],[73,247],[73,286],[73,295],[73,302],[74,115],[75,350],[76,86],[77,81],[77,272],[78,47],[78,280],[78,296],[79,55],[79,359],[80,58],[80,271],[80,288],[80,364],[81,307],[81,364],[81,364],[82,1],[82,56],[82,245],[82,283],[82,331],[83,284],[84,355],[84,362],[85,271],[85,276],[85,303],[86,135],[86,274],[87,164]],[[0,87],[0,213],[1,140],[1,272],[1,294],[1,356],[2,7],[2,253],[2,279],[2,304],[3,260],[3,280],[3,312],[3,318],[3,363],[4,41],[4,260],[5,261],[5,295],[6,151],[7,174],[7,265],[7,276],[7,325],[8,280],[9,39],[9,263],[10,65],[10,100],[10,286],[11,289],[11,291],[11,311],[11,354],[12,293],[13,3],[13,77],[13,241],[13,347],[14,327],[15,275],[16,119],[17,132],[17,320],[18,287],[19,4],[19,78],[19,151],[19,278],[21,4],[21,16],[21,304],[21,316],[21,335],[22,214],[23,295],[23,306],[24,229],[24,274],[24,283],[25,306],[25,328],[25,359],[26,10],[26,36],[26,257],[27,33],[27,81],[27,258],[27,266],[27,290],[28,20],[28,38],[28,260],[28,264],[28,328],[29,149],[30,241],[30,269],[31,49],[31,76],[31,141],[31,284],[31,322],[32,251],[32,287],[33,92],[33,315],[34,287],[35,106],[35,284],[35,284],[35,297],[36,290],[37,313],[37,339],[38,2],[38,27],[38,211],[38,284],[39,273],[39,275],[40,326],[41,103],[41,288],[41,303],[41,325],[42,39],[42,57],[42,268],[43,68],[43,257],[44,33],[44,259],[44,364],[45,256],[46,229],[46,247],[47,121],[47,308],[48,273],[48,288],[48,307],[50,74],[51,106],[51,270],[51,274],[51,277],[51,301],[51,317],[52,77],[52,81],[52,275],[53,250],[53,264],[54,256],[54,258],[54,261],[54,320],[55,25],[55,52],[55,297],[55,359],[56,107],[56,301],[57,265],[57,300],[57,331],[58,46],[58,216],[58,257],[58,258],[58,268],[58,277],[58,298],[58,354],[59,104],[59,264],[60,38],[60,256],[60,358],[62,103],[62,238],[63,13],[63,80],[63,127],[63,303],[63,330],[64,0],[64,292],[65,92],[65,265],[65,280],[65,288],[65,326],[66,268],[66,269],[66,271],[66,280],[66,295],[66,309],[67,256],[67,297],[68,257],[68,298],[69,8],[69,315],[70,307],[70,318],[70,318],[70,322],[71,281],[71,292],[72,249],[73,12],[73,310],[74,21],[74,99],[75,78],[76,272],[77,258],[78,1],[79,322],[80,11],[81,228],[81,235],[81,305],[82,3],[82,266],[82,285],[82,305],[83,356],[84,223],[84,235],[84,361],[85,265],[85,272],[85,294],[85,311],[86,268],[86,278],[86,280],[86,287],[87,315]],[[0,283],[0,296],[2,10],[2,268],[3,250],[4,105],[4,255],[5,257],[5,261],[6,138],[6,254],[6,358],[8,113],[8,297],[9,221],[9,285],[10,55],[10,228],[10,293],[10,357],[11,47],[11,240],[11,270],[11,346],[12,131],[12,288],[12,337],[13,253],[14,238],[14,291],[15,268],[15,292],[16,70],[17,225],[17,335],[18,141],[18,281],[18,296],[18,320],[19,17],[19,243],[19,275],[19,284],[19,286],[20,102],[20,168],[20,298],[20,321],[20,327],[21,126],[21,262],[21,273],[22,119],[23,261],[23,287],[24,144],[24,286],[24,307],[25,255],[25,257],[26,350],[27,276],[27,278],[27,301],[28,280],[28,282],[29,40],[30,30],[30,87],[30,259],[30,338],[31,117],[31,276],[31,289],[31,323],[32,285],[33,66],[33,120],[33,277],[33,280],[33,311],[33,336],[34,248],[34,278],[34,291],[34,312],[35,154],[35,360],[36,78],[37,68],[37,299],[37,328],[37,338],[38,358],[39,137],[39,260],[40,314],[41,20],[41,150],[42,12],[42,55],[42,307],[43,110],[44,45],[44,83],[44,107],[44,238],[44,245],[44,292],[45,238],[45,308],[46,57],[46,312],[47,268],[48,205],[48,272],[48,276],[48,284],[48,315],[49,21],[49,205],[49,306],[50,272],[50,314],[51,40],[51,246],[51,249],[51,329],[51,333],[51,339],[51,359],[51,362],[52,6],[53,19],[53,22],[53,81],[53,276],[53,346],[54,47],[54,121],[54,163],[54,165],[54,357],[55,34],[55,36],[55,298],[56,269],[57,342],[58,253],[60,28],[60,335],[62,77],[62,295],[63,261],[64,125],[64,180],[65,104],[65,125],[66,86],[66,122],[66,130],[66,244],[66,345],[67,313],[67,317],[68,310],[69,25],[69,256],[69,263],[69,283],[69,290],[69,296],[70,129],[70,281],[70,341],[71,2],[71,61],[71,88],[71,187],[71,265],[71,270],[72,259],[72,284],[73,69],[73,110],[73,265],[73,325],[74,15],[74,78],[74,270],[75,58],[76,183],[76,333],[76,347],[77,163],[77,269],[77,305],[78,255],[78,330],[78,349],[78,351],[79,18],[79,70],[80,152],[80,257],[80,259],[80,290],[80,319],[81,107],[81,248],[82,18],[82,307],[82,330],[83,243],[83,325],[84,79],[84,109],[84,121],[84,314],[85,38],[85,183],[85,244],[87,76],[87,271],[87,282],[87,349]],[[1,257],[1,291],[1,340],[2,55],[2,234],[2,305],[3,17],[3,23],[3,235],[3,283],[4,159],[4,250],[5,8],[5,136],[5,302],[6,157],[6,169],[7,271],[7,283],[7,320],[8,103],[8,345],[9,241],[9,244],[9,315],[10,68],[10,97],[10,136],[10,218],[10,268],[10,287],[11,144],[11,257],[11,312],[11,312],[13,277],[13,333],[13,336],[13,359],[14,113],[14,258],[14,277],[14,352],[15,262],[15,280],[15,303],[16,277],[16,283],[17,4],[17,84],[17,276],[17,282],[17,305],[18,290],[18,334],[19,242],[19,278],[19,337],[20,117],[20,266],[20,313],[20,321],[21,78],[21,98],[21,264],[21,348],[22,284],[22,332],[22,362],[23,112],[23,207],[24,182],[24,221],[25,226],[26,120],[26,148],[26,243],[26,294],[26,311],[27,93],[28,48],[29,71],[29,114],[29,115],[29,263],[29,267],[29,287],[29,300],[29,352],[30,255],[31,54],[31,298],[32,24],[32,248],[32,271],[32,297],[33,321],[33,353],[34,247],[34,260],[35,29],[35,93],[35,169],[35,281],[35,303],[36,345],[37,349],[37,355],[37,358],[38,113],[38,214],[39,23],[39,84],[39,298],[39,309],[40,79],[40,287],[41,154],[41,264],[43,245],[43,279],[43,304],[43,307],[45,69],[45,224],[45,224],[45,281],[47,88],[47,131],[47,353],[48,238],[49,270],[49,274],[49,337],[50,240],[50,246],[50,281],[51,286],[51,319],[51,346],[52,173],[52,343],[53,45],[53,205],[54,105],[54,260],[54,329],[55,87],[55,117],[55,240],[56,343],[57,276],[58,187],[58,270],[58,280],[58,351],[59,290],[60,134],[60,284],[60,304],[61,5],[61,246],[61,271],[62,46],[62,355],[63,333],[64,18],[64,208],[64,351],[65,295],[65,349],[66,340],[67,266],[68,301],[69,113],[69,295],[71,178],[71,247],[71,355],[72,86],[72,99],[72,158],[72,251],[72,302],[72,319],[73,271],[74,124],[74,340],[77,72],[78,21],[78,263],[78,337],[79,33],[79,84],[79,87],[79,268],[80,95],[80,114],[80,152],[80,243],[80,288],[80,329],[83,276],[84,261],[85,4],[85,299],[86,7],[86,94],[86,256],[86,272],[86,288],[87,124],[87,355]]],"place":2,"curves":{"seasonal":[0.0253,0.0493,0.072,0.0931,0.1129,0.1318,0.1494,0.1659,0.1822,0.1975,0.2121,0.2254,0.2383,0.2507,0.2627,0.2739,0.285,0.2955,0.3051,0.315,0.3242,0.333,0.3412,0.3492,0.3571,0.3646,0.3717,0.3785,0.3854,0.3922,0.3986,0.4045,0.4102,0.4159,0.4216,0.4267,0.4317,0.4371,0.4422,0.447,0.4514,0.4561,0.4606,0.4649,0.4687,0.4729,0.4767,0.4808,0.4845,0.4881,0.4915,0.495,0.4985,0.5018,0.5049,0.5077,0.5107,0.5137,0.5164,0.5191],"constant":[0.018,0.0353,0.051,0.0668,0.0816,0.0961,0.1099,0.1237,0.1372,0.1494,0.1614,0.1731,0.1847,0.1958,0.2065,0.2164,0.2264,0.2359,0.2454,0.2547,0.2636,0.2722,0.2807,0.289,0.297,0.3046,0.3121,0.3192,0.3263,0.3334,0.3401,0.3468,0.3532,0.3595,0.3655,0.3717,0.3773,0.3828,0.3881,0.3934,0.3986,0.4036,0.4081,0.4132,0.418,0.4225,0.4269,0.4312,0.4354,0.4393,0.4433,0.447,0.451,0.4548,0.4585,0.4622,0.466,0.4694,0.4728,0.4761],"record":[0.0,0.0795,0.1136,0.1364,0.1705,0.1705,0.1932,0.2159,0.2159,0.2273,0.2386,0.2614,0.2955,0.2955,0.3068,0.3182,0.3182,0.3182,0.3182,0.3182,0.3409,0.3409,0.3523,0.3636,0.3636,0.375,0.3864,0.3864,0.3864,0.3977,0.3977,0.3977,0.3977,0.3977,0.3977,0.3977,0.4091,0.4091,0.4091,0.4091,0.4205,0.4205,0.4318,0.4432,0.4432,0.4432,0.4432,0.4432,0.4545,0.4545,0.4545,0.4545,0.4773,0.4773,0.4886,0.4886,0.4886,0.5,0.5,0.5114]},"usual":[[0.0,0.0568],[0.0114,0.0909],[0.0341,0.125],[0.0455,0.1477],[0.0568,0.1705],[0.0795,0.1932],[0.0909,0.2159],[0.1023,0.2386],[0.1136,0.25],[0.125,0.2727],[0.1477,0.2841],[0.1591,0.2955],[0.1705,0.3182],[0.1818,0.3295],[0.1818,0.3409],[0.1932,0.3523],[0.2045,0.3636],[0.2159,0.375],[0.2273,0.3864],[0.2386,0.3977],[0.2386,0.4091],[0.25,0.4205],[0.2614,0.4205],[0.2614,0.4318],[0.2727,0.4432],[0.2841,0.4545],[0.2841,0.4545],[0.2955,0.4659],[0.2955,0.4659],[0.3068,0.4773],[0.3182,0.4886],[0.3182,0.4886],[0.3295,0.5],[0.3295,0.5],[0.3409,0.5114],[0.3409,0.5114],[0.3409,0.5227],[0.3523,0.5227],[0.3523,0.5341],[0.3636,0.5341],[0.3636,0.5341],[0.3636,0.5455],[0.375,0.5455],[0.375,0.5568],[0.3864,0.5568],[0.3864,0.5568],[0.3864,0.5682],[0.3977,0.5682],[0.3977,0.5682],[0.3977,0.5795],[0.4091,0.5795],[0.4091,0.5795],[0.4091,0.5909],[0.4091,0.5909],[0.4205,0.5909],[0.4205,0.5909],[0.4205,0.6023],[0.4318,0.6023],[0.4318,0.6023],[0.4318,0.6023]]}`);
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


const dice = (seed) => { let a = seed; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; };
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const rateAt = (b, t) => { let s = b[0]; for (let k = 1; 2 * k < b.length; k++) s += b[2 * k - 1] * Math.cos(TURN * k * t) + b[2 * k] * Math.sin(TURN * k * t); return Math.exp(s); };
const dayName = (d) => { const n = ((Math.floor(d) % 365) + 365) % 365, m = CUMUL.findIndex((v) => v > n) - 1; return `${n - CUMUL[m] + 1} ${MONTHS[m]}`; };
const monthTicks = (W) => MONTHS.map((m, i) => [(CUMUL[i] + CUMUL[i + 1]) / 730, W < 480 ? m[0] : m.slice(0, 3)]);
const arrows = (svg, move) => { svg.setAttribute("tabindex", "0"); svg.addEventListener("keydown", (e) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); move(d); } }); };
// ---- made storms for València: storms and the seasonal rate are always f4, the constant rate f1
const BETA = DATA.beta, TURN = 2 * Math.PI, CUMUL = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
const DAYS = range(0, 1, 1 / 73), SUM = [0]; for (let i = 0; i < 365; i++) SUM.push(SUM[i] + rateAt(BETA, (i + 0.5) / 365) / 365);
const TOTAL = SUM[365], until = (t) => { const x = clamp(t, 0, 1) * 365, i = Math.min(364, Math.floor(x)); return SUM[i] + (x - i) * (SUM[i + 1] - SUM[i]); };
const back = (y) => { const i = clamp(SUM.findIndex((v) => v > y) - 1, 0, 364); return (i + (y - SUM[i]) / (SUM[i + 1] - SUM[i])) / 365; };
const poisson = (u, mean) => { let n = 0, p = Math.exp(-mean), c = p, v = u(); while (v > c && n < 400) { n += 1; p *= mean / n; c += p; } return n; };
const plural = (n, one) => `${n === 0 ? "no" : n} ${one}${n === 1 ? "" : "s"}`;

// ---- inversion: points on the clock, read back on the calendar
function inversion(box, alt) {
  const u = dice(11); let points = [], years = 1; const tools = spaced(box);
  const p = plot(box, alt, (W) => {
    const H = 350, f = frame(W, H, [0, 1], [0, TOTAL], { yticks: [], left: 40, bottom: 52, xticks: [], x: " ", y: "the clock: storms expected since 1 January" }), x0 = H - f.B, few = points.length < 40; let s = f.s;
    for (const v of [0, 1, 2]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 20, f.Y(v) + 4, String(v), "end");
    for (const [v, w] of monthTicks(W)) s += text(f.X(v), x0 + 28, w); s += text((f.L + W) / 2, H - 4, "time of the year"); s += line(path(DAYS.map(f.X), DAYS.map((t) => f.Y(until(t)))), "ink", 2);
    for (const y of points) { const X = f.X(back(y)), Y = f.Y(y); if (few) s += line(`M${f.L} ${Y.toFixed(1)}H${X.toFixed(1)}V${x0}`, "f4", 1.2, 'stroke-dasharray="3 3" opacity="0.8"') + dot(X, Y, "f4", 3); s += `<path d="M${f.L - 14} ${Y.toFixed(1)}h9M${X.toFixed(1)} ${x0 + 3}v9" stroke="var(--f4)" stroke-width="${few ? 2.4 : 1}" opacity="${few ? 1 : 0.55}"/>`; } return [H, s];
  });
  const out = quiet(box); key(box, [["ink", "the clock of the season"], ["f4", "ticks: made storms, on the clock and on the calendar", "band"]]);
  const go = (n) => { years = n; points = []; for (let i = 0; i < n; i++) for (let k = poisson(u, TOTAL); k > 0; k--) points.push(u() * TOTAL); points.sort((a, b) => a - b); p.redraw(); const days = points.map((y) => dayName(back(y) * 365)); if (n > 1) say(out, `${n} years: `, [plural(points.length, "storm")], ". They're spread evenly up the side, and crowded in autumn along the bottom."); else say(out, "One year: ", [plural(points.length, "storm")], days.length ? `, on ${days.length > 1 ? days.slice(0, -1).join(", ") + " and " + days[days.length - 1] : days[0]}.` : `. That happens in one year out of ${Math.round(Math.exp(TOTAL))}.`); };
  button(tools, "Another year", () => go(1)); button(tools, `${DATA.years} years`, () => go(DATA.years)); do go(1); while (points.length !== 3);
}

// ---- thinning: darts under a ceiling
function darts(box, alt) {
  const TOP = 12, u = dice(3), all = Array.from({ length: Math.round(TOP * DATA.years) }, () => [u(), u() * TOP]), top = slider(make("div", box, "tools"), "Ceiling", 3, TOP, 0.1, Math.round(DATA.peak * DATA.spare * 10) / 10, (v) => `${num(v)} storms a year`);
  const p = plot(box, alt, (W) => {
    const H = 330, c = top.value, f = frame(W, H, [0, 1], [0, TOP + 0.4], { yticks: [0, 3, 6, 9, 12], left: 24, xticks: monthTicks(W), x: "time of the year", y: "rate, storms a year" }); let s = f.s;
    s += fill(area(DAYS.map(f.X), DAYS.map(() => f.Y(0)), DAYS.map((t) => f.Y(Math.min(c, rateAt(BETA, t))))), "f4", 0.14); for (const [t, y] of all) if (y < c) s += y < rateAt(BETA, t) ? `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(y).toFixed(1)}" r="2.6" fill="var(--f4)"/>` : `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(y).toFixed(1)}" r="2" fill="none" stroke="var(--muted)" stroke-width="1"/>`;
    if (c < DATA.peak) s += fill(area(DAYS.map(f.X), DAYS.map((t) => f.Y(Math.min(c, rateAt(BETA, t)))), DAYS.map((t) => f.Y(rateAt(BETA, t)))), "f1", 0.35); return [H, s + line(path(DAYS.map(f.X), DAYS.map((t) => f.Y(rateAt(BETA, t)))), "ink", 2) + line(`M${f.X(0)} ${f.Y(c)}H${f.X(1)}`, "f1", 2.4)];
  });
  const out = quiet(box); key(box, [["f1", "the ceiling"], ["ink", "the seasonal rate"], ["f4", "kept", "dot"], ["muted", "thrown away", "dot"]]);
  const go = () => { top.put(); p.redraw(); const c = top.value, shot = all.filter((d) => d[1] < c), kept = shot.filter((d) => d[1] < rateAt(BETA, d[0])).length, under = DAYS.slice(0, -1).reduce((q, t) => q + Math.min(c, rateAt(BETA, t)), 0) / 73; if (c < DATA.peak) say(out, "The ceiling is too low. ", [`${num(100 * (1 - under / TOTAL), 0)} % of the storms`], " are missing, all of them in autumn, where the rate is higher than the ceiling."); else say(out, `${shot.length} darts for ${DATA.years} years, and ${kept} are kept. On average it's `, [`${num((100 * TOTAL) / c, 0)} %`], "."); };
  top.input.oninput = go; go();
}

// ---- the months, made in four ways
function months(box, alt) {
  const NAMES = { inversion: "Inversion", thinning: "Thinning", low: "Low ceiling", coarse: "Coarse clock" }; let which = "inversion", show = false; const pick = choose(box, Object.entries(NAMES), which, (k) => { which = k; if (show) go(); });
  const p = plot(box, alt, (W) => {
    const H = 290, f = frame(W, H, [0, 1], [0, 0.6], { yticks: [0, 0.2, 0.4, 0.6], digits: 1, left: 30, xticks: monthTicks(W), x: "month", y: "storms a year in this month" }); let s = f.s;
    MONTHS.forEach((_, i) => { const a = f.X(i / 12 + 0.008), b = f.X((i + 1) / 12 - 0.008), v = DATA.months[which][i], e = f.Y(DATA.exact[i]); s += `<rect x="${a.toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${(b - a).toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)" opacity="0.45"/>` + line(`M${a.toFixed(1)} ${e.toFixed(1)}H${b.toFixed(1)}`, "ink", 2.4); }); return [H, s];
  });
  const out = quiet(box); key(box, [["f4", "made storms", "band"], ["ink", "what the rate expects"]]);
  const go = () => { p.redraw(); const off = DATA.exact.map((e, i) => 100 * (DATA.months[which][i] / e - 1)), i = off.reduce((b, v, k) => (Math.abs(v) > Math.abs(off[b]) ? k : b), 0), v = off[i], sum = (a) => a.reduce((x, y) => x + y, 0), whole = 100 * (sum(DATA.months[which]) / sum(DATA.exact) - 1); const size = `${num(Math.abs(v), Math.abs(v) < 10 ? 1 : 0)} %`; say(out, { inversion: "Right in every month. The largest difference is ", thinning: "Right in every month. The largest difference is ", low: `A ceiling at ${num(DATA.low, 0)}, below the peak of ${num(DATA.peak)}. ${MONTHS[i]} has `, coarse: `A clock with ${DATA.coarse} steps. ${MONTHS[i]} has ` }[which], [size], which === "inversion" || which === "thinning" ? `, in ${MONTHS[i]}.` : ` too ${v < 0 ? "few" : "many"}, and the whole year ${Math.abs(whole) < 1 ? "is right" : `${num(Math.abs(whole), 0)} % too ${whole < 0 ? "few" : "many"}`}.`); };
  show = true; pick();
}

// ---- which one is real?
function lineup(box, alt) {
  let chosen = null, spots = [];
  const p = plot(box, alt, (W) => {
    const w = (W - 14) / 2, h = 190, H = 2 * h + 34; let s = ""; spots = [];
    DATA.records.forEach((r, n) => { const x = (n % 2) * (w + 14), y = Math.floor(n / 2) * (h + 24) + 16, real = n === DATA.place, edge = chosen === null ? "var(--rule)" : real ? "var(--f4)" : n === chosen ? "var(--f1)" : "var(--rule)"; spots.push([x, y, w, h]);
      s += text(x + 2, y - 5, "ABCD"[n] + (chosen !== null && real ? ": the real one" : ""), "start") + `<rect x="${x + 1}" y="${y}" width="${(w - 2).toFixed(1)}" height="${h - 8}" fill="var(--panel)" stroke="${edge}" stroke-width="${edge === "var(--rule)" ? 1 : 2.6}"/>`;
      for (const [q, d] of r) s += `<circle cx="${(x + 6 + ((w - 12) * (d + 0.5)) / 365).toFixed(1)}" cy="${(y + 5 + ((h - 18) * (q + 0.5)) / DATA.years).toFixed(1)}" r="1.7" fill="var(--f4)" opacity="0.85"/>`; }); return [H, s];
  });
  const tools = spaced(box), out = quiet(box); say(out, `Each box has ${DATA.years} years from top to bottom, and January to December from left to right. ${DATA.records.length - 1} are made. Which one is València?`);
  const go = (n) => { chosen = n; p.redraw(); const c = DATA.records.map((r) => r.length); say(out, n === DATA.place ? "Yes, " : "No, ", [`${"ABCD"[DATA.place]} is the real one`], `, with ${c[DATA.place]} storms. The others have ${c.filter((_, i) => i !== DATA.place).join(", ").replace(/, (\d+)$/, " and $1")}.`); };
  DATA.records.forEach((_, n) => button(tools, "ABCD"[n], () => go(n))); p.svg.addEventListener("click", (e) => { const [x, y] = at(p.svg, e), n = spots.findIndex(([a, b, w, h]) => x >= a && x <= a + w && y >= b && y <= b + h); if (n >= 0) go(n); });
}

// ---- two storms close together
function close(box, alt) {
  const C = DATA.curves, N = C.seasonal.length, ds = range(1, N, 1); let d = 7, f;
  const p = plot(box, alt, (W) => {
    const H = 300; f = frame(W, H, [0, N], [0, 0.66], { yticks: [], left: 40, xticks: range(0, N, 10).map((v) => [v, v]), x: "days between the two storms, at most", y: "share of the years" }); let s = f.s; for (const v of [0, 0.2, 0.4, 0.6]) s += `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(v)}" y2="${f.Y(v)}" stroke="var(--rule)"/>` + text(f.L - 6, f.Y(v) + 4, `${num(100 * v, 0)} %`, "end");
    s += fill(area(ds.map(f.X), DATA.usual.map((v) => f.Y(v[0])), DATA.usual.map((v) => f.Y(v[1]))), "f4") + line(path(ds.map(f.X), C.constant.map(f.Y)), "f1", 2.2) + line(path(ds.map(f.X), C.seasonal.map(f.Y)), "f4", 2.6); ds.forEach((k, i) => { s += `<circle cx="${f.X(k).toFixed(1)}" cy="${f.Y(C.record[i]).toFixed(1)}" r="2.2" fill="var(--ink)"/>`; });
    return [H, s + line(`M${f.X(d)} ${H - f.B}V${f.T}`, "ink", 1.2, 'stroke-dasharray="3 3"') + dot(f.X(d), f.Y(C.seasonal[d - 1]), "f4", 5)];
  });
  const out = quiet(box); key(box, [["f4", "the seasonal rate"], ["f4", `usual for ${DATA.years} years`, "band"], ["f1", "the constant rate"], ["ink", "the record", "dot"]]);
  const go = () => { p.redraw(); const v = (c) => `${num(100 * c[d - 1], 0)} %`; say(out, `Two storms within ${plural(d, "day")}: `, [`${v(C.seasonal)} of the years`], `. In the record it's ${v(C.record)}, and the constant rate says ${v(C.constant)}.`); };
  hover(p.svg, (x) => { d = clamp(Math.round(f.back(x)), 1, N); go(); }, () => {}); arrows(p.svg, (k) => { d = clamp(d + k, 1, N); go(); }); go();
}

const FIGURES = { inversion, darts, months, lineup, close };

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
