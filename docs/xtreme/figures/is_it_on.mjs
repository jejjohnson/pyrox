// The figures of 'xev_is_it_on.md': written by geobench's reports/xev-permian-looks/draw.py.
const DATA = JSON.parse(`{"shown":[{"source":133,"days":[1.0394,1.0465,1.1382,1.1439,7.1252,13.019,13.0258,13.1023,15.081,15.0867,17.0212,17.0277],"seen":[1,1,1,1,0,1,1,1,1,1,1,1],"wind":[1.3,1.6,2.3,2.4,8.5,2.9,2.3,2.0,1.9,2.1,1.1,1.5],"curve":[[1.0394,1.0],[1.0404,0.978],[1.0414,0.9605],[1.0424,0.9466],[1.0435,0.9355],[1.0445,0.9266],[1.0455,0.9194],[1.0465,0.9136],[1.0465,1.0],[1.0596,0.9566],[1.0727,0.9453],[1.0858,0.9368],[1.0989,0.9296],[1.112,0.9233],[1.1251,0.9177],[1.1382,0.9126],[1.1382,1.0],[1.139,0.9983],[1.1398,0.9967],[1.1406,0.9954],[1.1414,0.9942],[1.1423,0.9931],[1.1431,0.9922],[1.1439,0.9913],[1.1439,1.0],[1.9984,0.8444],[2.8528,0.802],[3.7073,0.7767],[4.5618,0.7592],[5.4162,0.7467],[6.2707,0.7375],[7.1252,0.7306],[7.1252,0.6214],[7.9672,0.6428],[8.8091,0.644],[9.6511,0.6437],[10.4931,0.6429],[11.335,0.6419],[12.177,0.6408],[13.019,0.6397],[13.019,1.0],[13.02,0.9978],[13.0209,0.9959],[13.0219,0.9943],[13.0229,0.9929],[13.0238,0.9917],[13.0248,0.9906],[13.0258,0.9896],[13.0258,1.0],[13.0367,0.9879],[13.0476,0.9817],[13.0586,0.9766],[13.0695,0.9723],[13.0805,0.9684],[13.0914,0.965],[13.1023,0.9619],[13.1023,1.0],[13.385,0.9418],[13.6677,0.9194],[13.9503,0.9057],[14.233,0.8962],[14.5156,0.889],[14.7983,0.883],[15.081,0.8779],[15.081,1.0],[15.0818,0.9994],[15.0826,0.9989],[15.0834,0.9985],[15.0843,0.9981],[15.0851,0.9977],[15.0859,0.9974],[15.0867,0.9971],[15.0867,1.0],[15.3631,0.9747],[15.6394,0.9634],[15.9158,0.9554],[16.1921,0.949],[16.4685,0.9436],[16.7448,0.939],[17.0212,0.9348],[17.0212,1.0],[17.0221,0.9991],[17.023,0.9982],[17.024,0.9975],[17.0249,0.9969],[17.0258,0.9963],[17.0268,0.9958],[17.0277,0.9954],[17.0277,1.0],[17.4563,0.9622],[17.8848,0.9518],[18.3134,0.9453],[18.742,0.9404],[19.1706,0.9363],[19.5991,0.9328],[20.0277,0.9297]],"duty":[0.596,0.639,0.674,0.677,0.62,0.787,0.786,0.802,0.852,0.853,0.878,0.879]},{"source":146,"days":[1.059,1.0646,7.0829,12.0755,12.0819,13.0004,13.0063,13.0956,15.0988,15.1055,17.04,17.046],"seen":[1,1,1,1,1,1,1,1,0,0,0,0],"wind":[1.8,1.8,6.7,3.2,3.0,3.1,3.0,2.3,2.7,3.1,1.6,1.8],"curve":[[1.059,1.0],[1.0598,0.9821],[1.0606,0.9672],[1.0614,0.9548],[1.0622,0.9445],[1.063,0.9358],[1.0638,0.9285],[1.0646,0.9224],[1.0646,1.0],[1.9244,0.794],[2.7841,0.7527],[3.6439,0.7287],[4.5036,0.7122],[5.3634,0.7005],[6.2231,0.6919],[7.0829,0.6854],[7.0829,1.0],[7.7961,0.8856],[8.5094,0.8643],[9.2226,0.8525],[9.9358,0.844],[10.6491,0.8375],[11.3623,0.8323],[12.0755,0.8281],[12.0755,1.0],[12.0765,0.9975],[12.0774,0.9953],[12.0783,0.9934],[12.0792,0.9918],[12.0801,0.9904],[12.081,0.9891],[12.0819,0.988],[12.0819,1.0],[12.2131,0.9592],[12.3443,0.9484],[12.4756,0.9411],[12.6068,0.9356],[12.738,0.9314],[12.8692,0.928],[13.0004,0.9253],[13.0004,1.0],[13.0013,0.9988],[13.0021,0.9977],[13.0029,0.9968],[13.0038,0.996],[13.0046,0.9953],[13.0054,0.9946],[13.0063,0.994],[13.0063,1.0],[13.019,0.9916],[13.0318,0.9876],[13.0446,0.9845],[13.0573,0.982],[13.0701,0.9799],[13.0828,0.9782],[13.0956,0.9767],[13.0956,1.0],[13.3818,0.9677],[13.6679,0.9586],[13.9541,0.9527],[14.2403,0.9484],[14.5265,0.9449],[14.8126,0.9419],[15.0988,0.9393],[15.0988,0.7579],[15.0998,0.7606],[15.1007,0.7628],[15.1017,0.7648],[15.1026,0.7665],[15.1036,0.7681],[15.1045,0.7694],[15.1055,0.7707],[15.1055,0.4625],[15.3818,0.6294],[15.6582,0.6662],[15.9345,0.6856],[16.2109,0.6971],[16.4872,0.7048],[16.7636,0.7104],[17.04,0.7149],[17.04,0.249],[17.0408,0.2514],[17.0417,0.2536],[17.0425,0.2555],[17.0434,0.2573],[17.0443,0.2589],[17.0451,0.2604],[17.046,0.2619],[17.046,0.0508],[17.4746,0.2353],[17.9031,0.2891],[18.3317,0.3199],[18.7603,0.3418],[19.1888,0.3592],[19.6174,0.3736],[20.046,0.3858]],"duty":[0.596,0.637,0.786,0.851,0.856,0.876,0.876,0.879,0.834,0.755,0.602,0.532]},{"source":124,"days":[1.027,1.0336,1.1256,1.1315,7.9977,13.0318,13.0381,15.0174,15.0232,15.0744,16.9929,17.0084,17.0147],"seen":[1,1,1,1,0,0,0,1,0,0,0,0,0],"wind":[1.7,1.2,1.9,2.4,5.2,2.4,2.3,1.5,1.3,1.8,2.1,1.4,1.4],"curve":[[1.027,1.0],[1.028,0.9794],[1.0289,0.9629],[1.0298,0.9494],[1.0308,0.9385],[1.0317,0.9297],[1.0326,0.9224],[1.0336,0.9165],[1.0336,1.0],[1.0467,0.9587],[1.0599,0.9474],[1.073,0.9388],[1.0862,0.9316],[1.0993,0.9252],[1.1125,0.9196],[1.1256,0.9145],[1.1256,1.0],[1.1265,0.9988],[1.1273,0.9977],[1.1282,0.9967],[1.129,0.9958],[1.1299,0.995],[1.1307,0.9943],[1.1315,0.9935],[1.1315,1.0],[2.1124,0.8382],[3.0933,0.7942],[4.0742,0.7682],[5.0551,0.7509],[6.0359,0.7388],[7.0168,0.7301],[7.9977,0.7236],[7.9977,0.43],[8.7169,0.481],[9.436,0.4922],[10.1552,0.4981],[10.8743,0.5019],[11.5935,0.5046],[12.3126,0.5065],[13.0318,0.5078],[13.0318,0.1372],[13.0327,0.1381],[13.0336,0.1388],[13.0345,0.1395],[13.0354,0.1401],[13.0363,0.1407],[13.0372,0.1412],[13.0381,0.1418],[13.0381,0.0298],[13.3208,0.1004],[13.6036,0.1298],[13.8864,0.1474],[14.1691,0.1595],[14.4519,0.1687],[14.7346,0.1761],[15.0174,0.1824],[15.0174,1.0],[15.0182,0.9982],[15.0191,0.9965],[15.0199,0.9949],[15.0207,0.9934],[15.0216,0.9919],[15.0224,0.9906],[15.0232,0.9892],[15.0232,0.9319],[15.0305,0.9299],[15.0378,0.924],[15.0451,0.9177],[15.0525,0.9116],[15.0598,0.9057],[15.0671,0.9],[15.0744,0.8945],[15.0744,0.6456],[15.3484,0.6333],[15.6225,0.5965],[15.8966,0.5734],[16.1707,0.557],[16.4447,0.5445],[16.7188,0.5343],[16.9929,0.5257],[16.9929,0.1938],[16.9951,0.2007],[16.9973,0.2059],[16.9995,0.2099],[17.0017,0.2132],[17.0039,0.216],[17.0062,0.2186],[17.0084,0.221],[17.0084,0.0425],[17.0093,0.0455],[17.0102,0.0482],[17.0111,0.0506],[17.012,0.0528],[17.0129,0.0548],[17.0138,0.0567],[17.0147,0.0584],[17.0147,0.0099],[17.4433,0.2052],[17.8719,0.2519],[18.3005,0.2702],[18.729,0.2795],[19.1576,0.2856],[19.5862,0.2901],[20.0147,0.2937]],"duty":[0.596,0.64,0.673,0.675,0.512,0.319,0.264,0.478,0.48,0.458,0.37,0.322,0.31]},{"source":266,"days":[1.0774,1.0845,7.0399,7.0536,12.0628,12.9886,13.0777,13.0838,15.1178,15.1236,17.0579,17.0642],"seen":[0,0,1,0,0,0,0,0,0,0,0,0],"wind":[1.7,1.7,5.6,4.8,3.3,3.0,2.4,2.2,3.4,3.9,2.1,2.4],"curve":[[1.0774,0.0275],[1.0784,0.0314],[1.0794,0.0346],[1.0804,0.0371],[1.0815,0.0391],[1.0825,0.0407],[1.0835,0.0419],[1.0845,0.043],[1.0845,0.0065],[1.9353,0.0566],[2.7861,0.0646],[3.6369,0.0692],[4.4876,0.0724],[5.3384,0.0747],[6.1892,0.0764],[7.0399,0.0776],[7.0399,1.0],[7.0419,0.9105],[7.0438,0.8532],[7.0458,0.8162],[7.0477,0.7918],[7.0497,0.7754],[7.0516,0.7641],[7.0536,0.7559],[7.0536,0.5084],[7.7692,0.3464],[8.4848,0.2972],[9.2004,0.2696],[9.916,0.2508],[10.6316,0.2375],[11.3472,0.2279],[12.0628,0.221],[12.0628,0.066],[12.1951,0.1085],[12.3273,0.1155],[12.4596,0.1203],[12.5918,0.1238],[12.7241,0.1264],[12.8563,0.1284],[12.9886,0.13],[12.9886,0.0343],[13.0013,0.0614],[13.014,0.0647],[13.0268,0.0665],[13.0395,0.068],[13.0522,0.0693],[13.065,0.0705],[13.0777,0.0716],[13.0777,0.0152],[13.0786,0.0202],[13.0795,0.0244],[13.0803,0.0277],[13.0812,0.0305],[13.0821,0.0328],[13.0829,0.0347],[13.0838,0.0363],[13.0838,0.0068],[13.3744,0.0598],[13.6649,0.0708],[13.9555,0.0773],[14.2461,0.0816],[14.5366,0.0848],[14.8272,0.0873],[15.1178,0.0894],[15.1178,0.0246],[15.1186,0.0287],[15.1194,0.032],[15.1203,0.0347],[15.1211,0.037],[15.1219,0.0389],[15.1227,0.0404],[15.1236,0.0417],[15.1236,0.0143],[15.3999,0.055],[15.6762,0.0635],[15.9526,0.0687],[16.2289,0.0723],[16.5052,0.075],[16.7816,0.0772],[17.0579,0.0791],[17.0579,0.0135],[17.0588,0.0183],[17.0597,0.0221],[17.0606,0.0252],[17.0615,0.0278],[17.0624,0.0298],[17.0633,0.0315],[17.0642,0.0329],[17.0642,0.0065],[17.4928,0.0525],[17.9214,0.0609],[18.3499,0.0658],[18.7785,0.0692],[19.2071,0.0718],[19.6356,0.0739],[20.0642,0.0756]],"duty":[0.099,0.087,0.24,0.19,0.141,0.117,0.108,0.105,0.096,0.094,0.087,0.085]}],"empties":{"n":8,"winds":[2.0,8.0],"once":[[0.8713,0.5395,0.2288,0.113,0.077,0.0629,0.0558,0.0514,0.0483],[0.8713,0.7595,0.6429,0.5356,0.4438,0.3683,0.3076,0.2592,0.2211]],"often":[[0.9844,0.8984,0.5918,0.2352,0.0938,0.0533,0.0395,0.0334,0.0301],[0.9856,0.9347,0.8103,0.6153,0.418,0.2766,0.1932,0.1471,0.1207]]},"rules":[{"key":"usual","name":"the usual share of all sources","ours":false,"square":0.24977091891478273,"parts":[0.25307047314726944,0.2499028856165682,0.247762069605754,0.24870059849491932],"less":[0.30649577376968173,0.2663055228021067,0.34647820828528747]},{"key":"share","name":"the share seen so far","ours":false,"square":0.1972599178556187,"parts":[0.19525780088788738,0.1960064270627784,0.20106664171420263,0.1964515144399295],"less":[0.12188350405977777,0.08369934250706751,0.16133273766827133]},{"key":"one","name":"one kind of chain","ours":true,"square":0.1929271999729116,"parts":[0.1873568614155316,0.18239815411512444,0.19261792249071938,0.20872112207427193],"less":[0.10216295120048946,0.07129516116730836,0.1332075655920583]},{"key":"last","name":"as in the last look","ours":false,"square":0.1867803335035221,"parts":[0.1793945647021006,0.18062132654826235,0.1951448540083921,0.19107873441205464],"less":[0.07261549110808496,0.03501489483764196,0.11008768671661402]},{"key":"two","name":"two kinds of chain","ours":true,"square":0.1771730969587693,"parts":[0.17320825262909073,0.17116712711197404,0.18243658750351852,0.18137793849235442],"less":[0.022327933359193475,0.007169756696336687,0.03760500092062282]},{"key":"many","name":"many kinds of chain","ours":true,"square":0.17321718785683196,"parts":[0.17475201755384553,0.1649853211366943,0.17500884025214536,0.1781923262801662],"less":[0.0,0.0,0.0]},{"key":"logistic","name":"a regression made for it","ours":false,"square":0.16954322276016823,"parts":[0.1650011554368768,0.16191905546287438,0.1755401601810022,0.17513223908932943],"less":[-0.021669784476497922,-0.054684228204086416,0.009936995437708864]}],"honest":[[0.05301976924921307,0.07009345794392523,214],[0.13164745244469386,0.1308411214953271,214],[0.23803203914614232,0.2803738317757009,214],[0.38653535562231556,0.397196261682243,214],[0.5386952274518197,0.602803738317757,214],[0.6547034081545449,0.6588785046728972,214],[0.7447165295755998,0.705607476635514,214],[0.8371054025149423,0.897196261682243,214]]}`);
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

// ---- is it on now? the chance f4, seen f4, empty looks hollow
const DATES = [[0, "30 Apr"], [6, "6 May"], [12, "12 May"], [17, "17 May"]];

// ---- four sources, followed from look to look
function now(box, alt) {
  let i = 0, spot = null, show = false, f; const D = DATA.shown, pick = choose(box, D.map((q, k) => [k, `${"ABCD"[k]}: ${q.seen.reduce((a, b) => a + b, 0)} of ${q.seen.length}`]), 0, (k) => { i = k; spot = null; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 300, q = D[i]; f = frame(W, H, [-0.4, 20.4], [-0.25, 1], { yticks: [], left: 46, top: 28, xticks: DATES, x: "2024", y: "chance that the source is on" }); return [H, f.s + rows(f, W, PERCENT) + line(path(q.curve.map((c) => f.X(c[0])), q.curve.map((c) => f.Y(c[1]))), "f4", 2) + q.days.map((d, k) => seenAt(f.X(d), f.Y(-0.13) + ((k % 2) * 9 - 4.5), q.seen[k], k === spot ? 6 : 4.4)).join("")]; });
  key(box, [["f4", "a look that saw a plume", "dot"], ["muted", "a look that saw nothing (hollow)", "dot"]]); const out = quiet(box), go = () => { p.redraw(); const q = D[i]; if (spot !== null) say(out, `Look ${spot + 1}, wind ${windy(q.wind[spot])}: ${q.seen[spot] ? "a plume" : "nothing"}. After it, the source is on for `, [pct(q.duty[spot])], " of its time, says the model."); else say(out, "At the end of the record the chance that it's on is ", [pct(q.curve[q.curve.length - 1][1])], ". Touch a look."); };
  hover(p.svg, (x) => { const q = D[i]; let best = 18; spot = null; q.days.forEach((d, k) => { const e = Math.abs(f.X(d) - x); if (e < best) { best = e; spot = k; } }); go(); }, () => { spot = null; go(); }); show = true; pick();
}

// ---- how many empty looks until we believe that it's off?
function empties(box, alt) {
  let who = "once", show = false; const E = DATA.empties, pick = choose(box, [["once", "Seen once"], ["often", `Seen ${E.n} times in a row`]], who, (k) => { who = k; if (show) go(); });
  const p = plot(box, alt, (W) => { const H = 300, f = frame(W, H, [0, E.n], [0, 1], { yticks: [], left: 46, top: 28, xticks: [0, 2, 4, 6, 8].map((v) => [v, v]), x: "looks in a row that saw nothing, an hour apart", y: "chance that the source is on an hour later" }); return [H, f.s + rows(f, W, PERCENT) + E[who].map((v, k) => line(path(v.map((_, j) => f.X(j)), v.map(f.Y)), ["f4", "f1"][k], 2.4) + v.map((q, j) => dot(f.X(j), f.Y(q), ["f4", "f1"][k], 4)).join("")).join("")]; });
  key(box, E.winds.map((w, k) => [["f4", "f1"][k], `wind ${windy(w)}`, "dot"])); const out = quiet(box), go = () => { p.redraw(); const v = E[who]; say(out, "An hour after the third empty look the source is on with a chance of ", [pct(v[0][3])], ` in calm air, and `, [pct(v[1][3])], ` in ${windy(E.winds[1])}.`); }; show = true; pick();
}

// ---- who forecasts the next look best?
function rules(box, alt) {
  const p = plot(box, alt, (W) => { const D = DATA.rules, H = 50 + 36 * D.length, f = frame(W, H, [0.15, 0.255], [D.length - 0.4, -0.7], { yticks: [], left: 12, xticks: [0.16, 0.18, 0.2, 0.22, 0.24].map((v) => [v, num(v, 2)]), x: "Brier score of the next look (small is good)", y: " " }); let s = f.s; D.forEach((q, i) => { const y = f.Y(i) + 7, c = q.ours ? "f4" : "muted"; s += label(14, y - 10, q.name) + across(f.X(Math.min(...q.parts)), f.X(Math.max(...q.parts)), y, c, 1.6) + dot(f.X(q.square), y, c, 5.5); }); return [H, s]; });
  key(box, [["f4", "chains", "dot"], ["muted", "simple rules", "dot"]]); const many = DATA.rules.find((q) => q.key === "many"), last = DATA.rules.find((q) => q.key === "last"); say(quiet(box), "Many kinds of chain are ", [`${num(100 * last.less[0], 1)} % better`], ` than "as in the last look" (${num(100 * last.less[1], 0)} to ${num(100 * last.less[2], 0)}). Thin lines: the four parts of the basin.`);
}

// ---- does a chance of 70 % come true in 70 % of the cases?
function honest(box, alt) {
  let spot = null, f; const p = plot(box, alt, (W) => { const H = Math.min(W, 340); f = frame(W, H, [0, 1], [0, 1], { yticks: [], left: 46, top: 28, xticks: PERCENT, x: "chance that was forecast", y: "share of these looks that saw a plume" }); return [H, f.s + rows(f, W, PERCENT) + line(`M${f.X(0)} ${f.Y(0)}L${f.X(1)} ${f.Y(1)}`, "muted", 1.2, dashed) + DATA.honest.map(([a, b, n], i) => { const e = 1.645 * Math.sqrt((b * (1 - b)) / n); return span(f.X(a), f.Y(Math.max(0, b - e)), f.Y(Math.min(1, b + e)), "f4", 2) + dot(f.X(a), f.Y(b), i === spot ? "f1" : "f4", 5.5); }).join("")]; });
  const out = quiet(box), go = () => { p.redraw(); const i = spot ?? DATA.honest.length - 1, [a, b, n] = DATA.honest[i]; say(out, `${n} looks had a chance of about `, [pct(a)], ", and ", [pct(b)], " of them saw a plume."); }; hover(p.svg, (x) => { const v = f.back(x); spot = DATA.honest.reduce((q, r, i, all) => (Math.abs(r[0] - v) < Math.abs(all[q][0] - v) ? i : q), 0); go(); }, () => { spot = null; go(); }); go();
}

const FIGURES = { now, empties, rules, honest };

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
