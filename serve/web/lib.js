// Shared helpers: the API key, requests to the server, DOM building, number formats and sparklines.

const KEY = "tintero.key";
export const getKey = () => localStorage.getItem(KEY) || "";
export const setKey = (k) => (k ? localStorage.setItem(KEY, k) : localStorage.removeItem(KEY));

export function headers(extra = {}) {
  const k = getKey();
  return k ? {...extra, Authorization: `Bearer ${k}`} : extra;
}

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

// Paths are relative ("metrics", "v1/chat/completions"), so the page works behind a proxy that adds a prefix.
export async function api(path, {method = "GET", body, signal} = {}) {
  const init = {method, signal, headers: headers(body !== undefined ? {"Content-Type": "application/json"} : {})};
  if (body !== undefined) init.body = JSON.stringify(body);
  const r = await fetch(path, init);
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = null; }
  if (!r.ok) {
    const msg = (data && data.error && (data.error.message || data.error)) || text || `HTTP ${r.status}`;
    throw new ApiError(r.status, typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

// ---------------------------------------------------------------- state shared by the pages
export const S = {health: null, metrics: null, conn: "connecting", mcp: null, status: null, live: null, models: null};
const listeners = new Set();
export const onChange = (f) => { listeners.add(f); return () => listeners.delete(f); };
export const emit = () => listeners.forEach((f) => f());

// ---------------------------------------------------------------- DOM
export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k === "style") Object.assign(el.style, v);
      else if (k === "dataset") Object.assign(el.dataset, v);
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else if (v === true) el.setAttribute(k, "");
      else el.setAttribute(k, v);
    }
  }
  add(el, children);
  return el;
}
function add(el, children) {
  for (const c of children) {
    if (c === undefined || c === null || c === false) continue;
    if (Array.isArray(c)) add(el, c);
    else el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}
export const clear = (el) => { while (el.firstChild) el.firstChild.remove(); return el; };
export const setText = (el, t) => { const s = t === undefined || t === null ? "" : String(t); if (el.textContent !== s) el.textContent = s; };

export async function copy(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = h("textarea", {style: {position: "fixed", opacity: "0"}});
    t.value = text;
    document.body.append(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
  if (button) {
    const was = button.textContent;
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = was; }, 1200);
  }
}

// ---------------------------------------------------------------- numbers
const isNum = (x) => typeof x === "number" && Number.isFinite(x);
export const n1 = (x) => (isNum(x) ? x.toFixed(1) : "–");
export const int = (x) => (isNum(x) ? Math.round(x).toLocaleString("en-US") : "–");
export function tokens(x) {
  if (!isNum(x)) return "–";
  if (x >= 1e6) return (x / 1e6).toFixed(x >= 1e7 ? 0 : 1) + "M";
  if (x >= 1e4) return Math.round(x / 1e3) + "K";
  return Math.round(x).toLocaleString("en-US");
}
export function ctx(x) {
  if (!isNum(x)) return "–";
  return x >= 1024 && x % 1024 === 0 ? `${x / 1024}K` : tokens(x);
}
export function gib(bytes, digits = 1) { return isNum(bytes) ? (bytes / 2 ** 30).toFixed(digits) : "–"; }
export function secs(s) {
  if (!isNum(s)) return "–";
  if (s < 1) return `${Math.round(s * 1000)} ms`;
  if (s < 59.5) return `${s.toFixed(s < 9.95 ? 1 : 0)} s`;
  const t = Math.round(s), m = Math.floor(t / 60), r = t % 60;   // (119.7 s: 2 min 0 s, not 1 min 60 s)
  if (m < 60) return `${m} min ${r} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}
export function clock(t) {
  if (!isNum(t)) return "–";
  return new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
}
export function since(t) {
  if (!isNum(t)) return "–";
  return secs(Math.max(0, Date.now() / 1000 - t));
}

// ---------------------------------------------------------------- sparklines
const SVG = "http://www.w3.org/2000/svg";
export function spark(cls = "") {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", `spark ${cls}`.trim());
  svg.setAttribute("viewBox", "0 0 100 40");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const area = document.createElementNS(SVG, "path");
  area.setAttribute("class", "area");
  const line = document.createElementNS(SVG, "path");
  line.setAttribute("class", "line");
  svg.append(area, line);
  svg.draw = (values, max) => {
    const v = (values || []).map((x) => (isNum(x) ? x : 0));
    if (v.length < 2) { line.setAttribute("d", ""); area.setAttribute("d", ""); return; }
    const top = Math.max(max || 0, ...v) || 1;
    const pts = v.map((x, i) => [(i / (v.length - 1)) * 100, 39 - (x / top) * 36]);
    const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join("");
    line.setAttribute("d", d);
    area.setAttribute("d", `${d}L100,40L0,40Z`);
  };
  return svg;
}

export function bar(cls = "") {
  const fill = h("i");
  const el = h("div", {class: `bar ${cls}`.trim()}, fill);
  el.set = (frac) => { fill.style.width = `${Math.max(0, Math.min(1, frac || 0)) * 100}%`; };
  return el;
}

// ---------------------------------------------------------------- chat preferences (this browser)
const PREFS = "tintero.prefs";
export const prefs = {
  get() { try { return JSON.parse(localStorage.getItem(PREFS)) || {}; } catch { return {}; } },
  set(patch) {
    const next = {...prefs.get(), ...patch};
    for (const k of Object.keys(next)) if (next[k] === undefined || next[k] === "") delete next[k];
    localStorage.setItem(PREFS, JSON.stringify(next));
    return next;
  },
};
