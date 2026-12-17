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
export const S = {health: null, metrics: null, conn: "connecting", mcp: null, status: null, models: null};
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

// ---------------------------------------------------------------- controls
// Drawn here rather than left to the browser: they look the same on every system and follow the theme.

const ICONS = {
  chevron: "M4 6l4 4 4-4",
  check: "M3.5 8.5l3 3 6-7",
  sun: "M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1M8 5a3 3 0 100 6 3 3 0 000-6z",
  moon: "M13.5 9.5A5.5 5.5 0 016.5 2.5a5.5 5.5 0 107 7z",
  copy: "M5.5 5.5h7v7h-7zM3.5 10.5v-7h7",
  close: "M4 4l8 8M12 4l-8 8",
  plus: "M8 3v10M3 8h10",
  clip: "M10.5 5L5.8 9.7a1.3 1.3 0 001.8 1.8l5-5a2.6 2.6 0 00-3.7-3.7l-5 5a3.9 3.9 0 005.5 5.5L13 9.7",
  send: "M8 13V3M3.5 7.5L8 3l4.5 4.5",
  stop: "M4.5 4.5h7v7h-7z",
  retry: "M3 8a5 5 0 109-3M12 2v3h-3",
};
export function icon(name, size = 16) {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", size);
  svg.setAttribute("height", size);
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", "icon");
  const p = document.createElementNS(SVG, "path");
  p.setAttribute("d", ICONS[name] || "");
  svg.append(p);
  return svg;
}

// A drop-down: a button that opens a list. options: [{value, label}]. el.value reads and sets; onchange(value).
export function select({label, options = [], value, onchange, title} = {}) {
  const text = h("span", {class: "select-text"});
  const btn = h("button", {type: "button", class: "select-btn", "aria-haspopup": "listbox", "aria-expanded": "false",
    "aria-label": label, title}, text, icon("chevron", 14));
  const list = h("ul", {class: "select-list", role: "listbox", tabindex: "-1", hidden: true, "aria-label": label});
  const root = h("div", {class: "select"}, btn, list);
  let opts = [], cur = value, active = -1;

  const draw = () => {
    const o = opts.find((x) => x.value === cur);
    setText(text, o ? o.label : "");
    list.replaceChildren(...opts.map((x, i) => h("li", {role: "option", "aria-selected": String(x.value === cur),
      class: i === active ? "active" : "", onmousedown: (e) => e.preventDefault(),
      onclick: () => pick(x.value), onmousemove: () => mark(i)}, h("span", null, x.label), icon("check", 14))));
  };
  const mark = (i) => {
    if (i === active) return;
    active = i;
    [...list.children].forEach((li, k) => li.classList.toggle("active", k === i));
    list.children[i]?.scrollIntoView({block: "nearest"});
  };
  const open = () => {
    if (!list.hidden) return;
    active = Math.max(0, opts.findIndex((x) => x.value === cur));
    draw();
    list.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    // upwards when there is no room below (the chat's composer sits at the bottom of the window)
    const r = btn.getBoundingClientRect();
    root.classList.toggle("up", window.innerHeight - r.bottom < Math.min(320, list.scrollHeight + 16) && r.top > window.innerHeight - r.bottom);
    list.focus({preventScroll: true});
    list.children[active]?.scrollIntoView({block: "nearest"});
  };
  const close = (focus = true) => {
    if (list.hidden) return;
    list.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    if (focus) btn.focus({preventScroll: true});
  };
  const pick = (v) => {
    close();
    if (v === cur) return;
    cur = v;
    draw();
    onchange?.(v);
  };
  btn.addEventListener("click", () => (list.hidden ? open() : close()));
  btn.addEventListener("keydown", (e) => {
    if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) { e.preventDefault(); open(); }
  });
  list.addEventListener("keydown", (e) => {
    const n = opts.length;
    if (e.key === "ArrowDown") mark((active + 1) % n);
    else if (e.key === "ArrowUp") mark((active - 1 + n) % n);
    else if (e.key === "Home") mark(0);
    else if (e.key === "End") mark(n - 1);
    else if (e.key === "Enter" || e.key === " ") { if (opts[active]) pick(opts[active].value); }
    else if (e.key === "Escape") close();
    else if (e.key === "Tab") { close(false); return; }
    else return;
    e.preventDefault();
  });
  list.addEventListener("blur", () => close(false));

  root.setOptions = (o) => { opts = o; draw(); };
  Object.defineProperty(root, "value", {get: () => cur, set: (v) => { if (v !== cur) { cur = v; draw(); } }});
  root.setOptions(options);
  return root;
}

// An on/off switch with its label. el.checked reads and sets; onchange(checked).
export function toggle({label, checked = false, onchange, title} = {}) {
  const sw = h("span", {class: "switch-track"}, h("span", {class: "switch-knob"}));
  const root = h("button", {type: "button", class: "switch", role: "switch", "aria-checked": String(checked), title},
    sw, label ? h("span", null, label) : null);
  let on = checked;
  root.addEventListener("click", () => { root.checked = !on; onchange?.(on); });
  Object.defineProperty(root, "checked", {get: () => on, set: (v) => { on = !!v; root.setAttribute("aria-checked", String(on)); }});
  return root;
}

// A row of buttons of which one is chosen (tabs over one panel, or presets). el.value reads and sets.
export function segmented({label, options = [], value, onchange, cls = ""} = {}) {
  const root = h("div", {class: `segmented ${cls}`.trim(), role: "group", "aria-label": label});
  let cur = value;
  const draw = () => root.replaceChildren(...options.map((o) => h("button", {type: "button",
    "aria-pressed": String(o.value === cur), onclick: () => { cur = o.value; draw(); onchange?.(o.value); }}, o.label)));
  Object.defineProperty(root, "value", {get: () => cur, set: (v) => { cur = v; draw(); }});
  draw();
  return root;
}

// A question in a dialog of the page's own (not the browser's confirm()): resolves true on the action, false else.
export function ask(text, {action = "OK", danger = false} = {}) {
  return new Promise((done) => {
    const yes = h("button", {type: "button", class: `btn ${danger ? "danger" : "primary"}`}, action);
    const no = h("button", {type: "button", class: "btn"}, "Cancel");
    const dlg = h("dialog", {class: "dialog"}, h("p", null, text), h("div", {class: "dialog-actions"}, no, yes));
    const end = (v) => { dlg.close(); dlg.remove(); done(v); };
    yes.addEventListener("click", () => end(true));
    no.addEventListener("click", () => end(false));
    dlg.addEventListener("cancel", (e) => { e.preventDefault(); end(false); });
    dlg.addEventListener("click", (e) => { if (e.target === dlg) end(false); });
    document.body.append(dlg);
    dlg.showModal();
    (danger ? no : yes).focus();
  });
}
