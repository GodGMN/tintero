// The page shell: polls /health and /metrics, keeps the masthead's state current and switches pages by the URL hash.
import {ApiError, S, api, emit, icon, onChange, setText} from "./lib.js";
import * as monitor from "./monitor.js";
import * as chat from "./chat.js";
import * as settings from "./settings.js";

const pages = {monitor, chat, settings};
const $ = (id) => document.getElementById(id);
let current = null;
const mounted = new Set();

function route() {
  const name = (location.hash.slice(1) || "monitor").split("/")[0];
  const page = pages[name] ? name : "monitor";
  for (const [n, mod] of Object.entries(pages)) {
    const el = $(`page-${n}`);
    if (n === page && !mounted.has(n)) { mod.mount(el); mounted.add(n); }
    el.hidden = n !== page;
  }
  document.querySelectorAll(".tabs a").forEach((a) => {
    if (a.dataset.page === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  current = page;
  pages[page].show?.();
  document.title = page === "monitor" ? "Tintero" : `${page[0].toUpperCase()}${page.slice(1)} · Tintero`;
}

// ---------------------------------------------------------------- polling
let healthFails = 0;
async function pollHealth() {
  try {
    S.health = await api("health");
    healthFails = 0;
    if (S.conn === "down" || S.conn === "connecting") S.conn = "ok";
  } catch {
    if (++healthFails >= 2) S.conn = "down";
  }
  emit();
  const busy = S.health && (S.health.status !== "ok" || (!S.health.ready && !S.health.unloaded));
  setTimeout(pollHealth, busy || S.conn === "down" ? 1500 : 5000);
}

let metricFails = 0, tick = 0;
async function pollMetrics() {
  if (document.visibilityState === "visible" && S.conn !== "down") {
    try {
      S.metrics = await api(monitor.showAll() ? "metrics?requests=all" : "metrics");
      metricFails = 0;
      if (S.conn === "key") S.conn = "ok";
      // capacity and queue, and the models a request can name (LoRA aliases): they change rarely
      if (tick % 5 === 0) S.status = await api("v1/status").catch(() => S.status);
      if (tick % 30 === 0) S.models = await api("v1/models").then((r) => r.data || []).catch(() => S.models);
      tick++;
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) S.conn = "key";
      else if (++metricFails >= 3) S.conn = "down";
    }
    emit();
  }
  setTimeout(pollMetrics, 1000);
}

// ---------------------------------------------------------------- masthead
const STATES = {
  idle: "Ready", generating: "Writing", reading: "Reading the prompt", unloaded: "Model unloaded",
  reloading: "Reloading the model", loading: "Loading the model",
  down: "Server unreachable", key: "API key needed", connecting: "Connecting",
};
export function serverState() {
  if (S.conn === "down" || S.conn === "key" || S.conn === "connecting") return S.conn;
  const h = S.health;
  if (h && h.status === "reloading") return "reloading";
  if (h && h.unloaded) return "unloaded";
  if (h && !h.ready) return "loading";
  return (S.metrics && S.metrics.live && S.metrics.live.state) || "idle";
}
export const stateLabel = (s) => STATES[s] || s;

function masthead() {
  const h = S.health;
  const s = serverState();
  const st = $("state");
  st.dataset.s = s;
  let label = stateLabel(s);
  const live = S.metrics && S.metrics.live;
  if (s === "generating" && live && live.tok_s) label = `Writing · ${live.tok_s.toFixed(1)} tok/s`;
  setText(st.querySelector(".state-text"), label);
  if (h) {
    const v = $("version");
    setText(v, `v${h.version}`);
    v.hidden = !h.version;
    setText($("model"), h.model_label || h.model || "");
  }
  const notice = $("notice");
  if (s === "key") {
    notice.className = "notice bad";
    notice.replaceChildren("This server needs an API key. ", Object.assign(document.createElement("a"),
      {href: "#settings", textContent: "Add it in Settings"}), ".");
    notice.hidden = false;
  } else if (s === "down") {
    notice.className = "notice bad";
    notice.textContent = "The server is not answering. The page reconnects by itself when it is back.";
    notice.hidden = false;
  } else if (h && h.load_error && s !== "loading") {
    notice.className = "notice bad";
    notice.textContent = `The model did not load: ${h.load_error}. The next message tries again.`;
    notice.hidden = false;
  } else {
    notice.hidden = true;
  }
}

// ---------------------------------------------------------------- light and dark
// theme.js picked one before the first paint; the button switches and remembers it, and until it is pressed the page
// follows the system's
const system = matchMedia("(prefers-color-scheme: dark)");
function theme(name, keep) {
  document.documentElement.dataset.theme = name;
  if (keep) localStorage.setItem("tintero.theme", name);
  const b = $("theme");
  const next = name === "dark" ? "light" : "dark";
  b.replaceChildren(icon(next === "dark" ? "moon" : "sun", 18));
  b.title = `Switch to ${next} mode`;
  b.setAttribute("aria-label", b.title);
}
$("theme").addEventListener("click", () =>
  theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true));
system.addEventListener("change", (e) => { if (!localStorage.getItem("tintero.theme")) theme(e.matches ? "dark" : "light"); });
theme(document.documentElement.dataset.theme || "light");

onChange(masthead);
onChange(() => { if (current && mounted.has(current)) pages[current].update?.(); });
window.addEventListener("hashchange", route);
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") emit(); });
route();
pollHealth();
pollMetrics();
