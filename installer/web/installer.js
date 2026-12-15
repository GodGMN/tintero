import {diagnostic, language, localizePage, t} from "./i18n.js";

const spanish = language === "es";
const locale = spanish ? "es-ES" : "en-US";
const decimal = (n, digits) => n.toLocaleString(locale, {minimumFractionDigits: digits, maximumFractionDigits: digits});

// Tintero graphical installer: a wizard over the local installer API (POST /api/*, token in X-Installer-Token).

const TOKEN_KEY = "tintero.installer.token";
const POLL_MS = 1000;
const GIB = 1024 ** 3;
const STEPS = ["welcome", "hardware", "config", "install", "done"];

// Short descriptions for the profiles in installer/planner.py.
const PROFILE_INFO = {
  "cuda-12gb-tiered": ["inkling", t("Inkling · CUDA 12 GB GPU with 32 GB RAM (tiered experts)")],
  "cuda-24gb-fp4": ["inkling", t("Inkling · CUDA 24 GB GPU")],
  "cuda-80gb": ["inkling", t("Inkling · CUDA 80 GB GPU")],
  "dgx-spark-quality": ["inkling", t("Inkling · DGX Spark, quality preset with MTP")],
  "ik2-mini-gfx1100": ["inkling", t("Inkling · Radeon gfx1100 (RX 7900 class)")],
  "ik2-mini-gfx1201": ["inkling", t("Inkling · Radeon gfx1201, experimental staged loading")],
  "native-iq3-xxs": ["qwen4", t("Qwen4 IQ3_XXS · CUDA 12 GB with 32 GB RAM")],
  "native-q4-k-m": ["qwen4", t("Qwen4 Q4_K_M · CUDA 24 GB")],
};
const profileModel = (name) => (PROFILE_INFO[name] || [null])[0];
const profileText = (name) => (PROFILE_INFO[name] || [null, ""])[1];

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- token

function takeToken() {
  const fromHash = /^#[A-Za-z0-9_-]{43}$/.test(location.hash) ? location.hash.slice(1) : "";
  let token = "";
  try {
    if (fromHash) sessionStorage.setItem(TOKEN_KEY, fromHash);
    token = sessionStorage.getItem(TOKEN_KEY) || fromHash;
  } catch {
    token = fromHash;
  }
  if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  return token;
}

const TOKEN = takeToken();

// ---------------------------------------------------------------- API

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(name, body = {}) {
  let response;
  try {
    response = await fetch(`/api/${name}`, {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Installer-Token": TOKEN},
      body: JSON.stringify(body),
      cache: "no-store",
      credentials: "same-origin",
    });
  } catch {
    throw new ApiError(0, t("Cannot reach the installer. Check that it is still running in its terminal."));
  }
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : {}; } catch { data = null; }
  if (!response.ok) {
    const message = data && typeof data.error === "string" && data.error ? diagnostic(data.error) : `${spanish ? "Error de solicitud" : "Request failed"} (HTTP ${response.status}).`;
    throw new ApiError(response.status, message);
  }
  if (data === null || typeof data !== "object") throw new ApiError(response.status, t("The installer sent an unexpected response."));
  return data;
}

// ---------------------------------------------------------------- DOM helpers

function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function fact(label, value, note) {
  return el("div", null, el("dt", {text: label}), el("dd", null, value ?? "—", note ? el("small", {text: note}) : null));
}

function check(kind, text) {
  const prefix = spanish ? {ok: "Correcto: ", warn: "Aviso: ", bad: "Bloqueado: ", info: "Nota: "}[kind] : {ok: "OK: ", warn: "Warning: ", bad: "Blocked: ", info: "Note: "}[kind];
  return el("li", {class: kind}, el("span", {class: "visually-hidden", text: prefix}), text);
}

const gib = (bytes) => `${decimal(bytes / GIB, bytes >= 10 * GIB ? 1 : 2)} GiB`;
const mibToGib = (mib) => (mib == null ? null : decimal(mib / 1024, 1));

function bytes(n) {
  if (!Number.isFinite(n) || n < 0) return "—";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${decimal(n, i === 0 ? 0 : n >= 100 ? 0 : 1)} ${units[i]}`;
}

function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  seconds = Math.round(seconds);
  if (seconds < 60) return `${seconds}s`;
  const m = Math.floor(seconds / 60), s = seconds % 60;
  if (m < 60) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

// ---------------------------------------------------------------- app state

const S = {
  step: "welcome",
  options: null, // options sent to /api/plan
  plan: null, // last plan answered for the current options
  planSeq: 0,
  terminal: false, // success or error rendered, ack sent
  closed: false,
  pollTimer: 0,
  pollFailures: 0,
};

function setConn(state, text) {
  $("conn").dataset.s = state;
  $("conn-text").textContent = text;
}

function showAlert(message) {
  const box = $("alert");
  box.textContent = message || "";
  box.hidden = !message;
}

function goto(step, {focus = true} = {}) {
  S.step = step;
  for (const name of [...STEPS, "closed"]) $(`step-${name}`).hidden = name !== step;
  const index = STEPS.indexOf(step);
  for (const li of $("steps").children) {
    const i = STEPS.indexOf(li.dataset.step);
    li.classList.toggle("done", index >= 0 && i < index);
    if (i === index) li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  }
  showAlert("");
  const heading = $(`h-${step}`);
  document.title = step === "welcome" ? t("Install Tintero") : `${heading.textContent} · ${t("Tintero installer")}`;
  if (focus) {
    window.scrollTo(0, 0);
    heading.focus({preventScroll: true});
  }
}

// ---------------------------------------------------------------- options form

const modelInputs = () => [...document.querySelectorAll('input[name="model"]')];

function writeForm(options) {
  for (const input of modelInputs()) input.checked = input.value === (options.model || "");
  $("opt-gpu").value = options.gpu == null ? "" : String(options.gpu);
  setProfileOptions(S.plan ? Object.keys(S.plan.profiles || {}) : [], options.profile);
  $("opt-models-dir").value = options.models_dir || "";
  $("opt-port").value = String(options.port || 8085);
  $("opt-build").checked = !!options.build;
  $("opt-no-model").checked = !!options.no_model;
  $("opt-no-start").checked = !!options.no_start;
  syncDependentFields();
}

function readForm() {
  const checked = modelInputs().find((input) => input.checked);
  const gpu = $("opt-gpu").value;
  const portText = $("opt-port").disabled ? String(S.options.port) : $("opt-port").value.trim();
  const port = /^\d+$/.test(portText) ? Number(portText) : NaN;
  const portOk = Number.isInteger(port) && port >= 1 && port <= 65535;
  $("opt-port").setAttribute("aria-invalid", portOk ? "false" : "true");
  return {
    valid: portOk,
    options: {
      model: checked && checked.value ? checked.value : null,
      gpu: gpu === "" ? null : Number(gpu),
      profile: $("opt-profile").value || "auto",
      models_dir: $("opt-models-dir").value.trim(),
      build: $("opt-build").checked,
      no_model: $("opt-no-model").checked,
      no_start: $("opt-no-start").checked,
      port: portOk ? port : S.options.port,
    },
  };
}

function syncDependentFields() {
  // Without a model there is nothing to start and no models directory to fill.
  const noModel = $("opt-no-model").checked;
  $("opt-no-start").disabled = noModel;
  $("opt-models-dir").disabled = noModel;
  $("opt-port").disabled = noModel || $("opt-no-start").checked;
}

function setProfileOptions(names, selected) {
  const select = $("opt-profile");
  const fits = S.plan ? S.plan.profiles || {} : {};
  const list = [...new Set([...names, ...(selected && selected !== "auto" ? [selected] : [])])];
  select.replaceChildren(
    el("option", {value: "auto", text: t("Automatic (recommended)")}),
    ...list.map((name) => {
      const reasons = fits[name];
      const label = reasons && reasons.length ? `${name} — ${spanish ? "incompatible" : "does not fit"}` : name;
      return el("option", {value: name, text: label});
    }),
  );
  select.value = list.includes(selected) ? selected : "auto";
}

function setGpuOptions(gpus, selected) {
  const select = $("opt-gpu");
  select.replaceChildren(
    el("option", {value: "", text: t("Automatic (most free VRAM)")}),
    ...gpus.map((g) => el("option", {value: String(g.index), text: `GPU ${g.index} · ${g.name || t("Unknown GPU")}`})),
  );
  select.value = selected == null ? "" : String(selected);
  if (select.value !== (selected == null ? "" : String(selected))) select.value = "";
}

let planTimer = 0;
function onFormChange(event) {
  const target = event.target;
  const profile = $("opt-profile").value;
  if (target.name === "model" && target.value && profile !== "auto" && profileModel(profile) !== target.value) {
    $("opt-profile").value = "auto"; // keep the profile consistent with the chosen model
  }
  if (target.id === "opt-profile" && target.value !== "auto") {
    const model = profileModel(target.value);
    for (const input of modelInputs()) input.checked = input.value === (model || "");
  }
  syncDependentFields();
  const {valid, options} = readForm();
  clearTimeout(planTimer);
  invalidatePlan();
  if (!valid) {
    $("install").disabled = true;
    $("plan-state").textContent = t("Enter a port between 1 and 65535.");
    return;
  }
  S.options = options;
  planTimer = setTimeout(() => requestPlan(), target.type === "text" || target.type === "number" ? 450 : 0);
}

function invalidatePlan() {
  S.planSeq++;
  S.plan = null;
  $("hw-rescan").disabled = false;
  $("install").disabled = true;
}

// ---------------------------------------------------------------- planning

async function requestPlan() {
  clearTimeout(planTimer);
  const seq = ++S.planSeq;
  S.plan = null;
  $("install").disabled = true;
  $("plan-state").textContent = t("Checking…");
  $("hw-rescan").disabled = true;
  try {
    const plan = await api("plan", S.options);
    if (seq !== S.planSeq) return null;
    S.plan = plan;
    setConn("ready", t("Ready"));
    renderHardware();
    renderPlan();
    return plan;
  } catch (error) {
    if (seq !== S.planSeq) return null;
    handleError(error);
    $("plan-state").textContent = t("Check failed");
    return null;
  } finally {
    if (seq === S.planSeq) {
      $("hw-rescan").disabled = false;
    }
  }
}

function renderHardware() {
  const plan = S.plan;
  if (!plan || !plan.hardware) return;
  const hw = plan.hardware;
  $("hw-loading").hidden = true;
  $("hw-body").hidden = false;

  $("hw-facts").replaceChildren(
    fact(t("System"), `${hw.system || t("Unknown")} ${hw.machine || ""}`.trim()),
    fact(t("Processor"), hw.cpu || t("Unknown")),
    fact(t("Memory"), hw.ram != null ? `${hw.ram.toLocaleString(locale)} GiB` : t("Unknown"), hw.available != null ? `${hw.available.toLocaleString(locale)} GiB ${spanish ? "disponibles" : "available"}` : null),
    fact(t("Free disk"), Number.isFinite(hw.disk) ? gib(hw.disk) : t("Unknown"), t("in the Tintero checkout")),
    ...(hw.driver ? [fact(t("NVIDIA driver"), hw.driver)] : []),
  );

  const gpus = Array.isArray(hw.gpus) ? hw.gpus : [];
  $("hw-gpus").replaceChildren(
    ...(gpus.length
      ? gpus.map((g) => {
          const total = g.vram_total_mib, free = g.vram_free_mib;
          const chosen = plan.gpu === g.index;
          const used = total != null && free != null ? Math.max(0, total - free) : null;
          return el("li", {class: chosen ? "gpu chosen" : "gpu"},
            el("span", {class: "gpu-name"}, g.name || t("Unknown GPU")),
            chosen ? el("span", {class: "badge", text: t("Selected")}) : el("span", {class: "badge ink", text: `GPU ${g.index}`}),
            el("span", {class: "gpu-meta"},
              el("span", null, `${spanish ? "Índice" : "Index"} ${g.index}`),
              el("span", null, (g.vendor || "").toUpperCase() || t("Unknown vendor")),
              el("span", null, `${spanish ? "Arquitectura" : "Architecture"} ${g.arch ? (/^\d+$/.test(g.arch) ? `SM ${g.arch}` : g.arch) : t("unknown")}`),
              total != null ? el("span", null, `${mibToGib(free) ?? "?"} ${spanish ? "de" : "of"} ${mibToGib(total)} ${spanish ? "GiB de VRAM libres" : "GiB VRAM free"}`) : el("span", null, t("VRAM unknown")),
            ),
            used != null && total > 0
              ? el("progress", {class: "vram", max: String(total), value: String(used), "aria-label": spanish ? `VRAM en uso de la GPU ${g.index}` : `GPU ${g.index} VRAM in use`})
              : null,
          );
        })
      : [el("li", {class: "gpu"}, el("span", {class: "gpu-name"}, t("No supported GPU detected")),
          el("span", {class: "gpu-meta"}, t("Tintero needs an NVIDIA (CUDA) or AMD Radeon (HIP) GPU. Check the driver and device access.")))]),
  );
  setGpuOptions(gpus, S.options.gpu);

  const checks = [];
  if (plan.backend) checks.push(check("ok", `${spanish ? "Motor" : "Backend"} ${plan.backend.toUpperCase()} ${spanish ? "en la" : "on"} GPU ${plan.gpu}${plan.arch ? ` (${plan.arch})` : ""}.`));
  for (const w of plan.warnings || []) checks.push(check("warn", diagnostic(w)));
  for (const e of plan.errors || []) checks.push(check("bad", diagnostic(e)));
  if (!checks.length || (!(plan.errors || []).length && plan.profile)) checks.push(check("ok", `${spanish ? "Perfil compatible con el equipo" : "A profile fits this machine"}: ${plan.profile}.`));
  $("hw-checks").replaceChildren(...checks);
}

function renderPlan() {
  const plan = S.plan;
  if (!plan) return;
  const errors = plan.errors || [];
  const warnings = plan.warnings || [];
  const fitting = Object.values(plan.profiles || {}).filter((r) => !r.length).length;

  setProfileOptions(Object.keys(plan.profiles || {}), S.options.profile);

  const facts = [];
  if (plan.profile) {
    facts.push(
      fact(t("Profile"), plan.profile, profileText(plan.profile) || null),
      fact(t("Model"), plan.model === "inkling" ? "Inkling" : plan.model === "iq3" ? "Qwen4 IQ3_XXS" : plan.model === "q4" ? "Qwen4 Q4_K_M" : plan.model),
      fact(t("Context"), plan.context ? `${Number(plan.context).toLocaleString(locale)} tokens` : "—"),
      fact("GPU", plan.gpu != null ? `GPU ${plan.gpu}` : "—", [plan.backend && plan.backend.toUpperCase(), plan.arch].filter(Boolean).join(" · ") || null),
      fact(t("Engine"), "asset" in plan ? (plan.asset ? t("Prebuilt binary") : t("Source build")) : "—", plan.asset || null),
      fact(t("Download"), S.options.no_model ? t("Skipped") : gib(plan.download_bytes || 0), !S.options.no_model && !plan.download_bytes ? t("Model files already present") : null),
      fact(t("Disk needed"), Number.isFinite(plan.required_bytes) ? gib(plan.required_bytes) : "—", Number.isFinite(plan.hardware?.disk) ? `${gib(plan.hardware.disk)} ${spanish ? "libres" : "free"}` : null),
      fact(t("Models directory"), plan.models_dir || "models"),
    );
    if (!S.options.no_model && !S.options.no_start) facts.push(fact(t("Address"), `127.0.0.1:${S.options.port}`));
  }
  $("plan-facts").replaceChildren(...facts);

  const checks = [];
  for (const e of errors) checks.push(check("bad", diagnostic(e)));
  for (const w of warnings) checks.push(check("warn", diagnostic(w)));
  if (!errors.length) checks.push(check("ok", t("Ready to install.")));
  if (S.options.no_model && !errors.length) checks.push(check("info", t("Only the engine will be prepared. Run the installer again without “Skip model download” to create a launchable profile.")));
  $("plan-checks").replaceChildren(...checks);

  $("profile-list").replaceChildren(
    ...Object.entries(plan.profiles || {}).map(([name, reasons]) =>
      el("li", null,
        el("span", {class: "p-name"}, name, profileText(name) ? el("small", {text: profileText(name)}) : null),
        reasons.length
          ? el("span", {class: "p-no", text: reasons.map(diagnostic).join("; ")})
          : el("span", {class: "p-fit"}, t("Fits memory and architecture"), name === plan.profile ? el("span", {class: "badge", text: spanish ? "Seleccionado" : "Selected"}) : null),
      )),
  );
  $("profiles-box").hidden = !Object.keys(plan.profiles || {}).length;

  const count = Object.keys(plan.profiles || {}).length;
  if (spanish) {
    $("plan-state").textContent = errors.length
      ? `${errors.length} ${errors.length === 1 ? "problema pendiente" : "problemas pendientes"}`
      : `${fitting} de ${count} perfiles compatibles`;
  } else {
    $("plan-state").textContent = errors.length
      ? `${errors.length} problem${errors.length === 1 ? "" : "s"} to fix`
      : `${fitting} of ${count} profiles fit`;
  }
  $("install").disabled = !!errors.length || !plan.plan_id;
}

// ---------------------------------------------------------------- install and polling

async function startInstall() {
  const plan = S.plan;
  if (!plan || !plan.plan_id || (plan.errors || []).length) return;
  $("install").disabled = true;
  $("install").textContent = t("Starting…");
  try {
    const status = await api("install", {plan_id: plan.plan_id});
    goto("install");
    applyStatus(status);
  } catch (error) {
    handleError(error);
    if (!S.closed && error.status === 400) await requestPlan();
    else if (!S.closed) schedulePoll(0);
  } finally {
    $("install").textContent = t("Install");
  }
}

function schedulePoll(delay = POLL_MS) {
  clearTimeout(S.pollTimer);
  S.pollTimer = setTimeout(poll, delay);
}

async function poll() {
  if (S.terminal || S.closed) return;
  try {
    const status = await api("status");
    S.pollFailures = 0;
    applyStatus(status);
  } catch (error) {
    if (error.status === 401 || error.status === 403) return handleError(error);
    S.pollFailures++;
    setConn("lost", t("Reconnecting"));
    if (S.pollFailures === 5) showAlert(`${error.message} ${t("Retrying…")}`);
    schedulePoll(Math.min(10000, POLL_MS * 2 ** Math.min(S.pollFailures, 4)));
  }
}

function renderLog(target, lines) {
  const key = `${lines.length}:${lines[lines.length - 1] || ""}`;
  if (target.dataset.key === key) return;
  const stick = target.scrollHeight - target.scrollTop - target.clientHeight < 40;
  target.dataset.key = key;
  target.textContent = lines.map(diagnostic).join("\n");
  if (stick) target.scrollTop = target.scrollHeight;
}

function renderProgress(status) {
  $("stage").textContent = diagnostic(status.stage) || t("Working…");
  const bar = $("progress");
  const meta = $("progress-meta");
  const p = status.progress;
  if (p && p.total > 0) {
    bar.max = p.total;
    bar.value = Math.min(p.done, p.total);
    const pct = Math.floor((100 * p.done) / p.total);
    const eta = p.speed > 0 ? duration((p.total - p.done) / p.speed) : "";
    meta.replaceChildren(
      el("span", null, el("b", {text: p.name || t("Download")})),
      el("span", null, `${bytes(p.done)} ${spanish ? "de" : "of"} ${bytes(p.total)} (${pct}%)`),
      ...(p.speed > 0 ? [el("span", null, `${bytes(p.speed)}/s`)] : []),
      ...(eta ? [el("span", null, spanish ? `quedan unos ${eta}` : `about ${eta} left`)] : []),
    );
    bar.setAttribute("aria-valuetext", `${p.name || t("Download")}: ${pct}%`);
  } else {
    bar.removeAttribute("value"); // indeterminate
    bar.removeAttribute("aria-valuetext");
    meta.replaceChildren(p && p.name ? el("span", null, el("b", {text: p.name})) : "");
  }
}

function applyStatus(status) {
  if (status.options && S.step !== "config") S.options = {...S.options, ...status.options};
  const log = Array.isArray(status.log) ? status.log : [];
  switch (status.state) {
    case "running":
      if (S.step !== "install") goto("install");
      showAlert("");
      setConn("working", t("Installing"));
      renderProgress(status);
      renderLog($("log"), log);
      schedulePoll();
      break;
    case "success":
    case "error":
      renderResult(status, log);
      break;
    default: // idle
      setConn("ready", t("Ready"));
      if (S.step === "config") requestPlan();
  }
}

function renderResult(status, log) {
  if (S.terminal) return;
  S.terminal = true;
  clearTimeout(S.pollTimer);
  const ok = status.state === "success";
  const section = $("step-done");
  section.classList.toggle("failed", !ok);
  $("done-kicker").textContent = ok ? t("Finished") : t("Installation stopped");
  $("h-done").textContent = ok ? t("Tintero is ready") : t("Installation failed");
  $("done-success").hidden = !ok;
  $("done-error").hidden = ok;

  if (ok) {
    const opts = status.options || S.options || {};
    const url = safeUrl(status.url);
    $("done-open").hidden = !url;
    if (url) {
      $("done-link").href = url;
      $("done-url").textContent = url;
      $("done-text").textContent = t("The model passed its test generation, the configuration was saved and Tintero is running.");
    } else if (opts.no_model) {
      $("done-text").textContent = t("The engine was prepared and verified. Run the installer again without “Skip model download” to create a launchable profile.");
    } else {
      $("done-text").textContent = t("The model passed its test generation and the configuration was saved.");
    }
    $("done-next").hidden = !!opts.no_model;
  } else {
    $("done-error-text").textContent = diagnostic(status.error) || t("The installer stopped with an error. See the log for details.");
  }
  renderLog($("done-log"), log);
  $("done-log-box").open = !ok;
  goto("done");
  setConn(ok ? "done" : "failed", ok ? t("Installed") : t("Failed"));
  // The result is on screen: let the installer close its port.
  api("ack").catch(() => {});
}

function safeUrl(value) {
  if (!value || typeof value !== "string") return "";
  try {
    const url = new URL(value, location.href);
    return url.protocol === "http:" || url.protocol === "https:" ? url.href : "";
  } catch {
    return "";
  }
}

// ---------------------------------------------------------------- errors and exit

function handleError(error) {
  if (error.status === 401 || error.status === 403) {
    try { sessionStorage.removeItem(TOKEN_KEY); } catch { /* storage unavailable */ }
    return closePage(t("This page's access token is not valid. Open the link printed by the installer in its terminal."), "failed", t("No access"));
  }
  if (error.status === 0) setConn("lost", t("Disconnected"));
  showAlert(error.message);
}

function closePage(message, state = "closed", label = t("Closed")) {
  S.closed = true;
  clearTimeout(S.pollTimer);
  clearTimeout(planTimer);
  $("closed-text").textContent = message;
  goto("closed");
  for (const li of $("steps").children) li.classList.remove("done");
  setConn(state, label);
}

async function exitInstaller(button) {
  button.disabled = true;
  try {
    await api("cancel");
    closePage(t("Nothing was installed. You can close this tab."));
  } catch (error) {
    button.disabled = false;
    handleError(error);
  }
}

// ---------------------------------------------------------------- wiring

async function toHardware() {
  goto("hardware");
  if (!S.plan) {
    $("hw-loading").hidden = false;
    $("hw-body").hidden = true;
    $("hw-next").disabled = true;
    await requestPlan();
    $("hw-next").disabled = !S.plan;
    if (!S.plan) $("hw-loading").hidden = true;
  }
}

function toConfig() {
  writeForm(S.options);
  goto("config");
  renderPlan();
  if (!S.plan) requestPlan();
}

function wire() {
  $("start").addEventListener("click", toHardware);
  $("exit-welcome").addEventListener("click", (e) => exitInstaller(e.currentTarget));
  $("exit-config").addEventListener("click", (e) => exitInstaller(e.currentTarget));
  $("hw-back").addEventListener("click", () => goto("welcome"));
  $("hw-rescan").addEventListener("click", async () => {
    $("hw-next").disabled = true;
    await requestPlan();
    $("hw-next").disabled = !S.plan;
  });
  $("hw-next").addEventListener("click", toConfig);
  $("cfg-back").addEventListener("click", () => goto("hardware"));
  $("install").addEventListener("click", startInstall);
  const form = $("config-form");
  form.addEventListener("change", onFormChange);
  form.addEventListener("input", (e) => { if (e.target.type === "text" || e.target.type === "number") onFormChange(e); });
  form.addEventListener("submit", (e) => e.preventDefault());
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && S.step === "install" && !S.terminal) schedulePoll(0);
  });
}

async function connect() {
  try {
    const status = await api("status");
    S.options = {model: null, gpu: null, profile: "auto", models_dir: "", build: false, no_model: false, no_start: false, port: 8085, ...(status.options || {})};
    S.options.models_dir = S.options.models_dir || "";
    showAlert("");
    $("start").disabled = false;
    if (status.state === "idle") setConn("ready", t("Ready"));
    else applyStatus(status);
  } catch (error) {
    handleError(error);
    if (!S.closed) setTimeout(connect, 3000);
  }
}

function init() {
  localizePage();
  wire();
  if (!TOKEN) {
    closePage(t("This page needs the private link printed by the installer. Run ./install.sh --web (or INSTALL-TINTERO.bat --web) and open the link it shows."), "failed", t("No access"));
    return;
  }
  goto("welcome", {focus: false});
  setConn("connecting", t("Connecting"));
  $("start").disabled = true;
  connect();
}

init();
