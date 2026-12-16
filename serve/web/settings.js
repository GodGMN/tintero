// Settings: the server's context size and thinking budget (for every client), chat defaults and the API key (this
// browser), how to connect other tools, the MCP servers and updates.
import {S, api, ask, copy, ctx, emit, getKey, h, int, prefs, segmented, setKey, setText, tokens} from "./lib.js";

const el = {};
let loaded = false;

function card(title, aside, ...body) {
  return h("section", {class: "card"}, h("div", {class: "card-head"}, h("h2", null, title),
    aside ? h("span", {class: "aside"}, aside) : null), ...body);
}
// a setting: its name over its control, and a line of help under it
function field(label, control, help, extra) {
  return h("div", {class: "field"}, h("label", {class: "field-label"}, label), control,
    help ? h("div", {class: "help"}, help) : null, extra || null);
}
function status() {
  const s = h("div", {class: "status-line"});
  s.say = (text, kind = "") => { s.className = `status-line ${kind}`; s.textContent = text || ""; };
  return s;
}
function copyBtn(get, label = "Copy") {
  const b = h("button", {class: "btn small", type: "button", onclick: () => copy(get(), b)}, label);
  return b;
}
// a number box with its unit inside, and the presets that fill it
function amount(label, unit, step, presets) {
  const input = h("input", {type: "number", step, "aria-label": label, inputmode: "numeric"});
  const box = h("div", {class: "amount"}, input, h("span", {class: "unit"}, unit));
  const chips = h("div", {class: "chips"});
  box.input = input;
  box.chips = chips;
  box.presets = (list) => chips.replaceChildren(...list.map(([text, v]) => h("button", {type: "button",
    class: "chip-btn", "aria-pressed": String(Number(input.value) === v),
    onclick: () => { input.value = v; mark(); }}, text)));
  const mark = () => [...chips.children].forEach((c, i) => c.setAttribute("aria-pressed",
    String(Number(input.value) === box.values?.[i])));
  input.addEventListener("input", mark);
  box.mark = mark;
  if (presets) box.presets(presets);
  return box;
}

export function mount(root) {
  // --- server
  el.facts = h("dl", {class: "kv facts-grid"});
  el.ctx = amount("Context size in tokens", "tokens", 1024);
  el.ctxIn = el.ctx.input;
  el.ctxBtn = h("button", {class: "btn primary", type: "button", onclick: applyContext}, "Apply");
  el.ctxHelp = h("span");
  el.ctxStatus = status();
  el.budgetBox = amount("Thinking budget in tokens", "tokens", 256);
  el.budgetIn = el.budgetBox.input;
  el.budgetIn.min = 0;
  el.budgetBox.values = [0, 1024, 4096, 16384];
  el.budgetBox.presets([["No limit", 0], ["1K", 1024], ["4K", 4096], ["16K", 16384]]);
  el.budgetBtn = h("button", {class: "btn primary", type: "button", onclick: applyBudget}, "Apply");
  el.budgetStatus = status();
  el.budget = field("Thinking budget", h("div", {class: "control"}, el.budgetBox, el.budgetBtn),
    null, [el.budgetBox.chips, el.budgetStatus]);

  // --- chat defaults
  const p = prefs.get();
  el.system = h("textarea", {placeholder: "None", "aria-label": "System prompt", rows: 4});
  el.system.value = p.system || "";
  el.system.addEventListener("change", () => prefs.set({system: el.system.value}));
  el.sampling = {};
  const num = (key, label, step, help) => {
    const i = h("input", {type: "number", step, "aria-label": label});
    i.value = p[key] ?? "";
    i.addEventListener("change", () => prefs.set({[key]: i.value === "" ? undefined : Number(i.value)}));
    el.sampling[key] = i;
    return field(label, i, help);
  };

  // --- API key
  el.key = h("input", {type: "password", autocomplete: "off", placeholder: "No key", "aria-label": "API key"});
  el.key.value = getKey();
  el.keyStatus = status();

  // --- connect
  el.urls = h("dl", {class: "kv urls"});
  el.snippets = {};
  el.code = h("code");
  el.snipCopy = copyBtn(() => el.snippets[el.snipTabs.value] || "");
  el.snipTabs = segmented({label: "Client", value: "openai", cls: "tabs-line", onchange: drawSnippet, options: [
    {value: "openai", label: "OpenAI SDK"}, {value: "claude", label: "Claude Code"}, {value: "curl", label: "curl"}]});

  // --- MCP and updates
  el.mcp = h("div", {class: "mcp"});
  el.update = h("div", {class: "update"});

  root.append(
    h("div", {class: "col"},
      card("This server", "all clients",
        el.facts,
        field("Context size", h("div", {class: "control"}, el.ctx, el.ctxBtn), el.ctxHelp, [el.ctx.chips, el.ctxStatus]),
        el.budget),
      card("Updates", null, el.update)),
    h("div", {class: "col"},
      card("Chat defaults", "this browser",
        field("System prompt", el.system),
        h("div", {class: "grid2"},
          num("temperature", "Temperature", 0.05), num("top_p", "Top-p", 0.01),
          num("top_k", "Top-k", 1), num("min_p", "Min-p", 0.01)),
        num("max_tokens", "Answer length limit", 256, "Tokens."),
        h("p", {class: "help"}, "Empty fields use the model's defaults, shown in grey.")),
      card("API key", "this browser",
        field("Key", h("div", {class: "control"}, el.key, h("button", {class: "btn", type: "button", onclick: saveKey}, "Save")),
          "Needed only if the server runs with --api-key or TINTERO_API_KEY.", el.keyStatus))),
    h("div", {class: "col"},
      card("Connect your tools", null,
        el.urls, el.snipTabs,
        h("div", {class: "snippet"}, h("pre", null, el.code), el.snipCopy)),
      card("MCP servers", null, el.mcp)));
}

function drawSnippet() {
  setText(el.code, el.snippets[el.snipTabs.value] || "");
}

export function show() {
  refresh();
  update();
}

async function refresh() {
  try {
    const [c, b] = await Promise.all([api("api/context"), api("api/thinking-budget")]);
    S.context = c;
    S.budget = b;
    if (!loaded || document.activeElement !== el.ctxIn) el.ctxIn.value = c.context;
    if (document.activeElement !== el.budgetIn) { el.budgetIn.value = b.budget; el.budgetBox.mark(); }
    loaded = true;
    if (c.reload && (c.reload.state === "waiting" || c.reload.state === "running")) watchReload();
  } catch (e) {
    el.ctxStatus.say(e.status === 401 ? "Add the API key below to change server settings." : e.message, "bad");
  }
  api("mcp").then((m) => { S.mcp = m; drawMcp(); }).catch(() => {});
  loadUpdate(false);
  update();
}

export function update() {
  if (!el.facts) return;
  const hl = S.health || {};
  const c = S.context;
  const fact = (k, v) => [h("dt", null, k), h("dd", null, v)];
  el.facts.replaceChildren(
    ...fact("Conversations at once", S.status?.concurrency?.serving || hl.active_slots || 1),
    ...fact("Pictures", hl.images ? "yes" : "no"),
    ...fact("API key", hl.api_key ? "required" : "not set"),
    ...(hl.ablate?.available ? fact("Ablation", S.metrics?.engine?.ablate_per_request !== 1 ? "always on"
      : hl.ablate.default ? "on, per request" : "off, per request") : []));
  if (c) {
    el.ctxIn.min = c.min;
    el.ctxIn.max = c.max;
    const sizes = [32768, 65536, 131072, 262144].filter((n) => n >= c.min && n <= c.max);
    if (el.ctx.values?.join() !== sizes.join()) {
      el.ctx.values = sizes;
      el.ctx.presets(sizes.map((n) => [ctx(n), n]));
    }
    el.ctx.mark();
    const load = c.load_s ? `, which took ${Math.round(c.load_s)} s last time` : "";
    const tested = c.tested && c.tested < c.max ? ` Tested up to ${ctx(c.tested)}.` : "";
    setText(el.ctxHelp, `Applying reloads the model${load}.${tested}`);
  }
  el.budget.hidden = !(S.budget && S.budget.supported);
  for (const [k, i] of Object.entries(el.sampling || {})) {
    const d = hl.defaults?.[k];
    i.placeholder = d !== undefined && d !== null ? String(d) : "default";
  }

  const base = new URL(".", location.href).href.replace(/\/$/, "");
  const model = hl.model || "model";
  // the key itself never goes on screen: the snippets name it, and a placeholder stands in for it
  const key = hl.api_key ? "YOUR_KEY" : "none";
  // (drawn again only when they change: a Copy button keeps its "Copied")
  if (el.urls.dataset.k !== `${base}\0${model}`) {
    el.urls.dataset.k = `${base}\0${model}`;
    const urlFact = (k, v) => [h("dt", null, k), h("dd", null, h("code", null, v), copyBtn(() => v))];
    el.urls.replaceChildren(
      ...urlFact("OpenAI base URL", `${base}/v1`),
      ...urlFact("Anthropic base URL", base),
      ...urlFact("Model", model));
  }
  const py = JSON.stringify;          // a JSON string is a Python string literal
  el.snippets.openai = (`from openai import OpenAI\n\nclient = OpenAI(base_url=${py(`${base}/v1`)}, api_key=${py(key)})\n` +
    `r = client.chat.completions.create(model=${py(model)}, messages=[{"role": "user", "content": "Hello"}])\n` +
    `print(r.choices[0].message.content)`);
  el.snippets.claude = (`ANTHROPIC_BASE_URL=${sh(base)} ANTHROPIC_AUTH_TOKEN=${sh(key)} ANTHROPIC_MODEL=${sh(model)} claude`);
  const req = JSON.stringify({model, messages: [{role: "user", content: "Hello"}]});
  el.snippets.curl = (`curl ${sh(`${base}/v1/chat/completions`)} \\\n  -H 'Content-Type: application/json'` +
    (hl.api_key ? ` \\\n  -H ${sh(`Authorization: Bearer ${key}`)}` : "") + ` \\\n  -d ${sh(req)}`);
  drawSnippet();
}

// a POSIX shell word: as it is when plain, else in single quotes
function sh(text) {
  return /^[\w@%+=:,./-]+$/.test(text) ? text : `'${text.replace(/'/g, "'\\''")}'`;
}

// ---------------------------------------------------------------- actions
async function applyContext() {
  const n = parseInt(el.ctxIn.value, 10);
  const c = S.context;
  if (!c) { el.ctxStatus.say("The server's context range is not known yet: add the API key below if it needs one.", "bad"); return; }
  if (!n || n < c.min || n > c.max) { el.ctxStatus.say(`Pick a size from ${c.min} to ${c.max}.`, "bad"); return; }
  if (n === c.context) { el.ctxStatus.say("That is the current size."); return; }
  if (!await ask(`Reload the model with a ${int(n)}-token context? Requests wait until it is back.`, {action: "Reload"})) return;
  el.ctxBtn.disabled = true;
  try {
    await api("api/context", {method: "POST", body: {max_context: n}});
    watchReload();
  } catch (e) {
    el.ctxStatus.say(e.message, "bad");
    el.ctxBtn.disabled = false;
  }
}

let watching = false;
async function watchReload() {
  if (watching) return;
  watching = true;
  el.ctxBtn.disabled = true;
  try {
    for (;;) {
      const c = await api("api/context");
      S.context = c;
      const r = c.reload || {};
      if (r.state === "waiting") el.ctxStatus.say("Waiting for the running request to end…");
      else if (r.state === "running") el.ctxStatus.say(`Reloading: ${tokens(r.from)} → ${tokens(r.to)} tokens…`);
      else {
        if (r.state === "failed") el.ctxStatus.say(r.error || "The reload failed.", "bad");
        else if (r.state === "done") el.ctxStatus.say(`The model runs with ${int(c.context)} tokens now.`, "good");
        el.ctxIn.value = c.context;
        el.ctx.mark();
        break;
      }
      await new Promise((ok) => setTimeout(ok, 1000));
    }
  } catch (e) {
    el.ctxStatus.say(e.message, "bad");
  }
  watching = false;
  el.ctxBtn.disabled = false;
  emit();
}

async function applyBudget() {
  const n = parseInt(el.budgetIn.value, 10);
  try {
    const b = await api("api/thinking-budget", {method: "POST", body: {budget: Number.isFinite(n) ? n : 0}});
    S.budget = b;
    el.budgetStatus.say(b.budget ? `Thinking stops after ${int(b.budget)} tokens.` : "No limit on thinking.", "good");
  } catch (e) {
    el.budgetStatus.say(e.message, "bad");
  }
}

async function saveKey() {
  setKey(el.key.value.trim());
  try {
    await api("metrics");
    el.keyStatus.say(getKey() ? "Saved. The server accepts it." : "Saved: no key.", "good");
    S.conn = "ok";
    refresh();
  } catch (e) {
    el.keyStatus.say(e.status === 401 ? "Saved, but the server refuses this key." : e.message, "bad");
  }
  emit();
}

// ---------------------------------------------------------------- MCP
function drawMcp() {
  const m = S.mcp;
  if (!m || !m.servers?.length) {
    el.mcp.replaceChildren(h("p", {class: "help"}, "None configured. Add servers under \"mcp\" in the run config, " +
      "as docs/API.md describes."));
    return;
  }
  el.mcp.replaceChildren(...m.servers.map((s) => {
    const tools = s.tools || [];
    const ok = !s.error && s.status !== "error";
    return h("div", {class: "mcp-row"},
      h("div", {class: "mcp-top"}, h("b", null, s.name), h("span", {class: `badge ${ok ? "good" : "bad"}`}, s.status),
        h("span", {class: "muted mono"}, s.transport), h("span", {class: "grow"}),
        h("span", {class: "num muted"}, `${tools.length} tool${tools.length === 1 ? "" : "s"}`)),
      h("div", {class: `help${s.error ? " bad" : ""}`}, s.error || tools.map((t) => t.name).join(", ") || "No tools"));
  }));
}

// ---------------------------------------------------------------- updates
async function loadUpdate(force) {
  try {
    const u = await api(force ? "api/update?force=1" : "api/update");
    let line;
    if (!u.enabled) {
      line = h("p", {class: "help"}, "Update checks are off. Unset TINTERO_UPDATE_CHECK to turn them on.");
    } else if (u.error) {
      line = h("p", {class: "status-line bad"}, `Could not check: ${u.error}`);
    } else if (u.latest && u.newer) {
      const tag = /^https?:\/\//i.test(u.latest.url || "")
        ? h("a", {href: u.latest.url, target: "_blank", rel: "noopener noreferrer"}, u.latest.tag) : u.latest.tag;
      line = h("p", {class: "status-line"}, tag, ` is out. You run v${u.current}.`,
        u.by_hand ? h("span", {class: "by-hand"}, h("code", null, u.by_hand)) : null);
    } else {
      line = h("p", {class: "status-line good"}, `v${u.current} is the latest.`);
    }
    el.update.replaceChildren(h("div", {class: "update-foot"}, line,
      h("button", {class: "btn small", type: "button", onclick: () => loadUpdate(true)}, "Check now")));
  } catch (e) {
    el.update.replaceChildren(h("p", {class: "status-line bad"}, e.message));
  }
}
