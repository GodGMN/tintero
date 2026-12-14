// Settings: the server's context size and thinking budget (for every client), chat defaults and the API key (this
// browser), how to connect other tools, the MCP servers and updates.
import {S, api, copy, ctx, emit, getKey, h, int, prefs, setKey, setText, tokens} from "./lib.js";

const el = {};
let loaded = false;

function setting(label, help, control, extra) {
  return h("div", {class: "setting"}, h("div", {class: "label"}, label), h("div", {class: "control"}, control),
    help ? h("div", {class: "help"}, help) : null, extra || null);
}
function status() {
  const s = h("div", {class: "status-line help"});
  s.say = (text, kind = "") => { s.className = `status-line help ${kind}`; s.textContent = text || ""; };
  return s;
}
function snippet(text) {
  const btn = h("button", {class: "btn small", type: "button", onclick: () => copy(btn.text, btn)}, "Copy");
  const code = h("code");
  const box = h("div", {class: "snippet"}, h("pre", null, code), btn);
  box.set = (t) => { btn.text = t; setText(code, t); };
  box.set(text);
  return box;
}

export function mount(root) {
  // --- server
  el.facts = h("dl", {class: "kv"});
  el.ctxIn = h("input", {type: "number", step: 1024, "aria-label": "Context size in tokens"});
  el.ctxBtn = h("button", {class: "btn", type: "button", onclick: applyContext}, "Apply");
  el.ctxHelp = h("span");
  el.ctxStatus = status();
  el.budgetIn = h("input", {type: "number", min: 0, step: 256, "aria-label": "Thinking budget in tokens"});
  el.budgetBtn = h("button", {class: "btn", type: "button", onclick: applyBudget}, "Apply");
  el.budgetStatus = status();
  el.budget = setting("Thinking budget",
    "Most tokens an answer may spend thinking. 0 means no limit. Applies to every client at once.",
    [el.budgetIn, el.budgetBtn], el.budgetStatus);

  // --- chat defaults
  const p = prefs.get();
  el.system = h("textarea", {placeholder: "None", "aria-label": "System prompt"});
  el.system.value = p.system || "";
  el.system.addEventListener("change", () => prefs.set({system: el.system.value}));
  el.sampling = {};
  const num = (key, label, step, help) => {
    const i = h("input", {type: "number", step, "aria-label": label});
    i.value = p[key] ?? "";
    i.addEventListener("change", () => prefs.set({[key]: i.value === "" ? undefined : Number(i.value)}));
    el.sampling[key] = i;
    return setting(label, help, i);
  };

  // --- API key
  el.key = h("input", {type: "password", autocomplete: "off", placeholder: "No key", "aria-label": "API key"});
  el.key.value = getKey();
  el.keyStatus = status();

  // --- connect
  el.urls = h("dl", {class: "kv"});
  el.snipOpenAI = snippet("");
  el.snipClaude = snippet("");
  el.snipCurl = snippet("");

  // --- MCP and updates
  el.mcp = h("div");
  el.update = h("div");

  root.append(h("div", {class: "settings"},
    h("section", null,
      h("h2", {class: "section"}, "This server", h("span", {class: "aside"}, "changes apply to every client")),
      el.facts,
      setting("Context size", el.ctxHelp, [el.ctxIn, el.ctxBtn], el.ctxStatus),
      el.budget),
    h("section", null,
      h("h2", {class: "section"}, "Chat defaults", h("span", {class: "aside"}, "this browser only")),
      h("div", {class: "setting block"}, h("div", {class: "label"}, "System prompt"), el.system),
      num("temperature", "Temperature", 0.05, null),
      num("top_p", "Top-p", 0.01, null),
      num("top_k", "Top-k", 1, null),
      num("min_p", "Min-p", 0.01, null),
      num("max_tokens", "Answer length limit", 256, "Tokens. Empty: whatever the context has left."),
      h("p", {class: "help muted"}, "Empty fields use the model's own settings.")),
    h("section", null,
      h("h2", {class: "section"}, "API key", h("span", {class: "aside"}, "this browser only")),
      setting("Key", "Only needed when the server was started with --api-key or TINTERO_API_KEY.",
        [el.key, h("button", {class: "btn", type: "button", onclick: saveKey}, "Save")], el.keyStatus)),
    h("section", null, h("h2", {class: "section"}, "Updates"), el.update),
    h("section", {class: "wide"},
      h("h2", {class: "section"}, "Connect your tools",
        h("span", {class: "aside"}, "OpenAI and Anthropic APIs on the same port")),
      el.urls,
      h("p", {class: "kicker"}, "OpenAI SDK"), el.snipOpenAI,
      h("p", {class: "kicker"}, "Claude Code and Anthropic SDK"), el.snipClaude,
      h("p", {class: "kicker"}, "curl"), el.snipCurl),
    h("section", {class: "wide"}, h("h2", {class: "section"}, "MCP servers"), el.mcp)));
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
    if (document.activeElement !== el.budgetIn) el.budgetIn.value = b.budget;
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
    ...fact("Model", hl.model_label || hl.model || "–"),
    ...fact("Version", hl.version ? `v${hl.version}` : "–"),
    ...fact("Context", hl.max_context ? `${int(hl.max_context)} tokens` : "–"),
    ...fact("Conversations at once", S.status?.concurrency?.serving || hl.active_slots || 1),
    ...fact("Pictures", hl.images ? "yes" : "no"),
    ...fact("API key", hl.api_key ? "required" : "not set"),
    ...(hl.ablate?.available ? fact("Ablation", S.metrics?.engine?.ablate_per_request !== 1 ? "on for every request"
      : hl.ablate.default ? "on by default, per request" : "off by default, per request") : []));
  if (c) {
    el.ctxIn.min = c.min;
    el.ctxIn.max = c.max;
    const tested = c.tested && c.tested < c.max ? ` Tested up to ${ctx(c.tested)}.` : "";
    const load = c.load_s ? ` The last load took ${Math.round(c.load_s)} s.` : "";
    setText(el.ctxHelp, `Tokens, from ${ctx(c.min)} to ${ctx(c.max)}. Changing it reloads the model.${tested}${load}`);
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
  el.urls.replaceChildren(
    ...fact("OpenAI base URL", `${base}/v1`),
    ...fact("Anthropic base URL", base),
    ...fact("Model", model));
  const py = JSON.stringify;          // a JSON string is a Python string literal
  el.snipOpenAI.set(`from openai import OpenAI\n\nclient = OpenAI(base_url=${py(`${base}/v1`)}, api_key=${py(key)})\n` +
    `r = client.chat.completions.create(model=${py(model)}, messages=[{"role": "user", "content": "Hello"}])\n` +
    `print(r.choices[0].message.content)`);
  el.snipClaude.set(`ANTHROPIC_BASE_URL=${sh(base)} ANTHROPIC_AUTH_TOKEN=${sh(key)} ANTHROPIC_MODEL=${sh(model)} claude`);
  const req = JSON.stringify({model, messages: [{role: "user", content: "Hello"}]});
  el.snipCurl.set(`curl ${sh(`${base}/v1/chat/completions`)} \\\n  -H 'Content-Type: application/json'` +
    (hl.api_key ? ` \\\n  -H ${sh(`Authorization: Bearer ${key}`)}` : "") + ` \\\n  -d ${sh(req)}`);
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
  if (!confirm(`Reload the model with a ${int(n)}-token context? Requests wait until it is back.`)) return;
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
    el.mcp.replaceChildren(h("p", {class: "muted"}, "None configured. Add servers under \"mcp\" in the run config; " +
      "see docs/API.md."));
    return;
  }
  el.mcp.replaceChildren(...m.servers.map((s) => setting(
    [s.name, " ", h("span", {class: "muted mono"}, `${s.transport} · ${s.status}`)],
    s.error ? s.error : (s.tools || []).map((t) => t.name).join(", ") || "No tools",
    h("span", {class: "num"}, `${(s.tools || []).length} tools`))));
}

// ---------------------------------------------------------------- updates
async function loadUpdate(force) {
  try {
    const u = await api(force ? "api/update?force=1" : "api/update");
    const rows = [setting("Running", null, h("span", {class: "num"}, `v${u.current}`))];
    if (!u.enabled) {
      rows.push(h("p", {class: "muted"}, "Update checks are off (TINTERO_UPDATE_CHECK=0)."));
    } else if (u.error) {
      rows.push(h("p", {class: "status-line bad"}, `Could not check: ${u.error}`));
    } else if (u.latest) {
      rows.push(setting("Latest", u.latest.summary,
        /^https?:\/\//i.test(u.latest.url || "")
          ? h("a", {href: u.latest.url, target: "_blank", rel: "noopener noreferrer", class: "num"}, u.latest.tag)
          : h("span", {class: "num"}, u.latest.tag)));
      if (u.newer && u.by_hand) rows.push(h("p", {class: "status-line"}, `To update: ${u.by_hand}`));
      if (!u.newer) rows.push(h("p", {class: "status-line good"}, "Up to date."));
    }
    rows.push(h("button", {class: "btn small", type: "button", onclick: () => loadUpdate(true)}, "Check now"));
    el.update.replaceChildren(...rows);
  } catch (e) {
    el.update.replaceChildren(h("p", {class: "status-line bad"}, e.message));
  }
}
