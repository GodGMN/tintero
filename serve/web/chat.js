// Chat: conversations kept in this browser, answers streamed from /v1/chat/completions with their thinking and speed.
import {S, ask, copy, h, headers, icon, int, n1, prefs, secs, select, setText, toggle} from "./lib.js";
import {render} from "./md.js";

const STORE = "tintero.chats";
const EFFORTS = ["auto", "none", "low", "medium", "high", "xhigh", "max"];
const EFFORT_LABEL = {auto: "Thinking: default", none: "Thinking: off", low: "Thinking: low", medium: "Thinking: medium",
  high: "Thinking: high", xhigh: "Thinking: extra high", max: "Thinking: max"};

let chats = load();
let cur = null;            // the conversation on screen
let pending = [];          // files attached to the next message
let running = null;        // {ctrl, msg} while an answer streams
const el = {};

function load() {
  try { return JSON.parse(localStorage.getItem(STORE)) || []; } catch { return []; }
}
function save() {
  // pictures stay in memory only: a few of them would fill the browser's storage
  const slim = chats.filter((c) => c.messages.length).map((c) => ({...c, messages: c.messages.map(({node, view, thinkOpen, thinkSpan, ...m}) => ({
    ...m, files: (m.files || []).map((f) => (f.kind === "image" || f.kind === "file" ? {name: f.name, kind: f.kind} : f)),
  }))}));
  try { localStorage.setItem(STORE, JSON.stringify(slim)); } catch { /* full: this session keeps them */ }
}
const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

// ---------------------------------------------------------------- layout
export function mount(root) {
  el.list = h("ul");
  el.inner = h("div", {class: "messages-inner"});
  el.messages = h("div", {class: "messages"}, el.inner);
  el.input = h("textarea", {rows: 1, placeholder: "Write a message", "aria-label": "Message"});
  el.input.addEventListener("input", grow);
  el.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  el.input.addEventListener("paste", (e) => {
    const files = [...(e.clipboardData?.files || [])];
    if (files.length) { e.preventDefault(); attach(files); }
  });
  el.file = h("input", {type: "file", multiple: true, hidden: true, onchange: () => { attach([...el.file.files]); el.file.value = ""; }});
  el.attached = h("div", {class: "attached"});
  el.effort = select({label: "Thinking", onchange: (v) => prefs.set({thinking: v}),
    options: EFFORTS.map((e) => ({value: e, label: EFFORT_LABEL[e]}))});
  el.ablate = toggle({label: "Ablate", title: "Apply the refusal direction to this request",
    onchange: (on) => prefs.set({ablate: on})});
  el.ablateWrap = el.ablate;
  el.mcp = toggle({label: "Tools", title: "Let the model call the server's MCP tools", onchange: (on) => prefs.set({mcp: on})});
  el.mcpWrap = el.mcp;
  el.model = select({label: "Model", title: "The base model or one of its LoRA adapters",
    onchange: (v) => prefs.set({model: v})});
  el.send = h("button", {class: "btn primary send", type: "button", onclick: () => (running ? stop() : send())});
  sendLabel();
  el.notice = h("div", {class: "composer-notice", role: "alert", hidden: true});
  el.hint = h("div", {class: "hint"});

  root.append(
    h("aside", {class: "chat-list"},
      h("button", {class: "btn new-chat", type: "button", onclick: () => open(null)}, icon("plus", 14), "New chat"), el.list),
    h("div", {class: "chat-main"},
      el.messages,
      h("div", {class: "composer"},
        h("div", {class: "composer-box"}, el.attached, el.input,
          h("div", {class: "row"},
            h("button", {class: "icon-btn", type: "button", title: "Attach files: text, code, PDF, Office documents or pictures",
              "aria-label": "Attach files", onclick: () => el.file.click()}, icon("clip", 18)),
            el.file, el.model, el.effort, el.ablateWrap, el.mcpWrap, h("span", {class: "grow"}), el.send)),
        el.notice, el.hint)));
  el.messages.addEventListener("dragover", (e) => e.preventDefault());
  el.messages.addEventListener("drop", (e) => { e.preventDefault(); attach([...(e.dataTransfer?.files || [])]); });
  const want = localStorage.getItem("tintero.chat.current");
  open(chats.find((c) => c.id === want) || null);
}

export function show() {
  update();
  setTimeout(() => el.input.focus(), 0);
}

export function update() {
  const hl = S.health || {};
  const p = prefs.get();
  el.effort.value = p.thinking || hl.defaults?.reasoning_effort || "auto";
  if (!EFFORTS.includes(el.effort.value)) el.effort.value = "auto";
  el.ablateWrap.hidden = !perRequestAblation();
  el.ablate.checked = p.ablate ?? !!hl.ablate?.default;
  const models = (S.models || []).map((x) => x.id);
  el.model.hidden = models.length < 2;
  if (models.length > 1 && el.model.dataset.ids !== models.join("\0")) {
    el.model.dataset.ids = models.join("\0");
    el.model.setOptions(models.map((id) => ({value: id, label: id})));
  }
  if (models.length > 1) el.model.value = models.includes(p.model) ? p.model : models[0];
  el.mcpWrap.hidden = !hl.mcp_tools;
  el.mcp.checked = !!p.mcp;
  const ready = hl.ready && S.conn === "ok";
  // only when the next message will not be answered right away
  setText(el.hint, ready ? "" : hl.unloaded ? "The model is unloaded. Your next message loads it."
    : "The model is still loading.");
  el.hint.hidden = ready;
  if (el.emptyName?.isConnected) setText(el.emptyName, hl.model_label || hl.model || "the model");
}

// the switch only when the engine takes ablate per request: otherwise false is a 400 (it is set at start)
const perRequestAblation = () => !!S.health?.ablate?.available && S.metrics?.engine?.ablate_per_request === 1;

function sendLabel() {
  el.send.replaceChildren(icon(running ? "stop" : "send", 14), running ? "Stop" : "Send");
  el.send.classList.toggle("primary", !running);
}

function grow() {
  el.input.style.height = "auto";
  el.input.style.height = `${Math.min(260, el.input.scrollHeight)}px`;
}

// ---------------------------------------------------------------- conversations
function open(chat) {
  if (running) stop();
  cur = chat || {id: uid(), title: "", created: Date.now(), messages: []};
  localStorage.setItem("tintero.chat.current", chat ? chat.id : "");
  drawList();
  drawMessages();
  el.input.focus();
}

async function remove(chat) {
  if (!await ask(`Delete "${chat.title || "this chat"}"?`, {action: "Delete", danger: true})) return;
  chats = chats.filter((c) => c !== chat);
  save();
  if (cur === chat) open(null); else drawList();
}

function drawList() {
  el.list.replaceChildren(...chats.map((c) => h("li", {class: c === cur ? "on" : ""},
    h("a", {href: "#chat", title: c.title, onclick: (e) => { e.preventDefault(); open(c); }}, c.title || "Untitled"),
    h("button", {type: "button", title: "Delete", "aria-label": `Delete ${c.title}`, onclick: () => remove(c)}, icon("close", 14)))));
}

function drawMessages() {
  el.inner.replaceChildren();
  if (!cur.messages.length) {
    const hl = S.health || {};
    el.inner.append(h("div", {class: "chat-empty"},
      h("h1", null, "Ask ", el.emptyName = h("em", null, hl.model_label || hl.model || "the model"), "."),
));
    return;
  }
  cur.messages.forEach((m, i) => el.inner.append(messageView(m, i)));
  scroll(true);
}

function messageView(m, i) {
  const node = h("div", {class: `msg ${m.role}`});
  m.node = node;
  m.view = null;
  paint(m, i);
  return node;
}

// One message's contents; also called on every streamed piece of an answer. An answer keeps its nodes from piece to
// piece and gets only what is new: rebuilt, the thinking box would lose its scroll position (and its open state)
// on every token.
function paint(m, i = cur.messages.indexOf(m)) {
  const node = m.node;
  if (!node) return;
  const last = i === cur.messages.length - 1;
  const streaming = m === running?.msg;
  const name = m.role === "user" ? "You" : (S.health?.model_label || S.health?.model || "Model");
  if (m.role === "user") {
    node.replaceChildren(h("div", {class: "who"}, name, msgTools(m, last)), h("div", {class: "body"}, m.content),
      m.files?.length ? h("div", {class: "files"}, m.files.map(fileChip)) : "");
    return;
  }
  let v = m.view;
  if (!v) {
    v = m.view = {tools: h("span", {class: "tools"}), toolKey: null, think: null, calls: h("div"), callsN: -1,
      body: h("div", {class: "md"}), shown: null, foot: h("div")};
    v.who = h("div", {class: "who"}, h("span", {class: "who-name"}, name), v.tools);
    node.replaceChildren(v.who, v.calls, v.body, v.foot);
  }
  const key = `${!!m.content}|${last && !running}`;
  if (v.toolKey !== key) { v.toolKey = key; v.tools.replaceWith(v.tools = msgTools(m, last)); }

  if (m.reasoning) {
    if (!v.think) {
      v.thinkLabel = h("span");
      v.thinkBody = h("div", {class: "think-body"});
      // the reader's choice is taken on the click itself (a click, or Enter on the summary): the toggle event comes
      // a task later, and a streamed piece painted in between would undo it
      const summary = h("summary", {onclick: () => {
        m.thinkOpen = !v.think.open;
        if (m.thinkOpen) requestAnimationFrame(() => {
          // opened while it thinks: at the newest line; opened afterwards: from the start, to read it
          v.thinkBody.scrollTop = m === running?.msg && !m.content ? v.thinkBody.scrollHeight : 0;
        });
      }}, v.thinkLabel);
      v.think = h("details", {class: "thinking"}, summary, v.thinkBody);
      // scrolled up to read while it thinks: it stays open when the answer starts (only the reader scrolls away from
      // the end; this code only ever scrolls to it)
      v.thinkBody.addEventListener("scroll", () => {
        const tb = v.thinkBody;
        if (m === running?.msg && !m.content && tb.scrollHeight - tb.scrollTop - tb.clientHeight >= 24) m.thinkOpen ??= true;
      }, {passive: true});
      v.thinkLen = 0;
      v.who.after(v.think);
    }
    const thinkingNow = streaming && !m.content;
    const took = m.stats?.think_s ?? (m.thinkSpan ? (m.thinkSpan[1] - m.thinkSpan[0]) / 1000 : null);
    setText(v.thinkLabel, thinkingNow ? "Thinking…" : took != null ? `Thought for ${secs(took)}` : "Thinking");
    v.think.classList.toggle("live", thinkingNow);
    const want = m.thinkOpen ?? thinkingNow;
    if (v.think.open !== want) v.think.open = want;
    const tb = v.thinkBody;
    if (m.reasoning.length < v.thinkLen) { tb.textContent = ""; v.thinkLen = 0; }
    if (m.reasoning.length > v.thinkLen) {
      // follows the end while the reader is there; scrolled up to read, it stays put
      const atEnd = tb.scrollHeight - tb.scrollTop - tb.clientHeight < 24;
      tb.append(m.reasoning.slice(v.thinkLen));
      v.thinkLen = m.reasoning.length;
      if (atEnd) tb.scrollTop = tb.scrollHeight;
    }
  }
  const n = m.tools?.length || 0;
  if (n !== v.callsN) { v.callsN = n; v.calls.replaceChildren(n ? toolLines(m.tools) : ""); }
  if (v.shown !== m.content) { v.shown = m.content; v.body.replaceChildren(render(m.content)); }
  v.body.classList.toggle("cursor", streaming);
  v.foot.replaceChildren(m.error ? h("div", {class: "error"}, m.error) : "",
    m.stats && !streaming ? statsView(m.stats) : "");
}

function msgTools(m, last) {
  const tools = h("span", {class: "tools"});
  if (m.content) {
    const b = h("button", {type: "button", onclick: () => copy(m.content, b)}, "Copy");
    tools.append(b);
  }
  if (m.role === "assistant" && last && !running) tools.append(h("button", {type: "button", onclick: retry}, "Retry"));
  return tools;
}

// the server's MCP tool calls in this answer: which tool, and how it went
function toolLines(events) {
  const calls = new Map();
  for (const e of events) {
    if (e.event === "call") calls.set(e.id, {name: e.name, server: e.server});
    if (e.event === "result" && calls.has(e.id)) Object.assign(calls.get(e.id), {done: e});
  }
  const lines = [...calls.values()].map((c) => {
    const r = c.done;
    const how = !r ? "running…" : r.skipped ? "not run" : r.ok === false ? "failed" : `${int(r.chars)} chars · ${secs(r.ms / 1000)}`;
    return h("div", {class: `tool-line${r && r.ok === false ? " bad" : ""}`}, "tool ", h("b", null, c.name),
      c.server ? ` (${c.server})` : "", ` · ${how}`);
  });
  if (events.some((e) => e.event === "limit")) lines.push(h("div", {class: "tool-line bad"}, "stopped at the tool-round limit"));
  return h("div", null, lines);
}

function statsView(s) {
  const bits = [];
  const add = (label, v) => v && bits.push(h("span", null, h("b", null, v), ` ${label}`));
  add("tok/s", s.tok_s ? n1(s.tok_s) : null);
  add("tokens", s.out ? int(s.out) : null);
  add("to first token", s.ttft != null ? secs(s.ttft) : null);
  add("prompt tokens", s.prompt ? int(s.prompt) : null);
  add("reused", s.cached ? int(s.cached) : null);
  if (s.finish === "length") bits.push(h("span", null, "cut at the token limit"));
  return h("div", {class: "stats"}, bits);
}

function fileChip(f, k, list) {
  const chip = h("span", {class: "chip"});
  if (f.kind === "image" && f.url) chip.append(h("img", {src: f.url, alt: ""}));
  chip.append(f.name);
  if (list === pending) {
    chip.append(h("button", {type: "button", "aria-label": `Remove ${f.name}`, onclick: () => {
      pending.splice(k, 1); drawPending();
    }}, "×"));
  }
  return chip;
}

function scroll(force) {
  if (force || atEnd()) el.messages.scrollTop = el.messages.scrollHeight;
}
// the reader is at the end of the conversation (asked before a repaint: after it, a long piece would look like a
// scroll upwards)
function atEnd() {
  const box = el.messages;
  return box.scrollHeight - box.scrollTop - box.clientHeight < 80;
}

// ---------------------------------------------------------------- attachments
const MAX_FILE = 64 * 2 ** 20;
const DOCUMENT = /\.(pdf|docx?|xlsx?|pptx?|od[tsp]|epub|rtf)$/i;

async function attach(files) {
  const hl = S.health || {};
  const limit = hl.max_text_file || 512 * 1024;
  for (const f of files) {
    try {
      if (f.size > MAX_FILE) { say(`${f.name}: files up to 64 MB can be attached.`); continue; }
      if (f.type.startsWith("image/")) {
        if (!hl.images) { say(`${f.name}: this model does not read pictures.`); continue; }
        pending.push({name: f.name, kind: "image", url: await readAs(f, "url")});
        continue;
      }
      // the server reads documents (PDF, Word, Excel, PowerPoint, OpenDocument, EPUB, RTF) and says why when it
      // cannot; anything else is sent as text unless its first bytes say it is binary
      if (DOCUMENT.test(f.name) || (await readAs(f.slice(0, 8192), "text")).includes("\u0000")) {
        pending.push({name: f.name, kind: "file", url: await readAs(f, "url")});
        continue;
      }
      const text = await readAs(f, "text");
      const cut = text.length > limit;
      pending.push({name: f.name + (cut ? " (cut)" : ""), kind: "text", text: cut ? text.slice(0, limit) : text});
    } catch (e) {
      say(`${f.name}: could not be read (${e.message || e}).`);
    }
  }
  drawPending();
}
// a short message under the composer (a file that cannot go, a request the server refused)
function say(text) {
  setText(el.notice, text);
  el.notice.hidden = !text;
}
function readAs(file, how) {
  return new Promise((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(r.result);
    r.onerror = () => fail(r.error);
    if (how === "url") r.readAsDataURL(file); else r.readAsText(file);
  });
}
function drawPending() {
  el.attached.replaceChildren(...pending.map(fileChip));
  if (pending.length) say("");
}

// ---------------------------------------------------------------- sending
function wire(m) {
  if (m.role === "assistant") {
    const out = {role: "assistant", content: m.content || ""};
    if (S.health?.history_thinking && m.reasoning) out.reasoning_content = m.reasoning;
    return out;
  }
  const files = m.files || [];
  const texts = files.filter((f) => f.kind === "text").map((f) => `File: ${f.name}\n\`\`\`\n${f.text}\n\`\`\``);
  const text = [m.content, ...texts].filter(Boolean).join("\n\n");
  const others = files.filter((f) => f.kind === "image" || f.kind === "file");
  if (!others.length) return {role: "user", content: text};
  return {role: "user", content: [{type: "text", text: text || " "}, ...others.map((f) => {
    if (!f.url) return {type: "text", text: `[${f.name}: not kept after reloading the page]`};
    return f.kind === "image" ? {type: "image_url", image_url: {url: f.url}}
      : {type: "file", file: {filename: f.name, file_data: f.url}};
  })]};
}

function body() {
  const p = prefs.get();
  const hl = S.health || {};
  const msgs = [];
  if (p.system?.trim()) msgs.push({role: "system", content: p.system.trim()});
  for (const m of cur.messages) if (m !== running?.msg) msgs.push(wire(m));
  const req = {model: el.model.hidden ? hl.model : el.model.value, messages: msgs, stream: true, stream_options: {include_usage: true}};
  const effort = el.effort.value;
  if (effort && effort !== "auto") req.reasoning_effort = effort;
  for (const k of ["temperature", "top_p", "top_k", "min_p", "max_tokens"]) {
    if (p[k] !== undefined && p[k] !== null && p[k] !== "") req[k] = Number(p[k]);
  }
  if (perRequestAblation()) req.ablate = el.ablate.checked;
  if (hl.mcp_tools && el.mcp.checked) req.tintero_mcp = true;
  return req;
}

function send() {
  const text = el.input.value.trim();
  if (running || (!text && !pending.length)) return;
  if (!cur.messages.length) {
    cur.title = (text || pending[0]?.name || "Untitled").replace(/\s+/g, " ").slice(0, 60);
    chats.unshift(cur);
    localStorage.setItem("tintero.chat.current", cur.id);
  }
  const m = {role: "user", content: text, files: pending};
  say("");
  pending = [];
  drawPending();
  el.input.value = "";
  grow();
  if (cur.messages.length === 0) el.inner.replaceChildren();
  cur.messages.push(m);
  el.inner.append(messageView(m));
  drawList();
  answer(m);
}

function retry() {
  if (running) return;
  const last = cur.messages[cur.messages.length - 1];
  if (last?.role !== "assistant") return;
  cur.messages.pop();
  last.node?.remove();
  say("");
  answer(null);
}

function stop() {
  running?.ctrl.abort();
}

// `asked`: the user message send() just added (taken back if the server refuses the request), null on Retry
async function answer(asked) {
  const msg = {role: "assistant", content: "", reasoning: "", stats: null};
  const ctrl = new AbortController();
  const chat = cur;                  // the user may open another chat while this one streams
  running = {ctrl, msg};
  chat.messages.push(msg);
  el.inner.append(messageView(msg));
  scroll(true);
  sendLabel();

  const t0 = performance.now();
  let first = null, thinkEnd = null, usage = null, finish = null, timings = null;
  let frame = 0;
  const repaint = () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (cur !== chat) return;
      const follow = atEnd();
      paint(msg);
      if (follow) scroll(true);
    });
  };
  const handle = (event) => {
    for (const line of event.split("\n")) {
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (!data || data === "[DONE]") continue;
      let j;
      try { j = JSON.parse(data); } catch { continue; }
      if (j.error) throw new Error(j.error.message || JSON.stringify(j.error));
      if (j.usage) usage = j.usage;
      if (j.timings) timings = j.timings;
      if (j.tintero_mcp) { (msg.tools ||= []).push(j.tintero_mcp); repaint(); }
      const c = j.choices?.[0];
      if (!c) continue;
      if (c.finish_reason) finish = c.finish_reason;
      const d = c.delta || {};
      const think = d.reasoning_content || d.reasoning;
      if (think) { first ??= performance.now(); msg.reasoning += think; }
      if (d.content) {
        first ??= performance.now();
        if (msg.reasoning && thinkEnd === null) { thinkEnd = performance.now(); msg.thinkSpan = [first, thinkEnd]; }
        msg.content += d.content;
      }
      if (think || d.content) repaint();
    }
  };
  let refused = null;
  try {
    const r = await fetch("v1/chat/completions", {method: "POST", signal: ctrl.signal,
      headers: headers({"Content-Type": "application/json"}), body: JSON.stringify(body())});
    if (!r.ok) {
      let detail = `HTTP ${r.status}`;
      try { const j = await r.json(); detail = j.error?.message || detail; } catch { /* not JSON */ }
      refused = r.status === 401 ? "The server needs an API key: add it in Settings." : detail;
      throw new Error(refused);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    const drain = () => {
      buf = buf.replace(/\r\n?/g, "\n");
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const event = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        handle(event);
      }
    };
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      if (buf.endsWith("\r")) continue;          // its \n may come in the next piece
      drain();
    }
    buf += dec.decode();
    drain();
    if (buf.trim()) handle(buf);
  } catch (e) {
    if (e.name !== "AbortError") msg.error = String(e.message || e);
    else finish = "stopped";
  }
  if (refused !== null) {
    // the server refused the request itself (a file it cannot read, too long a prompt): the turn is taken back,
    // so the conversation does not carry a message every later request would be refused for
    chat.messages.splice(chat.messages.indexOf(msg), 1);
    msg.node?.remove();
    if (asked) {
      chat.messages.splice(chat.messages.indexOf(asked), 1);
      asked.node?.remove();
      if (cur === chat) {
        el.input.value = asked.content;
        grow();
        pending = asked.files || [];
        drawPending();
      }
    }
    if (running?.msg === msg) running = null;
    sendLabel();
    if (cur === chat) {
      say(refused);
      if (!chat.messages.length) drawMessages();
      else paint(chat.messages[chat.messages.length - 1]);
    }
    if (!chat.messages.length) { chats = chats.filter((c) => c !== chat); drawList(); }
    save();
    return;
  }
  const end = performance.now();
  if (frame) cancelAnimationFrame(frame);
  const out = usage?.completion_tokens;
  msg.stats = {
    ttft: first ? (first - t0) / 1000 : null,
    think_s: msg.reasoning ? ((thinkEnd ?? end) - (first ?? t0)) / 1000 : null,
    out, prompt: usage?.prompt_tokens, cached: usage?.prompt_tokens_details?.cached_tokens,
    tok_s: timings?.predicted_per_second || (out && first && end > first ? out / ((end - first) / 1000) : null),
    finish,
  };
  if (finish === "stopped" && !msg.error) msg.error = "Stopped.";
  if (running?.msg === msg) {
    running = null;
    sendLabel();
  }
  if (cur === chat) {
    const follow = atEnd();
    paint(msg);
    const prev = chat.messages[chat.messages.length - 2];
    if (prev) paint(prev);
    if (follow) scroll(true);
  }
  save();
}
