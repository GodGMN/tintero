// Monitor: decode and prefill speed, what the server is doing now, the hardware, totals and the last requests.
import {S, bar, clear, clock, gib, h, int, n1, secs, setText, since, spark, tokens} from "./lib.js";
import {serverState, stateLabel} from "./app.js";

let all = false;
export const showAll = () => all && !document.getElementById("page-monitor").hidden;

const el = {};
function card(cls, title, aside, ...body) {
  return h("div", {class: `card ${cls}`}, h("div", {class: "card-head"}, h("h2", null, title), aside), ...body);
}

function figure(key, title, unit) {
  const value = h("div", {class: "value idle"}, "–");
  const sub = h("div", {class: "sub"});
  const line = spark();
  const facts = h("div", {class: "facts"});
  el[key] = {value, sub, line, facts, unit};
  return card("figure", title, h("span", {class: "aside"}, unit), h("div", {class: "figure-main"}, value, sub), line, facts);
}

// one hardware reading: its name and value, the last minute as a line, and what the value is out of
function tile(key, label, max) {
  const val = h("b", null, "–");
  const detail = h("span", {class: "detail"});
  const line = spark("ink");
  const root = h("div", {class: "tile"}, h("div", {class: "tile-head"}, h("span", null, label), val), line, detail);
  el[key] = {val, detail, line, root, max};
  return root;
}

// where the engine put the routed experts (VRAM, pinned RAM, the model file) and how often decode found them in VRAM
function expertsCard() {
  const seg = (cls) => h("i", {class: cls});
  el.experts = {
    total: h("span", {class: "aside"}), hit: h("div", {class: "big"}, "–"), hitLabel: h("div", {class: "big-label"}),
    vram: seg("vram"), ram: seg("ram"), disk: seg("disk"),
    legend: h("div", {class: "legend"}), facts: h("dl", {class: "kv"}),
  };
  const x = el.experts;
  x.root = card("experts", "Expert cache", x.total,
    h("div", {class: "big-row"}, x.hit, x.hitLabel),
    h("div", {class: "stack", role: "img", "aria-label": "Experts in VRAM, RAM and on disk"}, x.vram, x.ram, x.disk),
    x.legend, x.facts);
  x.root.hidden = true;
  return x.root;
}

export function mount(root) {
  el.memnote = h("div", {class: "memnote", hidden: true});
  el.nowTitle = h("div", {class: "now-title"}, "–");
  // in idle the card describes the loaded model; while a request runs (or the model is not ready) it says the state
  el.modelHead = h("div", {class: "card-head"}, h("h2", null, "Model"), el.modelSize = h("span", {class: "aside"}));
  el.modelRow = h("div", {class: "big-row"}, el.modelQuant = h("div", {class: "big"}),
    el.modelName = h("div", {class: "big-label"}));
  el.nowBar = bar("cobalt");
  el.nowLines = h("dl", {class: "kv now-lines"});
  el.hwName = h("div", {class: "hw-name"});
  el.totals = h("div", {class: "totals"});
  el.guard = h("span", {class: "guard", hidden: true});
  el.tbody = h("tbody");
  el.reqAside = h("span", {class: "aside"});
  el.allBtn = h("button", {class: "btn small quiet", onclick: () => { all = !all; update(); }}, "Show all");
  el.empty = h("div", {class: "empty"}, "No requests yet. Send one from Chat or any OpenAI or Anthropic client.");

  root.append(el.memnote, h("div", {class: "mon-grid"},
    figure("decode", "Decode", "tokens/s"),
    figure("prefill", "Prefill", "tokens/s"),
    el.now = h("div", {class: "card now"}, el.modelHead, el.modelRow, el.nowTitle, el.nowBar, el.nowLines),
    expertsCard(),
    card("hardware", "Hardware", h("span", {class: "aside"}, "last minute"), el.hwName,
      h("div", {class: "tiles"}, tile("vram", "VRAM"), tile("gpu", "GPU", 100), tile("temp", "GPU temperature", 95),
        tile("power", "Power"), tile("ram", "RAM"), tile("cpu", "CPU", 100), tile("pcie", "PCIe in"),
        tile("disk", "Disk read"))),
    card("requests-card", "Requests", h("span", {class: "head-tools"}, el.reqAside, el.allBtn),
      h("div", {class: "totals-strip"}, h("span", {class: "since"}, "Since start ", el.sinceAside = h("b")), el.totals, el.guard),
      h("div", {class: "table-wrap"}, h("table", {class: "requests"},
        h("thead", null, h("tr", null,
          h("th", null, "Time"), h("th", null, "API"), h("th", null, "Prompt"), h("th", {class: "opt"}, "Reused"),
          h("th", null, "Output"), h("th", null, "Prefill t/s"), h("th", null, "Decode t/s"),
          h("th", {class: "opt"}, "Drafts kept"),
          el.hitHead = h("th", {class: "opt", hidden: true}, "Hit rate"),
          h("th", null, "Duration"), h("th", null, "End"))),
        el.tbody), el.empty))));
}

export function show() { update(); }

const FINISH = {stop: "done", length: "length", tool_calls: "tool call", disconnect: "client left", cancel: "cancelled",
  error: "error", abort: "cancelled"};

function lastRow(m, key) {
  return (m.requests || []).find((r) => typeof r[key] === "number");
}

export function update() {
  const m = S.metrics;
  if (!m || !el.decode) return;
  const live = m.live || {}, hist = m.history || {}, hw = m.hardware || {}, st = m.hardware_static || {};
  const tot = m.totals || {};
  const state = serverState();

  // --- decode
  const d = el.decode;
  const lastD = lastRow(m, "decode_tok_s");
  if (state === "generating" && live.tok_s) {
    setText(d.value, n1(live.tok_s)); d.value.classList.remove("idle");
    setText(d.sub, "live");
  } else {
    setText(d.value, lastD ? n1(lastD.decode_tok_s) : "–"); d.value.classList.add("idle");
    setText(d.sub, lastD ? `${since(lastD.time)} ago` : "");
  }
  d.line.draw(hist.tok_s);
  const decodeMean = tot.decode_ms ? tot.output_tokens / (tot.decode_ms / 1000) : null;
  d.facts.replaceChildren(
    h("div", null, h("b", null, n1(tot.peak_decode && (tot.peak_decode.tok_s ?? tot.peak_decode))), h("span", null, "peak")),
    h("div", null, h("b", null, n1(decodeMean)), h("span", null, "average")),
    drafting(m));

  // --- prefill
  const p = el.prefill;
  const lastP = lastRow(m, "prefill_tok_s");
  if (state === "reading" && live.prompt_total) {
    setText(p.value, live.prefill_tok_s_mean ? n1(live.prefill_tok_s_mean) : "…"); p.value.classList.remove("idle");
    setText(p.sub, `reading ${int(live.prompt_read)} of ${int(live.prompt_total)} tokens`);
  } else {
    setText(p.value, lastP ? n1(lastP.prefill_tok_s) : "–"); p.value.classList.add("idle");
    setText(p.sub, lastP ? `${since(lastP.time)} ago` : "");
  }
  p.line.draw(hist.prefill_tok_s_mean);
  const prefillMean = tot.prompt_ms ? (tot.prompt_tokens - (tot.reused || 0)) / (tot.prompt_ms / 1000) : null;
  const reusedPct = tot.prompt_tokens ? (100 * (tot.reused || 0)) / tot.prompt_tokens : null;
  p.facts.replaceChildren(
    h("div", null, h("b", null, n1(prefillMean)), h("span", null, "average")),
    h("div", null, h("b", null, reusedPct === null ? "–" : `${reusedPct.toFixed(0)}%`), h("span", null, "reused")));

  // --- now
  const idle = state === "idle";
  el.modelHead.hidden = el.modelRow.hidden = !idle;
  el.nowTitle.hidden = idle;
  el.now.classList.toggle("model", idle);
  setText(el.nowTitle, stateLabel(state));
  const lines = [];
  const line = (k, v) => lines.push(h("dt", null, k), h("dd", null, v));
  if (idle) model(m.engine || {}, (m.requests || [])[0], line);
  if (state === "reading" && live.prompt_total) {
    el.nowBar.hidden = false; el.nowBar.set(live.prompt_read / live.prompt_total);
  } else if (state === "generating" && live.max_tokens) {
    el.nowBar.hidden = false; el.nowBar.set((live.generated || 0) / live.max_tokens);
  } else {
    el.nowBar.hidden = true;
  }
  if (state === "generating" || state === "reading") {
    if (live.phase) line("Phase", live.phase);
    if (live.prompt_tokens) line("Prompt", `${int(live.prompt_tokens)} tokens`);
    if (live.generated != null) line("Written", `${int(live.generated)}${live.max_tokens ? ` of ${int(live.max_tokens)}` : ""} tokens`);
    line("Running for", secs(live.elapsed_s));
  }
  const places = S.status?.concurrency?.serving || S.health?.active_slots || 1;
  const waited = S.status?.activity?.queue?.first_waited_s;
  if (places > 1 || live.queued) {
    line("Answering", `${live.active || 0} of ${places}`);
    if (live.queued) line("Waiting", waited ? `${live.queued}, for ${secs(waited)}` : `${live.queued}`);
  }
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) line("Reload", `${tokens(rl.from)} → ${tokens(rl.to)}`);
  if (rl && rl.state === "failed" && rl.error) line("Last reload", "failed");
  for (const mp of live.media_preparation || []) line("Preparing media", `${mp.stage || ""} · ${secs(mp.elapsed_s)}`);
  el.nowLines.replaceChildren(...lines);

  // --- hardware
  const gpuName = st.gpu_name ? `${st.gpu_name}${st.gpu_count > 1 ? ` × ${st.gpu_count}` : ""}` : "No GPU telemetry";
  const pcie = hw.gpu_pcie_gen ? `PCIe ${hw.gpu_pcie_gen}.0 x${hw.gpu_pcie_width || "?"}` : "";
  el.hwName.replaceChildren(h("b", null, gpuName), pcie ? h("span", null, pcie) : "",
    st.cpu_name ? h("span", null, st.cpu_name) : "");
  const pctOf = (u, t) => `${Math.round((100 * u) / t)}%`;
  const vt = hw.gpu_mem_total, vu = hw.gpu_mem_used;
  reading(el.vram, vt ? `${gib(vu)} GB` : "–", vt ? `${pctOf(vu, vt)} of ${gib(vt)} GB` : "", hist.gpu_mem_used, vt);
  reading(el.gpu, hw.gpu_util != null ? `${Math.round(hw.gpu_util)}%` : "–", "", hist.gpu_util);
  const rt = hw.ram_total, ru = hw.ram_used;
  reading(el.ram, rt ? `${gib(ru)} GB` : "–", rt ? `${pctOf(ru, rt)} of ${gib(rt)} GB` : "", hist.ram_used, rt);
  reading(el.cpu, hw.cpu != null ? `${Math.round(hw.cpu)}%` : "–", "", hist.cpu);
  reading(el.temp, hw.gpu_temp != null ? `${Math.round(hw.gpu_temp)} °C` : "–", "", hist.gpu_temp);
  reading(el.power, hw.gpu_power != null ? `${Math.round(hw.gpu_power)} W` : "–",
    hw.gpu_power_limit ? `of ${Math.round(hw.gpu_power_limit)} W` : "", hist.gpu_power, hw.gpu_power_limit);
  // experts that do not fit in VRAM come over PCIe (NVIDIA reports it) or from the disk
  traffic(el.pcie, hw.gpu_pcie_rx_mb, hist.gpu_pcie_rx_mb);
  traffic(el.disk, hw.disk_read_mb, hist.disk_read_mb);
  experts(m.experts, lastRow(m, "hit_rate"));

  // --- totals
  setText(el.sinceAside, tot.since ? `${since(tot.since)}` : "");
  const row = (k, v) => [h("span", null, h("b", null, v), ` ${k}`)];
  el.totals.replaceChildren(
    ...row("requests", int(tot.requests)), ...row("prompt tokens", tokens(tot.prompt_tokens)),
    ...row("reused", tokens(tot.reused)), ...row("output tokens", tokens(tot.output_tokens)),
    ...row("reading", secs((tot.prompt_ms || 0) / 1000)), ...row("writing", secs((tot.decode_ms || 0) / 1000)));
  const g = m.loop_guard || {};
  const acted = (g.detected || 0) + (g.stopped || 0) + (g.thinking_closed || 0) + (g.tool_blocked || 0);
  el.guard.hidden = !acted;
  if (acted) {
    const did = [[g.detected, "loops caught"], [g.thinking_closed, "thinking closed"], [g.stopped, "answers stopped"],
      [g.tool_blocked, "tool calls blocked"]].filter(([n]) => n).map(([n, what]) => `${n} ${what}`);
    setText(el.guard, `Loop guard: ${did.join(", ")}`);
  }

  // --- requests
  const rows = m.requests || [];
  const hits = rows.some((r) => typeof r.hit_rate === "number");
  el.hitHead.hidden = !hits;
  clear(el.tbody);
  for (const r of rows) {
    const drafts = r.drafts_offered ? `${Math.round((100 * (r.drafts_accepted || 0)) / r.drafts_offered)}%` : "–";
    el.tbody.append(h("tr", {class: r.finish === "error" ? "err" : ""},
      h("td", null, clock(r.time)), h("td", null, r.api || "–"),
      h("td", null, tokens(r.prompt_tokens)), h("td", {class: "opt"}, r.reused ? tokens(r.reused) : "–"),
      h("td", null, tokens(r.output_tokens)), h("td", null, n1(r.prefill_tok_s)),
      h("td", {class: "hi"}, n1(r.decode_tok_s)), h("td", {class: "opt"}, drafts),
      hits && h("td", {class: "opt"}, pct(r.hit_rate)),
      h("td", null, secs(r.duration_s)), h("td", null, FINISH[r.finish] || r.finish || "–")));
  }
  el.empty.hidden = rows.length > 0;
  setText(el.reqAside, m.requests_kept ? `${rows.length} of ${m.requests_kept}` : "");
  el.allBtn.hidden = !m.requests_kept || m.requests_kept <= 12;
  setText(el.allBtn, all ? "Show last 12" : "Show all");

  const note = S.status && S.status.memory_note;
  el.memnote.hidden = !note;
  setText(el.memnote, note || "");
}

// drafted tokens the model kept, over the requests shown; which drafter, when the engine says
function drafting(m) {
  let offered = 0, kept = 0;
  for (const r of m.requests || []) { offered += r.drafts_offered || 0; kept += r.drafts_accepted || 0; }
  return h("div", null, h("b", null, offered ? `${Math.round((100 * kept) / offered)}%` : "–"), h("span", null, "drafts kept"));
}

// the idle card: the model file's quantization and name, its context, its drafters and the last request
function model(e, last, line) {
  const w = e.weights || {};
  const name = w.name || e.model || "–";
  setText(el.modelQuant, w.quant || name);
  el.modelQuant.classList.toggle("words", !w.quant);
  setText(el.modelName, w.quant ? name.replace(new RegExp(`[-_.]${w.quant}$`, "i"), "") : "");
  setText(el.modelSize, w.bytes ? `${gib(w.bytes)} GB` : "");
  if (e.max_context) line("Context", `${int(e.max_context)} tokens`);
  const modes = e.speculation || [];
  line("Drafter", modes.length ? modes.join(" + ") : "off");
  if (e.images) line("Input", S.health?.videos ? "text, images, video" : "text and images");
  if (last) {
    line("Last request", `${tokens(last.output_tokens)} tokens · ${secs(last.duration_s)}`);
    line("Idle for", since(last.time + (last.duration_s || 0)));
  }
}

function reading(t, value, detail, series, max) {
  setText(t.val, value);
  setText(t.detail, detail);
  t.line.draw(series, max ?? t.max);
}

function traffic(t, now, series) {
  const known = (series || []).some((x) => typeof x === "number") || typeof now === "number";
  t.root.hidden = !known;
  if (!known) return;
  const mb = (x) => `${x >= 100 ? Math.round(x) : x.toFixed(1)} MB/s`;
  const peak = Math.max(0, ...(series || []).map((x) => x || 0));
  reading(t, typeof now === "number" ? mb(now) : "–", peak ? `peak ${mb(peak)}` : "", series);
}

const pct = (x) => (typeof x === "number" ? `${(100 * x).toFixed(x >= 0.995 || x === 0 ? 0 : 1)}%` : "–");
const mib = (x) => (x >= 1024 ? `${(x / 1024).toFixed(1)} GB` : `${Math.round(x)} MB`);

// the startup split as one stacked bar, and the decode hit rate: the session's, and the last request that reported one
function experts(e, last) {
  const x = el.experts;
  x.root.hidden = !e || !e.total;
  if (x.root.hidden) return;
  const parts = [["vram", "VRAM", e.vram], ["ram", "RAM", e.ram], ["disk", "Disk", e.disk]];
  for (const [key, , n] of parts) x[key].style.width = `${(100 * (n || 0)) / e.total}%`;
  setText(x.total, `${int(e.total)} experts`);
  x.legend.replaceChildren(...parts.filter(([, , n]) => n).map(([key, label, n]) =>
    h("span", {class: key}, h("i"), `${label} `, h("b", null, int(n)))));
  const session = e.hit_rate_session;
  const allIn = e.vram === e.total;
  setText(x.hit, typeof session === "number" ? pct(session) : allIn ? "All in VRAM" : "–");
  x.hit.classList.toggle("words", typeof session !== "number");
  setText(x.hitLabel, typeof session === "number" ? "hit rate" : "");
  const facts = [];
  const fact = (k, v) => facts.push(h("dt", null, k), h("dd", null, v));
  if (last) fact("Last request", pct(last.hit_rate));
  if (e.lookups_session) fact("Lookups", int(e.lookups_session));
  if (e.upload_mib_session) fact("Copied to VRAM", mib(e.upload_mib_session));
  if (e.disk_mib_session) fact("Read from disk", mib(e.disk_mib_session));
  x.facts.replaceChildren(...facts);
}
