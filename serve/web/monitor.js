// Monitor: decode and prefill speed, what the server is doing now, the hardware, totals and the last requests.
import {S, bar, clear, clock, ctx, gib, h, int, n1, secs, setText, since, spark, tokens} from "./lib.js";
import {serverState, stateLabel} from "./app.js";

let all = false;
export const showAll = () => all && !document.getElementById("page-monitor").hidden;

const el = {};
function figure(key, title, unit) {
  const value = h("div", {class: "value idle"}, "–");
  const sub = h("div", {class: "sub"});
  const line = spark();
  const facts = h("div", {class: "facts"});
  el[key] = {value, sub, line, facts, unit};
  return h("div", {class: "panel figure"}, h("p", {class: "kicker"}, title, h("span", {class: "aside"}, unit)),
    value, sub, line, facts);
}

function meter(key, label) {
  const val = h("b", null, "–");
  const detail = h("span");
  const b = bar(key === "vram" ? "cobalt" : "");
  const line = spark("ink");
  el[key] = {val, detail, bar: b, line};
  return h("div", {class: "meter"},
    h("div", {class: "top"}, h("span", null, label, " ", detail), val), b, line);
}

// where the engine put the routed experts (VRAM, pinned RAM, the model file) and how often decode found them in VRAM
function expertsBlock() {
  const seg = (cls) => h("i", {class: cls});
  el.experts = {
    total: h("span"), hit: h("b", null, "–"),
    vram: seg("vram"), ram: seg("ram"), disk: seg("disk"),
    split: h("div", {class: "split"}), facts: h("div", {class: "split muted"}),
  };
  const x = el.experts;
  x.root = h("div", {class: "meter experts", hidden: true},
    h("div", {class: "top"}, h("span", null, "Experts ", x.total), x.hit),
    h("div", {class: "stack", role: "img", "aria-label": "Experts in VRAM, RAM and on disk"}, x.vram, x.ram, x.disk),
    x.split, x.facts);
  return x.root;
}

export function mount(root) {
  el.memnote = h("div", {class: "memnote", hidden: true});
  el.nowTitle = h("h3", null, "–");
  el.nowBar = bar("cobalt");
  el.nowLines = h("div");
  el.tail = h("pre", {class: "tail", hidden: true, "aria-label": "What the model is writing"});
  el.hwName = h("div", {class: "hw-name"});
  el.totals = h("div", {class: "totals"});
  el.guard = h("p", {class: "muted", hidden: true, style: {fontSize: "13px", marginTop: "10px"}});
  el.tbody = h("tbody");
  el.reqAside = h("span", {class: "aside"});
  el.allBtn = h("button", {class: "btn small quiet", onclick: () => { all = !all; update(); }}, "Show all");
  el.empty = h("div", {class: "empty"}, "No requests yet. Send one from Chat or any OpenAI or Anthropic client.");

  root.append(
    el.memnote,
    h("div", {class: "mon-top"},
      figure("decode", "Decode", "tokens/s"),
      figure("prefill", "Prefill", "tokens/s"),
      h("div", {class: "panel now"}, h("p", {class: "kicker"}, "Now"), el.nowTitle, el.nowBar, el.nowLines, el.tail)),
    h("div", {class: "mon-mid"},
      h("section", null, h("h2", {class: "section"}, "Hardware", h("span", {class: "aside"}, "last minute")),
        h("div", {class: "hw"}, el.hwName, meter("vram", "VRAM"), meter("gpu", "GPU"), meter("ram", "RAM"),
          meter("cpu", "CPU"), meter("temp", "Temperature"), meter("power", "Power"),
          meter("pcie", "PCIe in"), meter("disk", "Disk read"), expertsBlock())),
      h("section", null, h("h2", {class: "section"}, "Since start", el.sinceAside = h("span", {class: "aside"})),
        el.totals, el.guard)),
    h("section", null,
      h("h2", {class: "section"}, "Requests", h("span", null, el.reqAside, " ", el.allBtn)),
      h("table", {class: "requests"},
        h("thead", null, h("tr", null,
          h("th", null, "Time"), h("th", null, "API"), h("th", null, "Prompt"), h("th", {class: "opt"}, "Reused"),
          h("th", null, "Output"), h("th", null, "Prefill t/s"), h("th", null, "Decode t/s"),
          h("th", {class: "opt"}, "Drafts kept"),
          el.hitHead = h("th", {class: "opt", hidden: true}, "Hit rate"),
          h("th", null, "Time taken"), h("th", null, "End"))),
        el.tbody),
      el.empty));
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
    setText(d.sub, `live, over the last ${live.tok_s_window_s || 3} s · mean ${n1(live.tok_s_mean)}`);
  } else {
    setText(d.value, lastD ? n1(lastD.decode_tok_s) : "–"); d.value.classList.add("idle");
    setText(d.sub, lastD ? `last request, ${since(lastD.time)} ago` : "Waiting for the first answer");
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
    setText(p.sub, lastP ? `last request, ${since(lastP.time)} ago` : "Waiting for the first prompt");
  }
  p.line.draw(hist.prefill_tok_s_mean);
  const prefillMean = tot.prompt_ms ? (tot.prompt_tokens - (tot.reused || 0)) / (tot.prompt_ms / 1000) : null;
  const reusedPct = tot.prompt_tokens ? (100 * (tot.reused || 0)) / tot.prompt_tokens : null;
  p.facts.replaceChildren(
    h("div", null, h("b", null, n1(prefillMean)), h("span", null, "average")),
    h("div", null, h("b", null, reusedPct === null ? "–" : `${reusedPct.toFixed(0)}%`), h("span", null, "prompt reused")),
    h("div", null, h("b", null, live.prompt_reused != null ? tokens(live.prompt_reused) : tokens(lastP && lastP.reused)),
      h("span", null, "reused last time")));

  // --- now
  setText(el.nowTitle, stateLabel(state));
  const lines = [];
  const line = (k, v) => lines.push(h("div", {class: "line"}, h("span", null, k), h("span", {class: "num"}, v)));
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
  line("Conversations at once", `${live.active || 0} of ${places} answering · ${live.queued || 0} waiting` +
    (live.queued && waited ? ` (${secs(waited)})` : ""));
  line("Context", `${ctx(m.engine && m.engine.max_context)} tokens`);
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) line("Reload", `${tokens(rl.from)} → ${tokens(rl.to)}`);
  if (rl && rl.state === "failed" && rl.error) line("Last reload", "failed");
  for (const mp of live.media_preparation || []) line("Preparing media", `${mp.stage || ""} · ${secs(mp.elapsed_s)}`);
  el.nowLines.replaceChildren(...lines);
  // the end of what the running request writes, whichever client sent it (an agent's tool call too)
  const tail = (state === "generating" || state === "reading") && S.live && S.live.tail;
  el.tail.hidden = !tail;
  if (tail) {
    setText(el.tail, (S.live.tool ? `[${S.live.tool}] ` : "") + tail.replace(/^\s+/, ""));
    el.tail.scrollTop = el.tail.scrollHeight;
  }

  // --- hardware
  const gpuName = st.gpu_name ? `${st.gpu_name}${st.gpu_count > 1 ? ` × ${st.gpu_count}` : ""}` : "No GPU telemetry";
  const pcie = hw.gpu_pcie_gen ? `PCIe ${hw.gpu_pcie_gen}.0 x${hw.gpu_pcie_width || "?"}` : "";
  el.hwName.replaceChildren(gpuName, pcie ? h("span", {class: "muted"}, pcie) : "",
    st.cpu_name ? h("span", {class: "muted"}, st.cpu_name) : "");
  const vt = hw.gpu_mem_total, vu = hw.gpu_mem_used;
  setText(el.vram.val, vt ? `${gib(vu)} / ${gib(vt)} GB` : "–");
  setText(el.vram.detail, vt ? `${Math.round((100 * vu) / vt)}%` : "");
  el.vram.bar.set(vt ? vu / vt : 0); el.vram.line.draw(hist.gpu_mem_used, vt);
  setText(el.gpu.val, hw.gpu_util != null ? `${Math.round(hw.gpu_util)}%` : "–");
  el.gpu.bar.set((hw.gpu_util || 0) / 100); el.gpu.line.draw(hist.gpu_util, 100);
  const rt = hw.ram_total, ru = hw.ram_used;
  setText(el.ram.val, rt ? `${gib(ru)} / ${gib(rt)} GB` : "–");
  setText(el.ram.detail, rt ? `${Math.round((100 * ru) / rt)}%` : "");
  el.ram.bar.set(rt ? ru / rt : 0); el.ram.line.draw(hist.ram_used, rt);
  setText(el.cpu.val, hw.cpu != null ? `${Math.round(hw.cpu)}%` : "–");
  setText(el.cpu.detail, st.threads ? `${st.threads} threads` : "");
  el.cpu.bar.set((hw.cpu || 0) / 100); el.cpu.line.draw(hist.cpu, 100);
  setText(el.temp.val, hw.gpu_temp != null ? `${Math.round(hw.gpu_temp)} °C` : "–");
  el.temp.bar.set((hw.gpu_temp || 0) / 95); el.temp.line.draw(hist.gpu_temp, 95);
  setText(el.power.val, hw.gpu_power != null ? `${Math.round(hw.gpu_power)} W` : "–");
  setText(el.power.detail, hw.gpu_power_limit ? `of ${Math.round(hw.gpu_power_limit)} W` : "");
  el.power.bar.set(hw.gpu_power_limit ? hw.gpu_power / hw.gpu_power_limit : 0);
  el.power.line.draw(hist.gpu_power, hw.gpu_power_limit);
  // experts that do not fit in VRAM come over PCIe (NVIDIA reports it) or from the disk
  traffic(el.pcie, hw.gpu_pcie_rx_mb, hist.gpu_pcie_rx_mb);
  traffic(el.disk, hw.disk_read_mb, hist.disk_read_mb);
  experts(m.experts, lastRow(m, "hit_rate"));

  // --- totals
  setText(el.sinceAside, tot.since ? `${since(tot.since)}` : "");
  const row = (k, v) => h("div", null, h("span", null, k), h("b", null, v));
  el.totals.replaceChildren(
    row("Requests", int(tot.requests)), row("Output tokens", tokens(tot.output_tokens)),
    row("Prompt tokens", tokens(tot.prompt_tokens)), row("Reused from cache", tokens(tot.reused)),
    row("Time reading", secs((tot.prompt_ms || 0) / 1000)), row("Time writing", secs((tot.decode_ms || 0) / 1000)));
  const g = m.loop_guard || {};
  const acted = (g.detected || 0) + (g.stopped || 0) + (g.thinking_closed || 0) + (g.tool_blocked || 0);
  el.guard.hidden = !acted;
  if (acted) {
    setText(el.guard, `Loop guard: ${g.detected || 0} loops caught, ${g.thinking_closed || 0} thinking closed, ` +
      `${g.stopped || 0} answers stopped, ${g.tool_blocked || 0} tool calls blocked.`);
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
  const modes = (m.engine && m.engine.speculation) || [];
  const label = modes.length ? `drafts kept · ${modes.join(" + ")}` : "drafts kept";
  return h("div", null, h("b", null, offered ? `${Math.round((100 * kept) / offered)}%` : "–"), h("span", null, label));
}

function traffic(meter, now, series) {
  const known = (series || []).some((x) => typeof x === "number") || typeof now === "number";
  meter.val.parentElement.parentElement.hidden = !known;
  if (!known) return;
  setText(meter.val, typeof now === "number" ? `${now >= 100 ? Math.round(now) : now.toFixed(1)} MB/s` : "–");
  const top = Math.max(1, ...(series || []).map((x) => x || 0));
  meter.bar.set((now || 0) / top);
  meter.line.draw(series);
}

const pct = (x) => (typeof x === "number" ? `${(100 * x).toFixed(x >= 0.995 || x === 0 ? 0 : 1)}%` : "–");
const mib = (x) => (x >= 1024 ? `${(x / 1024).toFixed(1)} GB` : `${Math.round(x)} MB`);

// the startup split as one stacked bar, and the decode hit rate: the last request that reported one, and the session's
function experts(e, last) {
  const x = el.experts;
  x.root.hidden = !e || !e.total;
  if (x.root.hidden) return;
  const parts = [["vram", "VRAM", e.vram], ["ram", "RAM", e.ram], ["disk", "Disk", e.disk]];
  for (const [key, , n] of parts) x[key].style.width = `${(100 * (n || 0)) / e.total}%`;
  setText(x.total, `${int(e.total)}${e.cache_mib ? ` · ${mib(e.cache_mib)} cache` : ""}` +
    `${e.host_pool_mib ? ` · ${mib(e.host_pool_mib)} pinned` : ""}`);
  x.split.replaceChildren(...parts.filter(([, , n]) => n).map(([key, label, n]) =>
    h("span", {class: key}, `${label} ${int(n)}`)));
  const session = e.hit_rate_session;
  setText(x.hit, typeof session === "number" ? `${pct(session)} hit` : e.vram === e.total ? "all in VRAM" : "–");
  const facts = [];
  if (last) facts.push(`last request ${pct(last.hit_rate)}`);
  if (e.lookups_session) facts.push(`${tokens(e.lookups_session)} lookups`);
  if (e.upload_mib_session) facts.push(`${mib(e.upload_mib_session)} to VRAM`);
  if (e.disk_mib_session) facts.push(`${mib(e.disk_mib_session)} from disk`);
  x.facts.replaceChildren(...facts.map((f) => h("span", null, f)));
}
