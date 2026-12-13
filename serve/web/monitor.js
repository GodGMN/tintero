// Monitor: decode and prefill speed, what the server is doing now, the hardware, totals and the last requests.
import {S, api, bar, clear, clock, ctx, gib, h, int, n1, secs, setText, since, spark, tokens} from "./lib.js";
import {serverState, stateLabel} from "./app.js";

let all = false;
export const showAll = () => all && !document.getElementById("page-monitor").hidden;

const el = {};
let lastStatus = 0;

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

export function mount(root) {
  el.memnote = h("div", {class: "memnote", hidden: true});
  el.nowTitle = h("h3", null, "–");
  el.nowBar = bar("cobalt");
  el.nowLines = h("div");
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
      h("div", {class: "panel now"}, h("p", {class: "kicker"}, "Now"), el.nowTitle, el.nowBar, el.nowLines)),
    h("div", {class: "mon-mid"},
      h("section", null, h("h2", {class: "section"}, "Hardware", h("span", {class: "aside"}, "last minute")),
        h("div", {class: "hw"}, el.hwName, meter("vram", "VRAM"), meter("gpu", "GPU"), meter("ram", "RAM"),
          meter("cpu", "CPU"), meter("temp", "Temperature"), meter("power", "Power"))),
      h("section", null, h("h2", {class: "section"}, "Since start", el.sinceAside = h("span", {class: "aside"})),
        el.totals, el.guard)),
    h("section", null,
      h("h2", {class: "section"}, "Requests", h("span", null, el.reqAside, " ", el.allBtn)),
      h("table", {class: "requests"},
        h("thead", null, h("tr", null,
          h("th", null, "Time"), h("th", null, "API"), h("th", null, "Prompt"), h("th", {class: "opt"}, "Reused"),
          h("th", null, "Output"), h("th", null, "Prefill t/s"), h("th", null, "Decode t/s"),
          h("th", {class: "opt"}, "Drafts kept"), h("th", null, "Time taken"), h("th", null, "End"))),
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
    h("div", null, h("b", null, (m.engine && m.engine.speculation && m.engine.speculation.length)
      ? m.engine.speculation.join(" + ") : "off"), h("span", null, "drafting")));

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
  line("Conversations at once", `${live.active || 0} answering · ${live.queued || 0} waiting`);
  line("Context", `${ctx(m.engine && m.engine.max_context)} tokens`);
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) line("Reload", `${tokens(rl.from)} → ${tokens(rl.to)}`);
  if (rl && rl.state === "failed" && rl.error) line("Last reload", "failed");
  for (const mp of live.media_preparation || []) line("Preparing media", `${mp.stage || ""} · ${secs(mp.elapsed_s)}`);
  el.nowLines.replaceChildren(...lines);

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
  clear(el.tbody);
  for (const r of rows) {
    const drafts = r.drafts_offered ? `${Math.round((100 * (r.drafts_accepted || 0)) / r.drafts_offered)}%` : "–";
    el.tbody.append(h("tr", {class: r.finish === "error" ? "err" : ""},
      h("td", null, clock(r.time)), h("td", null, r.api || "–"),
      h("td", null, tokens(r.prompt_tokens)), h("td", {class: "opt"}, r.reused ? tokens(r.reused) : "–"),
      h("td", null, tokens(r.output_tokens)), h("td", null, n1(r.prefill_tok_s)),
      h("td", {class: "hi"}, n1(r.decode_tok_s)), h("td", {class: "opt"}, drafts),
      h("td", null, secs(r.duration_s)), h("td", null, FINISH[r.finish] || r.finish || "–")));
  }
  el.empty.hidden = rows.length > 0;
  setText(el.reqAside, m.requests_kept ? `${rows.length} of ${m.requests_kept}` : "");
  el.allBtn.hidden = !m.requests_kept || m.requests_kept <= 12;
  setText(el.allBtn, all ? "Show last 12" : "Show all");

  // the Windows page-file warning lives in /v1/status: asked every 30 s
  if (Date.now() - lastStatus > 30000) {
    lastStatus = Date.now();
    api("v1/status").then((s) => {
      el.memnote.hidden = !s.memory_note;
      setText(el.memnote, s.memory_note || "");
    }).catch(() => {});
  }
}
