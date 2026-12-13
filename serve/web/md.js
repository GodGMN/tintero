// A small Markdown renderer that builds DOM nodes (never innerHTML): what a model writes cannot become markup.
// Blocks: fenced code, headings, lists, quotes, tables, rules, paragraphs. Inline: code, bold, italic, strike, links.
import {copy, h} from "./lib.js";

export function render(src) {
  const frag = document.createDocumentFragment();
  blocks(String(src || "").replace(/\r\n?/g, "\n").split("\n"), frag);
  return frag;
}

const FENCE = /^\s*(```+|~~~+)\s*([\w+#.-]*)/;
const HEAD = /^(#{1,6})\s+(.*?)\s*#*\s*$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const QUOTE = /^\s*>\s?(.*)$/;
const TROW = /^\s*\|?.*\|.*\|?\s*$/;
const TSEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

function blocks(lines, out) {
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = line.match(FENCE))) {
      const fence = m[1], lang = m[2], body = [];
      i++;
      // closed only by a line of the same fence character, at least as long, and nothing else
      const close = new RegExp(`^\\s*${fence[0] === "`" ? "`" : "~"}{${fence.length},}\\s*$`);
      while (i < lines.length && !close.test(lines[i])) body.push(lines[i++]);
      i++;                                            // the closing fence (or the end of a streaming answer)
      out.append(codeBlock(body.join("\n"), lang));
      continue;
    }
    if ((m = line.match(HEAD))) {
      out.append(h(`h${Math.min(4, m[1].length)}`, null, inline(m[2])));
      i++;
      continue;
    }
    if (RULE.test(line)) { out.append(h("hr")); i++; continue; }
    if (QUOTE.test(line)) {
      const body = [];
      while (i < lines.length && QUOTE.test(lines[i])) body.push(lines[i++].match(QUOTE)[1]);
      const q = h("blockquote");
      blocks(body, q);
      out.append(q);
      continue;
    }
    if (TROW.test(line) && i + 1 < lines.length && TSEP.test(lines[i + 1])) {
      const head = cells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && TROW.test(lines[i])) rows.push(cells(lines[i++]));
      out.append(h("table", null,
        h("thead", null, h("tr", null, head.map((c) => h("th", null, inline(c))))),
        h("tbody", null, rows.map((r) => h("tr", null, head.map((_, k) => h("td", null, inline(r[k] || ""))))))));
      continue;
    }
    if (ITEM.test(line)) { i = list(lines, i, out); continue; }
    const para = [];
    while (i < lines.length && lines[i].trim() && !FENCE.test(lines[i]) && !HEAD.test(lines[i]) &&
           !QUOTE.test(lines[i]) && !(para.length && ITEM.test(lines[i])) && !RULE.test(lines[i]) &&
           !(para.length && TROW.test(lines[i]) && i + 1 < lines.length && TSEP.test(lines[i + 1]))) {
      para.push(lines[i++]);
    }
    if (!para.length) para.push(lines[i++]);
    const p = h("p");
    para.forEach((l, k) => {
      if (k) p.append(/ {2,}$/.test(para[k - 1]) ? h("br") : " ");
      p.append(inline(l.trim()));
    });
    out.append(p);
  }
}

function list(lines, i, out) {
  const first = lines[i].match(ITEM);
  const indent = first[1].length;
  const ordered = /\d/.test(first[2]);
  const el = h(ordered ? "ol" : "ul");
  if (ordered && parseInt(first[2], 10) !== 1) el.setAttribute("start", parseInt(first[2], 10));
  let li = null, body = [];
  const flush = () => {
    if (!li) return;
    if (body.length > 1 || body.some((l) => ITEM.test(l) || FENCE.test(l))) blocks(body, li);
    else li.append(inline(body.join(" ").trim()));
    el.append(li);
  };
  while (i < lines.length) {
    const line = lines[i];
    const m = line.match(ITEM);
    if (m && m[1].length === indent && /\d/.test(m[2]) === ordered) {
      flush();
      li = h("li");
      body = [m[3]];
      i++;
      continue;
    }
    if (m && m[1].length < indent) break;
    if (m && m[1].length === indent) break;            // the other kind of list at this level: a list of its own
    if (!line.trim()) {
      const next = lines[i + 1];
      if (next === undefined || !(next.match(ITEM) || /^\s{2,}\S/.test(next))) break;
      body.push("");
      i++;
      continue;
    }
    if (!m && !/^\s/.test(line)) {
      if (FENCE.test(line) || HEAD.test(line) || QUOTE.test(line) || RULE.test(line)) break;
      body.push(line);                                 // a lazy continuation of the item's text
      i++;
      continue;
    }
    body.push(line.replace(new RegExp(`^\\s{0,${indent + 2}}`), ""));
    i++;
  }
  flush();
  out.append(el);
  return i;
}

function cells(line) {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
}

function codeBlock(text, lang) {
  const btn = h("button", {type: "button", onclick: () => copy(text, btn)}, "Copy");
  return h("div", {class: "code"},
    h("div", {class: "code-head"}, h("span", null, lang || "text"), btn),
    h("pre", null, h("code", null, text)));
}

// ---------------------------------------------------------------- inline
const TOKENS = [
  ["code", /`([^`\n]+)`/],
  ["link", /\[([^\]\n]+)\]\((https?:\/\/(?:[^\s()]|\([^\s()]*\))+)\)/],
  ["url", /\bhttps?:\/\/(?:[^\s<>()]|\([^\s<>()]*\))*(?:[^\s<>().,;:!?'"]|\([^\s<>()]*\))/],
  ["strong", /\*\*(?=\S)([^\n]*?\S)\*\*|__(?=\S)([^\n]*?\S)__/],
  ["del", /~~(?=\S)([^\n]*?\S)~~/],
  ["em", /\*(?=[^\s*])([^*\n]*?[^\s*])\*|(?<![\w])_(?=\S)([^_\n]*?\S)_(?![\w])/],
];

// inLink: inside a link's text, where another link would nest one <a> in another
export function inline(text, inLink = false) {
  const frag = document.createDocumentFragment();
  let rest = text;
  while (rest) {
    let best = null;
    for (const [kind, re] of TOKENS) {
      if (inLink && (kind === "link" || kind === "url")) continue;
      const m = rest.match(re);
      if (m && (best === null || m.index < best.m.index)) best = {kind, m};
    }
    if (!best) { frag.append(rest); break; }
    const {kind, m} = best;
    if (m.index) frag.append(rest.slice(0, m.index));
    const inner = m[1] !== undefined ? m[1] : m[2];
    if (kind === "code") frag.append(h("code", null, inner));
    else if (kind === "link") frag.append(h("a", {href: m[2], target: "_blank", rel: "noopener noreferrer"}, inline(m[1], true)));
    else if (kind === "url") frag.append(h("a", {href: m[0], target: "_blank", rel: "noopener noreferrer"}, m[0]));
    else frag.append(h(kind, null, inline(inner, inLink)));
    rest = rest.slice(m.index + m[0].length);
  }
  return frag;
}
