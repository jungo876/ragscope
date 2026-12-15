"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const fmt3 = (x) => (x == null ? "–" : x.toFixed(3));

const EXAMPLES = [
  "How do I run code on startup and shutdown?",
  "Why is my /users/me route matched as a user id?",
  "Can I use allow_origins=['*'] with cookies?",
  "How do I override a dependency in tests?",
  "How do I add Prometheus metrics?",
];
const RETRIEVER_LABEL = { bm25: "BM25", dense: "Dense", hybrid: "Hybrid", hybrid_rerank: "Hybrid+rerank" };

/* ------------------------------------------------------------------ tabs */
$$(".tab[data-tab]").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$(".tab[data-tab]").forEach((b) => { b.classList.toggle("active", b === btn); b.setAttribute("aria-selected", b === btn); });
    $$(".panel").forEach((p) => (p.hidden = p.id !== `tab-${btn.dataset.tab}`));
    if (btn.dataset.tab === "eval") loadEval();
  })
);

/* -------------------------------------------------------------- markdown */
// Minimal, safe markdown: escape first, then add a few constructs back.
function renderMarkdown(src) {
  const blocks = [];
  let text = esc(src).replace(/```[\w-]*\n([\s\S]*?)```/g, (_, code) => {
    blocks.push(`<pre><code>${code.replace(/\n$/, "")}</code></pre>`);
    return `\u0000${blocks.length - 1}\u0000`;
  });
  const inline = (s) => s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(\d+)\]/g, '<a class="cite" data-cite="$1" href="#src-$1">$1</a>');
  return text.split(/\n{2,}/).map((para) => {
    if (/^\u0000\d+\u0000$/.test(para.trim())) return blocks[+para.trim().slice(1, -1)];
    const lines = para.split("\n");
    if (lines.every((l) => /^\s*[-*] /.test(l))) return `<ul>${lines.map((l) => `<li>${inline(l.replace(/^\s*[-*] /, ""))}</li>`).join("")}</ul>`;
    if (lines.every((l) => /^\s*\d+\. /.test(l))) return `<ol>${lines.map((l) => `<li>${inline(l.replace(/^\s*\d+\. /, ""))}</li>`).join("")}</ol>`;
    return `<p>${inline(para).replace(/\n/g, "<br>")}</p>`;
  }).join("").replace(/\u0000(\d+)\u0000/g, (_, i) => blocks[+i]);
}

/* ------------------------------------------------------------------- ask */
const examples = $("#examples");
EXAMPLES.forEach((q) => {
  const b = document.createElement("button");
  b.className = "chip"; b.type = "button"; b.textContent = q;
  b.onclick = () => { $("#q").value = q; ask(); };
  examples.appendChild(b);
});

$("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });

async function ask() {
  const question = $("#q").value.trim();
  if (question.length < 3) return;
  const btn = $("#ask-btn");
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>';
  $("#banner").hidden = true;
  try {
    const res = await fetch("/api/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, retriever: $("#retriever").value }),
    });
    const data = await res.json();
    if (!res.ok && !data.sources) throw new Error(data.detail?.[0]?.msg || data.detail || res.statusText);
    showAnswer(data);
  } catch (err) {
    showBanner(`Request failed: ${err.message}`);
  } finally {
    btn.disabled = false; btn.textContent = "Ask";
  }
}

function showBanner(msg) { const b = $("#banner"); b.textContent = msg; b.hidden = false; }

function showAnswer(d) {
  $("#result").hidden = false;
  if (d.error) showBanner(d.error);
  const body = $("#answer-body");
  if (d.answer) {
    body.innerHTML = renderMarkdown(d.answer);
  } else {
    body.innerHTML = '<p class="sub">No written answer in this mode. The ranked sources are below.</p>';
  }
  const t = d.timings_ms || {};
  const badges = [];
  if (d.answerable === false) badges.push("not in docs");
  if (t.retrieval != null) badges.push(`retrieval ${Math.round(t.retrieval)} ms`);
  if (t.generation != null) badges.push(`generation ${(t.generation / 1000).toFixed(1)} s`);
  if (d.usage?.cost_usd != null) badges.push(`$${d.usage.cost_usd.toFixed(4)}`);
  if (d.config) badges.push(`${d.config.chunking} · ${RETRIEVER_LABEL[d.config.retriever] || d.config.retriever}`);
  $("#badges").innerHTML = badges.map((b) => `<span class="badge">${esc(b)}</span>`).join("");

  const cited = new Set(d.citations || []);
  $("#sources").innerHTML = (d.sources || []).map((s) => `
    <li class="source ${cited.has(s.id) ? "cited" : ""}" id="src-${s.id}">
      <div class="source-head">
        <a href="${esc(s.url)}" target="_blank" rel="noopener"><span class="num">[${s.id}]</span>${esc(s.title)}</a>
        <span class="score" title="retriever score">${cited.has(s.id) ? "cited · " : ""}score ${s.score.toFixed(3)}</span>
      </div>
      <details><summary>Show excerpt</summary><pre>${esc(s.text)}</pre></details>
    </li>`).join("");

  $$(".cite", body).forEach((a) => a.addEventListener("click", (e) => {
    e.preventDefault();
    const el = $(`#src-${a.dataset.cite}`);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.querySelector("details").open = true;
    el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1200);
  }));
}

/* ------------------------------------------------------------------ eval */
let evalData = null, evalLoaded = false, metric = "recall@5";

async function loadEval() {
  if (evalLoaded) return;
  evalLoaded = true;
  const [ret, e2e] = await Promise.all([
    fetch("/api/eval/retrieval").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    fetch("/api/eval/e2e").then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  renderCards(e2e);
  if (!ret) { $("#chart").innerHTML = '<p class="sub">No retrieval results yet. Run <code>ragscope eval-retrieval</code>.</p>'; return; }
  evalData = ret;
  $("#chart-sub").textContent = `${ret.n_questions} questions · ${ret.embedding_model} embeddings · ${ret.reranker_model} reranker`;
  renderChart(); renderTable();
}

function renderCards(e2e) {
  const s = e2e?.summary;
  const card = (label, value, hint) => `<div class="stat ${value === "–" ? "empty" : ""}"><div class="label">${label}</div><div class="value">${value}</div><div class="hint">${hint}</div></div>`;
  // Visitors to a demo shouldn't see an empty placeholder card: show the
  // answer-quality cards only once `ragscope eval-e2e` has produced results.
  $("#e2e-cards").hidden = !s;
  if (!s) return;
  $("#judge-note").textContent = "Written answers are scored by an LLM judge for correctness and for faithfulness to the retrieved text.";
  $("#e2e-cards").innerHTML = [
    card("Correctness", pct(s.correctness), "judge vs reference answer"),
    card("Faithfulness", pct(s.faithfulness), "claims supported by sources"),
    card("Citation precision", pct(s.citation_precision), "cited sources with gold evidence"),
    card("Says “not in docs”", pct(s.abstention_accuracy), "on out-of-scope questions"),
    card("Latency p50", s.latency_p50_ms ? `${(s.latency_p50_ms / 1000).toFixed(1)} s` : "–", `p95 ${s.latency_p95_ms ? (s.latency_p95_ms / 1000).toFixed(1) + " s" : "–"}`),
  ].join("");
}

$$(".seg-btn").forEach((b) => b.addEventListener("click", () => {
  metric = b.dataset.metric;
  $$(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
  $("#chart-title").textContent = `${b.textContent} by chunking strategy and retriever`;
  renderChart();
}));

function renderChart() {
  const rows = [...evalData.configs].sort((a, b) => b.metrics[metric] - a.metrics[metric]);
  const W = 860, labelW = 230, valueW = 52, rowH = 26, barH = 16, top = 22;
  const plotW = W - labelW - valueW;
  const H = top + rows.length * rowH + 6;
  const x = (v) => labelW + v * plotW;
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  const grid = ticks.map((t) => `
    <line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top - 6}" y2="${H - 6}"></line>
    <text x="${x(t)}" y="${top - 10}" text-anchor="middle">${t === 0 ? "0" : `${t * 100}%`}</text>`).join("");

  const bars = rows.map((r, i) => {
    const v = r.metrics[metric] ?? 0;
    const y = top + i * rowH + (rowH - barH) / 2;
    const w = Math.max(0, x(v) - labelW);
    const rr = Math.min(4, w / 2);
    // rounded on the data end only, square at the baseline
    const path = w <= 0 ? "" :
      `M${labelW},${y} H${labelW + w - rr} Q${labelW + w},${y} ${labelW + w},${y + rr} V${y + barH - rr} Q${labelW + w},${y + barH} ${labelW + w - rr},${y + barH} H${labelW} Z`;
    return `<g class="row" tabindex="0" data-i="${i}" aria-label="${esc(r.chunking)} ${esc(RETRIEVER_LABEL[r.retriever])}: ${v.toFixed(3)}">
      <text class="lbl" x="${labelW - 10}" y="${y + barH / 2 + 4}" text-anchor="end">${esc(r.chunking)} · ${esc(RETRIEVER_LABEL[r.retriever] || r.retriever)}</text>
      <path class="bar" d="${path}"></path>
      <text class="val" x="${labelW + w + 6}" y="${y + barH / 2 + 4}">${v.toFixed(2)}</text>
      <rect class="hit" x="0" y="${top + i * rowH}" width="${W}" height="${rowH}"></rect>
    </g>`;
  }).join("");

  $("#chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" aria-hidden="false">${grid}
    <line class="base" x1="${labelW}" x2="${labelW}" y1="${top - 6}" y2="${H - 6}"></line>${bars}</svg>`;
  $("#chart").setAttribute("aria-label", `Bar chart of ${metric} for ${rows.length} configurations; a table with the same data follows.`);

  const tip = $("#tooltip");
  $$(".row", $("#chart")).forEach((g) => {
    const r = rows[+g.dataset.i], m = r.metrics;
    const show = (ev) => {
      tip.innerHTML = `<b>${esc(r.chunking)} · ${esc(RETRIEVER_LABEL[r.retriever])}</b>
        <div><span>Recall@5</span><span>${fmt3(m["recall@5"])}</span></div>
        <div><span>MRR</span><span>${fmt3(m.mrr)}</span></div>
        <div><span>Hit@1</span><span>${fmt3(m["hit@1"])}</span></div>
        <div><span>Context tokens</span><span>${Math.round(m.context_tokens)}</span></div>
        <div><span>p50 latency</span><span>${Math.round(m.latency_p50_ms)} ms</span></div>`;
      tip.hidden = false;
      const rect = g.getBoundingClientRect();
      const px = ev?.clientX ?? rect.left + rect.width / 2;
      tip.style.left = `${Math.min(px + 14, window.innerWidth - tip.offsetWidth - 8)}px`;
      tip.style.top = `${rect.top - tip.offsetHeight - 6 < 0 ? rect.bottom + 6 : rect.top - tip.offsetHeight - 6}px`;
    };
    g.addEventListener("mousemove", show);
    g.addEventListener("focus", () => show());
    g.addEventListener("mouseleave", () => (tip.hidden = true));
    g.addEventListener("blur", () => (tip.hidden = true));
  });
}

let sortKey = "recall@5";
function renderTable() {
  const cols = [
    ["chunking", "Chunking"], ["retriever", "Retriever"], ["recall@5", "Recall@5"], ["recall@10", "Recall@10"],
    ["hit@1", "Hit@1"], ["mrr", "MRR"], ["ndcg@5", "nDCG@5"], ["context_tokens", "Context tokens"], ["latency_p50_ms", "p50 ms"],
  ];
  const val = (c, k) => (k === "chunking" || k === "retriever" ? c[k] : c.metrics[k]);
  const rows = [...evalData.configs].sort((a, b) => {
    const va = val(a, sortKey), vb = val(b, sortKey);
    return typeof va === "string" ? va.localeCompare(vb) : vb - va;
  });
  const best = evalData.configs.reduce((a, b) => (b.metrics["recall@5"] > a.metrics["recall@5"] ? b : a));
  $("#matrix").innerHTML = `<thead><tr>${cols.map(([k, l]) => `<th data-k="${k}" ${k === sortKey ? 'aria-sort="descending"' : ""}>${l}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((c) => `<tr class="${c === best ? "best" : ""}">${cols.map(([k]) => {
      const v = val(c, k);
      if (k === "retriever") return `<td>${RETRIEVER_LABEL[v] || v}</td>`;
      if (typeof v === "string") return `<td>${esc(v)}</td>`;
      return `<td>${k === "context_tokens" || k === "latency_p50_ms" ? Math.round(v) : v.toFixed(3)}</td>`;
    }).join("")}</tr>`).join("")}</tbody>`;
  $$("#matrix th").forEach((th) => th.addEventListener("click", () => { sortKey = th.dataset.k; renderTable(); }));
}

/* ---------------------------------------------------------------- footer */
fetch("/api/health").then((r) => r.json()).then((h) => {
  if (h.defaults) $("#footer-config").textContent = ` · Model: ${h.defaults.model} · default ${h.defaults.chunking} chunking, ${RETRIEVER_LABEL[h.defaults.retriever]}`;
  if (!h.llm_enabled) showBanner("Retrieval-only demo: ask a question to search and rerank the FastAPI docs live. Written answers are turned off here.");
}).catch(() => {});
