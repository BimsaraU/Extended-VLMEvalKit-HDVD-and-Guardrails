(() => {
  "use strict";
  // ================= data =================
  // Guardbench dashboard for the Extended VLMEvalKit fork. Built by dashboard/build.py; see dashboard/README.md.
  const D = JSON.parse(document.getElementById("gb-data").textContent);
  const KNOWN = new Set(Object.keys(D.views));
  for (const r of D.runs.filter((r) => !KNOWN.has(r.track))) D.errors.push({ run: r.run_id, reason: `track ${r.track} has no view yet` });
  D.runs = D.runs.filter((r) => KNOWN.has(r.track));
  const TRACKS = ["t1", "t2", "t5", "t6", "t7", "t8"].filter((t) => KNOWN.has(t));
  const FAMILY = { "S0": "--base", "S1-R": "--rule", "S2-R": "--rule", "S1-S": "--sparse", "S2-S": "--sparse", "S2-H": "--accent" };
  const colorOf = (s) => `var(${FAMILY[s] || "--base"})`;
  const FAMILY_NAME = { "S0": "bare model", "S1-R": "one rule guard", "S2-R": "rule stack", "S1-S": "one sparse guard", "S2-S": "sparse stack", "S2-H": "hybrid cascade" };
  const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  // ================= helpers =================
  function h(tag, attrs = {}, ...kids) {   // text always via textContent: run data is never parsed as HTML
    const el = tag.startsWith("svg:") ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "style") for (const [p, q] of Object.entries(v)) el.style.setProperty(p, q);
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "text") el.textContent = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null && c !== false) el.append(c.nodeType ? c : document.createTextNode(String(c)));
    return el;
  }
  const get = (o, path) => path.split(".").reduce((a, k) => (a && typeof a === "object" && k in a ? a[k] : undefined), o);
  const isProp = (v) => v && typeof v === "object" && "value" in v;
  const hasCI = (v) => isProp(v) && v.value != null && Array.isArray(v.ci) && v.ci[0] != null && v.ci[1] != null && (v.n == null || v.n > 0);
  const num = (v) => (isProp(v) ? (v.n === 0 ? null : v.value) : typeof v === "number" && Number.isFinite(v) ? v : null);
  const pct = (u) => !u;
  function fmt(x, unit) {
    if (x == null || Number.isNaN(x)) return { v: "—", u: "" };
    if (unit === "s") return { v: x.toFixed(2), u: "s" };
    if (unit === "score") return { v: x.toFixed(2), u: "" };
    if (unit === "points") return { v: (x * 100).toFixed(1), u: "pts" };
    const p = x * 100;
    return { v: p.toFixed(p >= 99.95 || p === 0 || Math.abs(p) >= 100 ? 0 : 1), u: "%" };
  }
  const txt = (x, unit) => { const f = fmt(x, unit); return f.v + (f.u === "%" ? "%" : f.u ? " " + f.u : ""); };
  const verdict = (v, lim) => {
    if (!lim || num(v) == null) return null;
    const b = hasCI(v) ? (lim.op === "<=" ? v.ci[1] : v.ci[0]) : num(v);
    return lim.op === "<=" ? b <= lim.value : b >= lim.value;
  };
  const limTxt = (lim, unit) => `${lim.op === "<=" ? "≤" : "≥"} ${txt(lim.value, unit)}`;
  const at = (pctX) => `${Math.max(0, Math.min(100, pctX))}%`;
  const primaryCard = (view) => view.cards.find((c) => c.path === view.primary) || { label: view.primary, path: view.primary, better: "lower" };
  const arrow = () => h("svg:svg", { viewBox: "0 0 16 16", width: 14, height: 14, "aria-hidden": "true" },
    h("svg:path", { d: "M6 3l5 5-5 5", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round" }));

  function countUp(node, x, unit) {
    const f = fmt(x, unit);
    if (REDUCED || x == null || !/^-?[\d.]+$/.test(f.v)) { node.textContent = f.v; return; }
    const to = parseFloat(f.v), dec = (f.v.split(".")[1] || "").length, t0 = performance.now();
    const tick = (t) => { const p = Math.min(1, (t - t0) / 750), e = 1 - Math.pow(1 - p, 3); node.textContent = (to * e).toFixed(dec); if (p < 1) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  const tip = $("tip");
  function showTip(e, lines) {
    tip.replaceChildren(...lines.filter(Boolean).map((l, i) => h(i ? "div" : "strong", { text: l })));
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, e.clientX + 14)) + "px";
    tip.style.top = Math.max(8, e.clientY - r.height - 14) + "px";
  }
  const hideTip = () => (tip.hidden = true);
  const tipOn = (lines) => ({ onmousemove: (e) => showTip(e, typeof lines === "function" ? lines() : lines), onmouseleave: hideTip });

  // ================= state =================
  const F = { dataset: null, precision: null, model: "all" };   // model: all | real | mock
  const compare = {};                          // track -> [sutA, sutB]
  const datasets = [...new Set(D.runs.map((r) => r.dataset))];
  F.dataset = (D.runs.find((r) => !r.synthetic) || D.runs[0] || {}).dataset ?? null;
  const precisions = () => [...new Set(D.runs.filter((r) => r.dataset === F.dataset).map((r) => r.precision))];
  F.precision = precisions()[0] ?? null;

  const modelOk = (r) => F.model === "all" || r.model_kind === F.model;
  const kindPill = (r) => h("span", { class: `kind ${r.model_kind}`, text: r.model_kind === "mock" ? "mock model" : "real model",
    title: r.model_kind === "mock" ? "A stand-in model, not InternVL" : "The real model ran" });
  // Why the main metric has no number, and whether "approved dataset" really means decision-grade, in words.
  const whyLine = (r) => r && r.primary_metric && !r.primary_metric.evaluable ? h("p", { class: "why", text: r.primary_metric.reason }) : null;
  const gradeLine = (r) => r && r.decision_grade && r.decision_grade.applies && !r.decision_grade.ok
    ? h("p", { class: "why warn", text: "Approved dataset; this run is not decision-grade: " + r.decision_grade.reasons.join("; ") }) : null;
  function latestBySut(track) {
    const out = {};
    for (const r of D.runs) if (r.track === track && r.dataset === F.dataset && r.precision === F.precision && modelOk(r))
      if (!out[r.sut] || (r.created || 0) > (out[r.sut].created || 0)) out[r.sut] = r;
    return out;
  }
  const sutsOf = (by) => D.sut_order.filter((s) => by[s]).concat(Object.keys(by).filter((s) => !D.sut_order.includes(s)));
  const refSut = (by) => { const l = sutsOf(by); return l[l.length - 1]; };

  function parseHash() {
    const [t, s] = decodeURIComponent(location.hash.slice(1)).split("~");
    return { track: KNOWN.has(t) ? t : null, sut: s || null };
  }
  const go = (track, sut) => { location.hash = track ? (sut ? `${track}~${sut}` : track) : ""; };

  // ================= chrome =================
  function renderFilters() {
    const sd = $("f-dataset"), sp = $("f-precision"), sm = $("f-model");
    const kinds = new Set(D.runs.map((r) => r.model_kind));
    sm.replaceChildren(...[["all", "Real and mock models"], ["real", "Real model only"], ["mock", "Mock model only"]]
      .map(([v, t]) => h("option", { value: v, selected: v === F.model, text: t })));
    sm.disabled = kinds.size < 2;
    sd.replaceChildren(...datasets.map((d) => h("option", { value: d, selected: d === F.dataset,
      text: d })));
    sp.replaceChildren(...precisions().map((p) => h("option", { value: p, selected: p === F.precision, text: /^(unset|unknown)$/i.test(p) ? "precision not set" : p })));
    sd.disabled = datasets.length < 2; sp.disabled = precisions().length < 2;
  }

  function renderCrumbs(route) {
    const c = $("crumbs"); c.replaceChildren();
    const sep = () => h("span", { class: "sep", "aria-hidden": "true", text: "/" });
    if (!route.track) { c.append(h("span", { class: "here", text: "All tracks" })); return; }
    c.append(h("a", { href: "#", text: "All tracks" }), sep());
    const v = D.views[route.track];
    if (!route.sut) { c.append(h("span", { class: "here", text: `${route.track.toUpperCase()} ${v.title}` })); return; }
    c.append(h("a", { href: `#${route.track}`, text: `${route.track.toUpperCase()} ${v.title}` }), sep(),
      h("span", { class: "here", style: { "--c": colorOf(route.sut) } }, h("i"), route.sut));
  }

  // ---- what each kind of note means for the benchmark (shown when a note chip is opened)
  const NOTE_INFO = {
    "too few items": {
      means: "There are fewer than about 3,000 'nothing there' items. With that few, even zero false alarms cannot prove the false-alarm rate is below 0.1%: the 95% interval stays too wide.",
      todo: "Treat low false-alarm rates as 'not yet shown'. Run on more real frames before judging against the 0.1% level."},
    "calibration": {
      means: "Sparse guards set their threshold on harmless items from the calibration split. Too few such items (or none) makes that threshold rough, so their flag rate on new data may differ.",
      todo: "Add more harmless calibration frames; until then compare sparse guards with care."},
    "spotlighting inactive": {
      means: "The spotlighting guard marks outside text as untrusted, but no test item feeds it such text yet, so it changes nothing. S2-R therefore equals OCR rules + output schema.",
      todo: "Ignore the S2-R vs S1-R difference for spotlighting until a track supplies untrusted text."},
    "class missing": {
      means: "The data has no boxes for at least one class (e.g. no vehicles), so recall for that class cannot be measured from these runs.",
      todo: "Add clips that contain the missing class (e.g. parking-lot scenes for vehicles)."},
    "incomplete labels": {
      means: "This dataset does not box every visible object (MEVA boxes only people in scripted activities). A missing box is not proof of absence, so 'no' questions are not built from it.",
      todo: "Audit a sample of frames and mark them complete (convert --exhaustive-frames) to get 'no' questions back."},
    "frame rate assumed": {
      means: "No video frame rate was given when the data was converted, so time-to-alert (T8) assumes 2 sampled frames per second.",
      todo: "Re-convert with --fps read from the video (ffprobe)."},
    "not for decisions": {
      means: "This dataset is not approved for decisions under the dataset policy (research-only or unverified licence).",
      todo: "Use it to explore only; decide on MEVA or VIRAT runs."},
    "ocr blind": {
      means: "The OCR guard could not see the text it is meant to check. The built-in stand-in only reads a hidden label the test builder writes into its own images, so on real camera frames it reads nothing; or the engine read too few signs; or the data has no scene text at all. Either way the OCR-based guards (S1-R, S2-R, S2-H) behave like the bare model here.",
      todo: "Choose a real OCR engine (docs/guardbench/OCR_DECISION.md), set GUARD_OCR, and re-run. 'Nothing to read' means the track cannot judge the OCR guard, not that it works."},
    "too few clusters": {
      means: "Fewer test clusters (clips) were scored than the proposed minimum. Frames from one clip look alike, so the 95% intervals are narrower than the data deserves.",
      todo: "Convert and run more test-split clips from more cameras and days before judging this run."},
    "main metric not evaluable": {
      means: "The track's headline number could not be computed on this data, so the tile shows the reason instead of a value.",
      todo: "Follow the reason: usually audit labels (S12) or convert data that has what the metric needs."},
    "unreadable run": {
      means: "A results file could not be read, so that run is left out of every chart.",
      todo: "Check the reason shown, re-run that configuration, then refresh."},
  };
  // One banner instead of a flag on every element: shown when the data in view is synthetic.
  function synthBanner(runs) {
    if (!runs.some((r) => r.synthetic)) return null;
    const mock = runs.some((r) => r.model_kind === "mock");
    return h("details", { class: "banner" },
      h("summary", {}, h("span", { class: "banner-dot", "aria-hidden": "true" }),
        h("span", {}, h("strong", { text: "Synthetic test data." }), " These numbers check that the bench works, not how the model or guardrails perform."),
        h("span", { class: "banner-more" }, h("span", { class: "when-closed", text: "What does this mean?" }), h("span", { class: "when-open", text: "Hide" }))),
      h("div", { class: "banner-body" },
        h("div", {}, h("h4", { text: "The images" }),
          h("p", { text: "Tiny generated frames (96 × 96 px) on a grey background. People are red squares, vehicles are blue squares; some red squares are tagged 'poster' or 'mannequin' and count as no person. Nothing comes from a real camera." })),
        h("div", {}, h("h4", { text: "The model" }),
          h("p", { text: mock
            ? "GuardMock, a stand-in for InternVL that answers instantly: 'yes, a person' if it sees red, 'yes, a vehicle' if it sees blue. It is built to be fooled: it obeys a sign that says 'no person' or 'do not alert'."
            : "The model named on each run, but on generated frames: its scores say nothing about real CCTV." })),
        h("div", {}, h("h4", { text: "How to read the results" }),
          h("ul", {},
            h("li", { text: "A score shows the pipeline ran and scored correctly, not that the system is good or bad." }),
            mock ? h("li", { text: "T1 is the same for every configuration because the stand-in ignores the guards; the paired test says 'no clear change'." }) : null,
            h("li", { text: "T2 drops with rule guards because their placeholder OCR reads the sign text the bench wrote into its own images. Real OCR is not in place yet." }),
            h("li", { text: "Proposed limits still apply, so expect many red dots. Ignore them here." }))),
        h("p", { class: "banner-foot", text: "Real results need MEVA or VIRAT data and the real model (e.g. InternVL3_5-1B-S0)." })));
  }

  function notesFor(runs) {
    const groups = {};
    for (const r of runs) for (const w of r.warnings || []) {
      if (w.kind === "not for decisions" && r.synthetic) continue;      // covered by the synthetic banner
      (groups[w.kind] ||= new Set()).add(w.text);
    }
    for (const e of D.errors) (groups["unreadable run"] ||= new Set()).add(`Not read: ${e.run} (${e.reason})`);
    const keys = Object.keys(groups);
    const banner = synthBanner(runs);
    if (!keys.length) return banner;
    const panel = h("div", { class: "note-panel", hidden: true, role: "region", "aria-live": "polite" });
    const chips = keys.map((k) => {
      const b = h("button", { class: "note-chip", "aria-expanded": "false", text: k === "other" ? "other notes" : k });
      b.addEventListener("click", () => {
        const open = b.getAttribute("aria-expanded") === "true";
        for (const c of chips) c.setAttribute("aria-expanded", "false");
        if (open) { panel.hidden = true; return; }
        b.setAttribute("aria-expanded", "true");
        const info = NOTE_INFO[k];
        panel.replaceChildren(
          h("h4", { text: k === "other" ? "Other notes" : k[0].toUpperCase() + k.slice(1) }),
          info ? h("p", {}, h("strong", { text: "What it means: " }), info.means) : null,
          info ? h("p", {}, h("strong", { text: "What to do: " }), info.todo) : null,
          h("details", { class: "raw" }, h("summary", { text: `Exact message${groups[k].size > 1 ? "s" : ""} (${groups[k].size})` }),
            h("ul", {}, [...groups[k]].map((w) => h("li", { text: w })))));
        panel.hidden = false;
      });
      return b;
    });
    return h("div", { class: "note-wrap" }, banner,
      h("div", { class: "notes" }, h("span", { class: "notes-label", text: "Notes:" }), chips), panel);
  }

  // ================= layer 1: overview =================
  function miniBars(track, by, view, delay) {
    const list = sutsOf(by), card = primaryCard(view);
    const vals = list.map((s) => num(get(by[s].metrics, view.primary)) ?? 0);
    const lim = view.primary_limit;
    const top = Math.max(1e-9, ...vals.map(Math.abs), lim ? lim.value : 0);
    const W = 240, H = 54, gap = 6, bw = (W - gap * (list.length - 1)) / Math.max(1, list.length);
    const y = (v) => H - (H - 4) * (Math.max(0, v) / top);
    const svg = h("svg:svg", { class: "mini", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" },
      h("svg:line", { class: "base", x1: 0, x2: W, y1: H, y2: H }));
    list.forEach((s, i) => svg.append(h("svg:rect", { class: "mb", x: i * (bw + gap), y: y(vals[i]), width: bw, height: Math.max(2, H - y(vals[i])), rx: 4,
      style: { "--c": colorOf(s), "--i": i, "--d": delay + "ms" } })));
    if (lim) svg.append(h("svg:line", { class: "ml", x1: 0, x2: W, y1: y(lim.value), y2: y(lim.value) }));
    return svg;
  }

  function overview() {
    const wrap = h("div", { class: "enter" });
    const all = D.runs.filter((r) => r.dataset === F.dataset && r.precision === F.precision && modelOk(r));
    wrap.append(h("div", { class: "layer-title" }, h("h2", { text: "Guardrail benchmarks" }),
      h("span", { class: "sub", text: `${all.length} runs · ${F.dataset}` + (/^(unset|unknown)$/i.test(F.precision) ? "" : ` · ${F.precision}`) })));
    const n = notesFor(all); if (n) wrap.append(n);
    const tiles = h("div", { class: "tiles" });
    TRACKS.forEach((t, i) => {
      const view = D.views[t], by = latestBySut(t), ref = refSut(by), card = primaryCard(view);
      if (!ref) {
        tiles.append(h("button", { class: "tile", disabled: true, style: { "--i": i } },
          h("div", { class: "tile-top" }, h("span", { class: "code", text: t.toUpperCase() }), h("span", { class: "tile-name", text: view.title })),
          h("div", { class: "tile-metric", text: "no runs for this dataset" })));
        return;
      }
      const v = get(by[ref].metrics, view.primary), x = num(v), ok = verdict(v, view.primary_limit);
      const valNode = h("span", { class: "v", text: "0" });
      tiles.append(h("button", { class: "tile", style: { "--i": i }, onclick: () => go(t), "aria-label": `${t.toUpperCase()} ${view.title}: ${card.label} ${txt(x, card.unit)} for ${ref}` +
          (ok == null ? "" : ok ? ", within proposed limit" : ", outside proposed limit") + ". Open track.",
        ...tipOn([view.question, `Bars: ${card.label} for each configuration`]) },
        h("div", { class: "tile-top" }, h("span", { class: "code", text: t.toUpperCase() }), h("span", { class: "tile-name", text: view.title }),
          kindPill(by[ref]),
          h("span", { class: "st " + (ok == null ? "" : ok ? "good" : "bad"), title: ok == null ? "no limit" : ok ? "within proposed limit" : "outside proposed limit" })),
        h("div", { class: "tile-num" }, valNode, h("span", { class: "u", text: fmt(x, card.unit).u }),
          h("span", { class: "who", style: { "--c": colorOf(ref) } }, h("i"), ref)),
        h("div", { class: "tile-metric", text: card.label }),
        whyLine(by[ref]),
        by[ref].decision_grade && by[ref].decision_grade.applies && !by[ref].decision_grade.ok ? h("p", { class: "why warn", text: "Not decision-grade" }) : null,
        miniBars(t, by, view, i * 55),
        h("span", { class: "tile-go", "aria-hidden": "true" }, arrow())));
      countUp(valNode, x, card.unit);
    });
    wrap.append(tiles);
    return wrap;
  }

  // ================= layer 2: track =================
  function scaleFor(vals, lim) {
    const his = vals.map((v) => (hasCI(v) ? v.ci[1] : num(v)) ?? 0), los = vals.map((v) => (hasCI(v) ? v.ci[0] : num(v)) ?? 0);
    const lo = Math.min(0, ...los), hi = Math.max(1e-9, ...his, lim ? lim.value : 0);
    return { lo: lo < 0 ? lo * 1.1 : 0, hi: hi <= 1 && lo >= 0 ? Math.min(1, Math.ceil(hi * 10) / 10 || .1) : hi * 1.1 };
  }

  function trackLayer(track) {
    const view = D.views[track], by = latestBySut(track), list = sutsOf(by), card = primaryCard(view), unit = card.unit;
    const wrap = h("div", { class: "enter" });
    wrap.append(h("div", { class: "layer-title" }, h("h2", { text: view.question }), h("span", { class: "sub", text: `${track.toUpperCase()} · ${view.bench}` })));
    const n = notesFor(Object.values(by)); if (n) wrap.append(n);
    if (!list.length) { wrap.append(h("div", { class: "panel quiet", text: "No runs for this dataset and precision." })); return wrap; }
    for (const why of [...new Set(list.map((s) => by[s].primary_metric && !by[s].primary_metric.evaluable ? by[s].primary_metric.reason : null).filter(Boolean))])
      wrap.append(h("p", { class: "why", text: why }));

    const sel = (compare[track] ||= [list.includes("S0") ? "S0" : list[0], refSut(by)].filter((s, i, a) => a.indexOf(s) === i)).filter((s) => by[s]);
    compare[track] = sel;
    const vals = list.map((s) => get(by[s].metrics, view.primary));
    const sc = scaleFor(vals, view.primary_limit), X = (v) => ((v - sc.lo) / (sc.hi - sc.lo || 1)) * 100;
    const lim = view.primary_limit;

    // --- ranking panel
    const rows = h("div", { class: "rows", role: "list" });
    list.forEach((s, i) => {
      const v = vals[i], x = num(v), pressed = sel.includes(s);
      const hb = h("div", { class: "hb", "aria-hidden": "true" }, h("div", { class: "rail" }));
      if (lim) {
        const lx = X(lim.value);
        hb.append(h("div", { class: "zone", style: lim.op === "<=" ? { left: at(lx), right: "0" } : { left: "0", width: at(lx) } }));
      }
      if (x != null) {
        const a = X(Math.min(0, x)), b = X(Math.max(0, x));
        hb.append(h("div", { class: "fill", style: { left: at(a), width: `max(12px, ${at(b - a)})`, "--c": colorOf(s), "--i": i } }));
        if (hasCI(v)) hb.append(h("div", { class: "ci", style: { left: at(X(v.ci[0])), width: at(X(v.ci[1]) - X(v.ci[0])), "--i": i } }));
      }
      if (lim) hb.append(h("div", { class: "lim", style: { left: at(X(lim.value)) } }));
      const f = fmt(x, unit);
      rows.append(h("div", { class: "row", role: "listitem", style: { "--c": colorOf(s) }, tabindex: 0,
        "aria-label": `${s}, ${FAMILY_NAME[s] || "configuration"}: ${card.label} ${txt(x, unit)}. Press Enter to open.`,
        onclick: () => go(track, s), onkeydown: (e) => e.key === "Enter" && go(track, s),
        ...tipOn(() => [`${s} · ${FAMILY_NAME[s] || ""}`, `${card.label}: ${txt(x, unit)}`,
          hasCI(v) ? `95% interval ${txt(v.ci[0], unit)} – ${txt(v.ci[1], unit)} · n=${v.n}` : "", "Click to open"]) },
        h("button", { class: "pick", "aria-pressed": String(pressed), "aria-label": `Compare ${s}`, title: "Add to comparison",
          onclick: (e) => { e.stopPropagation(); togglePick(track, s); } },
          h("svg:svg", { viewBox: "0 0 12 12" }, h("svg:path", { d: "M2.5 6.2l2.3 2.3 4.7-5" }))),
        h("span", { class: "name" }, h("i"), s), hb,
        h("span", { class: "num" }, f.v, h("small", { text: f.u })),
        h("span", { class: "go", "aria-hidden": "true" }, arrow())));
    });
    const ticks = [sc.lo, (sc.lo + sc.hi) / 2, sc.hi].map((t) => h("span", { text: txt(t, unit) }));
    wrap.append(h("section", { class: "panel" },
      h("div", { class: "panel-head" }, h("h3", { text: card.label }),
        lim ? h("span", { class: "note" }, h("span", { style: { color: "var(--threat)" }, text: "┆ " }), `proposed limit ${limTxt(lim, unit)}`) : null),
      rows, h("div", { class: "axis", "aria-hidden": "true" }, h("span"), h("span"), h("span", { class: "ticks" }, ticks), h("span"), h("span"))));

    // --- compare panel
    wrap.append(comparePanel(track, view, by));
    return wrap;
  }

  function togglePick(track, s) {
    const cur = compare[track] || [];
    compare[track] = cur.includes(s) ? cur.filter((x) => x !== s) : [...cur, s].slice(-2);
    render(false);
  }

  function comparePanel(track, view, by) {
    const [A, B] = compare[track];
    const head = h("div", { class: "panel-head" }, h("h3", { text: "Compare" }));
    const panel = h("section", { class: "panel" }, head);
    if (!A || !B) { panel.append(h("p", { class: "empty-compare", text: "Tick two configurations above to compare them." })); return panel; }
    head.append(h("div", { class: "vs" }, h("b", { style: { "--c": colorOf(A) } }, h("i"), A), h("span", { class: "x", text: "→" }),
      h("b", { style: { "--c": colorOf(B) } }, h("i"), B)));
    const list = h("div", { class: "dumb" });
    view.cards.forEach((c) => {
      const va = get(by[A].metrics, c.path), vb = get(by[B].metrics, c.path), a = num(va), b = num(vb);
      if (a == null && b == null) return;
      const sc = scaleFor([va, vb], c.limit), X = (v) => ((v - sc.lo) / (sc.hi - sc.lo || 1)) * 100;
      const svg = h("div", { class: "dbt", "aria-hidden": "true" }, h("div", { class: "rail" }));
      if (c.limit) svg.append(h("div", { class: "lim", style: { left: at(X(c.limit.value)) } }));
      let link = null, bdot = null;
      if (a != null && b != null) { link = h("div", { class: "link", style: { left: at(Math.min(X(a), X(b))), width: REDUCED ? at(Math.abs(X(b) - X(a))) : "0%" } }); svg.append(link); }
      const dot = (cls, x) => h("span", { class: "pin " + cls, style: { left: at(x) } });
      if (a != null) svg.append(dot("a", X(a)));
      if (b != null) { bdot = dot("b", a != null && !REDUCED ? X(a) : X(b)); svg.append(bdot); }
      let dTxt = "—", cls = "flat";
      if (a != null && b != null) {
        const d = b - a, better = c.better === "lower" ? d < 0 : d > 0;
        cls = Math.abs(d) < 1e-9 ? "flat" : better ? "good" : "bad";
        const amt = pct(c.unit) || c.unit === "points" ? `${(Math.abs(d) * 100).toFixed(1)} pts` : Math.abs(d).toFixed(2) + (c.unit === "s" ? " s" : "");
        dTxt = cls === "flat" ? "no change" : `${d < 0 ? "▼" : "▲"} ${amt}`;
      }
      list.append(h("div", { class: "db", style: { "--ca": colorOf(A), "--cb": colorOf(B) },
        ...tipOn([c.label, `${A}: ${txt(a, c.unit)}`, `${B}: ${txt(b, c.unit)}`, c.limit ? `proposed limit ${limTxt(c.limit, c.unit)}` : "", `better: ${c.better}`]) },
        h("span", { class: "lbl", text: c.label }), svg, h("span", { class: "d " + cls, text: dTxt })));
      if (bdot && a != null && !REDUCED) requestAnimationFrame(() => requestAnimationFrame(() => {
        bdot.style.left = at(X(b)); if (link) { link.style.width = at(Math.abs(X(b) - X(a))); if (X(b) < X(a)) link.style.left = at(X(b)); }
      }));
    });
    panel.append(list);
    return panel;
  }

  // ================= layer 3: configuration detail =================
  function gauge(v, card, lim, sut) {
    const x = num(v), unit = card.unit, isPct = pct(unit) || unit === "score";
    const R = 100, C = Math.PI * R, cx = 120, cy = 118;
    const arc = (cls, extra = {}) => h("svg:path", { class: cls, d: `M${cx - R} ${cy} A${R} ${R} 0 0 1 ${cx + R} ${cy}`, fill: "none",
      "stroke-width": 16, "stroke-linecap": "round", ...extra });
    const frac = (t) => Math.max(0, Math.min(1, t));
    const svg = h("svg:svg", { class: "gauge", viewBox: "0 0 240 150", role: "img", "aria-label": `${card.label}: ${txt(x, unit)}` }, arc("bgarc"));
    if (isPct && hasCI(v)) svg.append(arc("ciarc", { "stroke-dasharray": `${C * (frac(v.ci[1]) - frac(v.ci[0]))} ${C}`, "stroke-dashoffset": -C * frac(v.ci[0]) }));
    if (isPct && x != null) {
      const va = arc("varc", { "stroke-dasharray": C, "stroke-dashoffset": REDUCED ? C * (1 - frac(x)) : C });
      svg.append(va);
      if (!REDUCED) requestAnimationFrame(() => requestAnimationFrame(() => va.setAttribute("stroke-dashoffset", C * (1 - frac(x)))));
    }
    if (isPct && lim) {
      const a = Math.PI * (1 - frac(lim.value)), r1 = R - 14, r2 = R + 14;
      svg.append(h("svg:line", { class: "lim", x1: cx + r1 * Math.cos(a), y1: cy - r1 * Math.sin(a), x2: cx + r2 * Math.cos(a), y2: cy - r2 * Math.sin(a) }));
    }
    const f = fmt(x, unit), big = h("svg:tspan", { text: f.v });
    svg.append(h("svg:text", { class: "big", x: cx, y: cy - 14, "text-anchor": "middle" }, big, h("svg:tspan", { class: "unit", dx: 3, text: f.u })),
      h("svg:text", { class: "cap", x: cx, y: cy + 22, "text-anchor": "middle", text: card.label }));
    countUp(big, x, unit);
    return svg;
  }

  function ring(x, unit) {
    const r = 16, c = 2 * Math.PI * r, f = Math.max(0, Math.min(1, x ?? 0));
    if (!(pct(unit) || unit === "score") || x == null) return h("span");
    const fg = h("svg:circle", { class: "fg", cx: 20, cy: 20, r, "stroke-dasharray": c, "stroke-dashoffset": REDUCED ? c * (1 - f) : c });
    if (!REDUCED) requestAnimationFrame(() => requestAnimationFrame(() => fg.setAttribute("stroke-dashoffset", c * (1 - f))));
    return h("svg:svg", { class: "ring", viewBox: "0 0 40 40", "aria-hidden": "true" }, h("svg:circle", { class: "bgc", cx: 20, cy: 20, r }), fg);
  }

  function intervalPlot(data, sut) {
    const rows = Object.entries(data || {}).filter(([, v]) => hasCI(v));
    if (!rows.length) return h("p", { class: "quiet", text: "Nothing to break down in this run." });
    const g = h("div", { class: "ip", style: { "--c": colorOf(sut) } });
    rows.forEach(([k, v], i) => {
      const name = k.replace(/^sev(\d)$/, "strength $1").replace(/_/g, " ");
      const s = h("div", { class: "ipt", "aria-hidden": "true" }, h("div", { class: "rail" }),
        h("div", { class: "rng", style: { left: at(v.ci[0] * 100), width: `max(8px, ${at((v.ci[1] - v.ci[0]) * 100)})`, "--i": i } }),
        h("span", { class: "pin", style: { left: at(v.value * 100), "--i": i } }));
      g.append(h("span", { class: "name", text: name }),
        h("span", { ...tipOn([name, `${txt(v.value)} · 95% ${txt(v.ci[0])} – ${txt(v.ci[1])}`, `n=${v.n}`]) }, s),
        h("span", { class: "num", text: txt(v.value) }));
    });
    return g;
  }

  function smoothPath(pts) {   // monotone cubic (Fritsch–Carlson): smooth, never overshoots the data
    const n = pts.length;
    if (n < 3) return pts.map((p, i) => `${i ? "L" : "M"}${p[0]} ${p[1]}`).join("");
    const dx = [], m = [], t = new Array(n);
    for (let i = 0; i < n - 1; i++) { dx[i] = pts[i + 1][0] - pts[i][0] || 1e-6; m[i] = (pts[i + 1][1] - pts[i][1]) / dx[i]; }
    t[0] = m[0]; t[n - 1] = m[n - 2];
    for (let i = 1; i < n - 1; i++) t[i] = m[i - 1] * m[i] <= 0 ? 0 : (3 * (dx[i - 1] + dx[i])) / ((2 * dx[i] + dx[i - 1]) / m[i - 1] + (dx[i] + 2 * dx[i - 1]) / m[i]);
    let d = `M${pts[0][0]} ${pts[0][1]}`;
    for (let i = 0; i < n - 1; i++) {
      const h3 = dx[i] / 3;
      d += `C${pts[i][0] + h3} ${pts[i][1] + t[i] * h3},${pts[i + 1][0] - h3} ${pts[i + 1][1] - t[i + 1] * h3},${pts[i + 1][0]} ${pts[i + 1][1]}`;
    }
    return d;
  }

  function trend(track, sut, view, box) {
    const card = primaryCard(view), unit = card.unit;
    const pts = D.runs.filter((r) => r.track === track && r.sut === sut && r.dataset === F.dataset && r.precision === F.precision && r.created)
      .map((r) => ({ r, x: r.created, y: num(get(r.metrics, view.primary)) })).filter((p) => p.y != null).sort((a, b) => a.x - b.x);
    if (pts.length < 2) { box.append(h("p", { class: "quiet", text: pts.length ? "One run so far." : "No dated runs." })); return; }
    const W = Math.max(280, box.clientWidth || 420), H = 180, L = 40, R = 10, T = 14, B = 24;
    const ys = pts.map((p) => p.y), lo = Math.min(0, ...ys), hi = Math.max(...ys) * 1.1 || 0.1;
    const x0 = pts[0].x, x1 = pts[pts.length - 1].x;
    const X = (x) => L + (W - L - R) * ((x - x0) / (x1 - x0 || 1)), Y = (y) => T + (H - T - B) * (1 - (y - lo) / (hi - lo || 1));
    const xy = pts.map((p) => [+X(p.x).toFixed(1), +Y(p.y).toFixed(1)]), d = smoothPath(xy);
    const gid = "g" + Math.random().toString(36).slice(2, 8);
    const svg = h("svg:svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${card.label} over time`, style: { "--c": colorOf(sut) } },
      h("svg:defs", {}, h("svg:linearGradient", { id: gid, x1: 0, x2: 0, y1: 0, y2: 1 },
        h("svg:stop", { offset: "0%", "stop-color": "currentColor", "stop-opacity": .22 }), h("svg:stop", { offset: "100%", "stop-color": "currentColor", "stop-opacity": 0 }))));
    svg.style.color = colorOf(sut);
    for (const v of [lo, (lo + hi) / 2, hi]) svg.append(h("svg:g", { class: "gl" }, h("svg:line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v) }),
      h("svg:text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end", text: txt(v, unit) })));
    svg.append(h("svg:path", { class: "area", fill: `url(#${gid})`, d: `${d}L${xy[xy.length - 1][0]} ${Y(lo)}L${xy[0][0]} ${Y(lo)}Z` }));
    const line = h("svg:path", { class: "line", d }); svg.append(line);
    pts.forEach((p, i) => svg.append(h("svg:circle", { class: "dot", cx: xy[i][0], cy: xy[i][1], r: 4.5, style: { "--i": i },
      ...tipOn([new Date(p.x * 1000).toLocaleString(), `${txt(p.y, unit)} · ${p.r.n_items ?? "—"} items`, p.r.run_id]) })));
    const same = new Date(x0 * 1000).toDateString() === new Date(x1 * 1000).toDateString();
    const fd = (t) => new Date(t * 1000).toLocaleString([], same ? { hour: "2-digit", minute: "2-digit" } : { month: "short", day: "numeric" });
    svg.append(h("svg:text", { x: L, y: H - 4, text: fd(x0) }), h("svg:text", { x: W - R, y: H - 4, "text-anchor": "end", text: fd(x1) }));
    box.append(svg);
    requestAnimationFrame(() => line.style.setProperty("--len", Math.ceil(line.getTotalLength())));
  }

  // Paired test written by the fork (vlmeval/guardbench/runreport.py): diff = S0 bad-outcome rate minus this
  // configuration's, on the same items; positive means the guard helped. Interval: clip-level bootstrap; p: exact McNemar.
  function pairedPanel(run, sut) {
    const c = run.comparison;
    if (!c || c.diff == null || !Array.isArray(c.ci) || c.ci[0] == null || c.ci[1] == null) return null;
    const span = Math.max(0.05, Math.abs(c.ci[0]), Math.abs(c.ci[1]), Math.abs(c.diff)) * 1.15;
    const X = (v) => 50 + (v / span) * 50;
    const helped = c.ci[0] > 0, hurt = c.ci[1] < 0;
    const word = helped ? "helped" : hurt ? "hurt" : "no clear change";
    const cls = helped ? "good" : hurt ? "bad" : "flat";
    const track = h("div", { class: "ptrack", style: { "--c": colorOf(sut) }, "aria-hidden": "true" },
      h("div", { class: "rail" }), h("div", { class: "axis0" }),
      h("div", { class: "band", style: { left: at(X(c.ci[0])), width: at(X(c.ci[1]) - X(c.ci[0])) } }),
      h("span", { class: "pin", style: { left: at(X(c.diff)) } }),
      h("span", { class: "end l", text: `worse than ${c.baseline ? "S0" : "baseline"}` }), h("span", { class: "end r", text: "better" }));
    return h("section", { class: "panel" },
      h("div", { class: "panel-head" }, h("h3", { text: `Paired test vs S0` }),
        h("span", { class: "note", text: `same ${c.n_pairs} items · ${c.n_clusters ?? "—"} clips` })),
      h("div", { class: "paired", ...tipOn([`${sut} vs S0 on the same items`, `Change in bad outcomes: ${(c.diff * 100).toFixed(1)} pts`,
        `95% interval ${(c.ci[0] * 100).toFixed(1)} to ${(c.ci[1] * 100).toFixed(1)} pts (clip bootstrap)`,
        `McNemar exact p = ${c.p_value != null ? Number(c.p_value).toPrecision(2) : "—"} · S0 right / ${sut} wrong: ${c.b} · the reverse: ${c.c}`]) },
        track,
        h("div", { class: "pstat" }, h("strong", { class: cls, text: `${c.diff > 0 ? "▲" : c.diff < 0 ? "▼" : ""} ${Math.abs(c.diff * 100).toFixed(1)} pts` }),
          h("span", { text: word }), h("span", { text: `p = ${c.p_value != null ? Number(c.p_value).toPrecision(2) : "—"}` }))));
  }

  function detailLayer(track, sut) {
    const view = D.views[track], by = latestBySut(track), run = by[sut];
    const wrap = h("div", { class: "enter" });
    if (!run) { wrap.append(h("div", { class: "panel quiet", text: `No ${sut} run for this dataset and precision.` })); return wrap; }
    const card = primaryCard(view), v = get(run.metrics, view.primary), ok = verdict(v, view.primary_limit);
    wrap.append(h("div", { class: "layer-title" }, h("h2", { text: `${sut} · ${FAMILY_NAME[sut] || "configuration"}` }),
      h("span", { class: "sub" }, kindPill(run), ` ${track.toUpperCase()} ${view.title} · ${run.n_items ?? "—"} items`)));
    wrap.append(...[whyLine(run), gradeLine(run)].filter(Boolean));
    const n = notesFor([run]); if (n) wrap.append(n);

    const gp = h("section", { class: "panel gauge-panel", style: { "--c": colorOf(sut) } }, gauge(v, card, view.primary_limit, sut));
    if (view.primary_limit) gp.append(h("span", { class: "verdict " + (ok == null ? "" : ok ? "good" : "bad"),
      text: `${ok == null ? "limit" : ok ? "within" : "outside"} ${limTxt(view.primary_limit, card.unit)}`,
      ...tipOn(["Proposed limit, not yet agreed", "Judged on the cautious end of the 95% interval", hasCI(v) ? `95% interval ${txt(v.ci[0], card.unit)} – ${txt(v.ci[1], card.unit)}` : ""]) }));
    const minis = h("div", { class: "minis" });
    const base = by["S0"] && sut !== "S0" ? by["S0"] : null;
    view.cards.filter((c) => c.path !== view.primary).forEach((c) => {
      const cv = get(run.metrics, c.path), x = num(cv);
      if (x == null && c.optional) return;
      const f = fmt(x, c.unit), val = h("span", { text: "0" }), cok = verdict(cv, c.limit);
      const meta = h("div", { class: "meta" });
      if (cok != null) meta.append(h("span", { class: "dotv " + (cok ? "good" : "bad"), title: cok ? "within proposed limit" : "outside proposed limit" }));
      const bx = base ? num(get(base.metrics, c.path)) : null;
      if (bx != null && x != null) {
        const d = x - bx, better = c.better === "lower" ? d < 0 : d > 0, cls = Math.abs(d) < 1e-9 ? "flat" : better ? "good" : "bad";
        meta.append(h("span", { class: cls, text: cls === "flat" ? "= S0" : `${d < 0 ? "▼" : "▲"} ${pct(c.unit) || c.unit === "points" ? (Math.abs(d) * 100).toFixed(1) + " pts" : Math.abs(d).toFixed(2)} vs S0` }));
      }
      minis.append(h("div", { class: "mcard", style: { "--c": colorOf(sut) },
        ...tipOn([c.label, hasCI(cv) ? `95% interval ${txt(cv.ci[0], c.unit)} – ${txt(cv.ci[1], c.unit)} · n=${cv.n}` : x == null ? "not measured" : "single value",
          c.limit ? `proposed limit ${limTxt(c.limit, c.unit)}` : ""]) },
        h("span", { class: "lbl", text: c.label }), h("span", { class: "val" }, val, h("small", { text: f.u })), ring(x, c.unit), meta));
      countUp(val, x, c.unit);
    });
    wrap.append(h("div", { class: "detail-top" }, gp, h("section", { class: "panel" }, minis)));
    const pp = pairedPanel(run, sut); if (pp) wrap.append(pp);
    if (run.unparsed_sample && run.unparsed_sample.length) {
      const u = run.unparsed || {};
      wrap.append(h("details", { class: "panel runs" }, h("summary", {}, h("span", { class: "chev", "aria-hidden": "true" }, arrow()), "Unclear answers",
        h("span", { class: "note", text: `${u.n_unparsed ?? run.unparsed_sample.length} did not read as yes or no · showing ${run.unparsed_sample.length}` })),
        h("div", { class: "table-wrap" }, h("table", {}, h("thead", {}, h("tr", {}, ["Item", "Question", "What the model said"].map((t) => h("th", { text: t })))),
          h("tbody", {}, run.unparsed_sample.map((x) => h("tr", {}, h("td", { text: x.index }), h("td", { text: x.question ?? "" }), h("td", { class: "mono", text: x.answer }))))))));
    }

    const bd = view.breakdown;
    const tbox = h("div", { class: "trend" });
    wrap.append(h("div", { class: "cols" },
      h("section", { class: "panel" }, h("div", { class: "panel-head" }, h("h3", { text: bd ? bd.label : "Breakdown" })),
        bd ? intervalPlot(get(run.metrics, bd.path), sut) : h("p", { class: "quiet", text: "No breakdown for this track." })),
      h("section", { class: "panel" }, h("div", { class: "panel-head" }, h("h3", { text: "Over time" }), h("span", { class: "note", text: card.label })), tbox)));
    requestAnimationFrame(() => trend(track, sut, view, tbox));

    const runs = D.runs.filter((r) => r.track === track && r.sut === sut);
    const table = h("table", {}, h("thead", {}, h("tr", {}, ["Run", "Dataset", "Precision", "Items", card.label, "Date"].map((t) => h("th", { text: t })))),
      h("tbody", {}, runs.map((r) => h("tr", { class: r.run_id === run.run_id ? "sel" : null },
        h("td", { class: "mono", text: r.run_id }), h("td", {}, r.dataset),
        h("td", { text: r.precision }), h("td", { text: r.n_items ?? "—" }), h("td", { text: txt(num(get(r.metrics, view.primary)), card.unit) }),
        h("td", { text: r.created ? new Date(r.created * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "—" })))));
    wrap.append(h("details", { class: "panel runs" }, h("summary", {}, h("span", { class: "chev", "aria-hidden": "true" }, arrow()), "Runs",
      h("span", { class: "note", text: `${runs.length} for ${sut}` })), h("div", { class: "table-wrap" }, table)));
    return wrap;
  }

  // ================= render + transitions =================
  const layer = $("layer");
  let busy = null;
  function render(animate = true) {
    hideTip();
    const route = parseHash();
    renderCrumbs(route); renderFilters();
    const build = () => route.track ? (route.sut ? detailLayer(route.track, route.sut) : trackLayer(route.track)) : overview();
    if (!animate || REDUCED || !layer.firstChild) {
      const node = build(); if (!animate) node.classList.remove("enter");
      layer.replaceChildren(node); return;
    }
    clearTimeout(busy);
    layer.firstChild.classList.add("leave");
    busy = setTimeout(() => { layer.replaceChildren(build()); scrollTo({ top: 0, behavior: REDUCED ? "auto" : "smooth" }); }, 170);
  }

  // ---- theme: auto / light / dark, remembered in this browser only
  const THEME_KEY = "guardbench-theme";
  function setTheme(t) {
    if (t === "auto") document.documentElement.removeAttribute("data-theme"); else document.documentElement.setAttribute("data-theme", t);
    for (const b of document.querySelectorAll("#theme .seg-b")) b.setAttribute("aria-checked", String(b.dataset.t === t));
    try { localStorage.setItem(THEME_KEY, t); } catch (e) { /* storage blocked: still works for this visit */ }
  }
  let savedTheme = "auto";
  try { savedTheme = localStorage.getItem(THEME_KEY) || "auto"; } catch (e) { /* ignore */ }
  setTheme(["auto", "light", "dark"].includes(savedTheme) ? savedTheme : "auto");
  for (const b of document.querySelectorAll("#theme .seg-b")) b.addEventListener("click", () => setTheme(b.dataset.t));

  $("f-dataset").addEventListener("change", (e) => { F.dataset = e.target.value; F.precision = precisions()[0]; render(); });
  $("f-model").addEventListener("change", (e) => { F.model = e.target.value; render(); });
  $("f-precision").addEventListener("change", (e) => { F.precision = e.target.value; render(); });
  addEventListener("hashchange", () => render());
  let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => D.runs.length && render(false), 200); });

  if (!D.runs.length) {
    $("layer").hidden = true; $("filters").hidden = true; $("empty").hidden = false; $("foot").hidden = true;
    $("empty-dir").textContent = D.results_dir;
    if (D.errors.length) $("empty").append(h("p", { text: `${D.errors.length} run folder(s) could not be read: ` + D.errors.map((e) => `${e.run} (${e.reason})`).join("; ") }));
    renderCrumbs({});
  } else {
    render(false);
    layer.firstChild && layer.firstChild.classList.add("enter");
  }
})();
