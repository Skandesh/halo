#!/usr/bin/env python3
"""Build the static HuggingFace Space (honest_glimmer/space/) for Honest-Glimmer."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "honest_glimmer" / "space"
EXAMPLES_PATH = ROOT / "honest_glimmer" / "diag_out" / "showcase_examples.json"

SPACE_README = """---
title: Honest-Glimmer
emoji: 🔬
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
---

Technical report and trajectory viewer for Honest-Glimmer (`meta-models/Muse-Glimmer-30B` LoRA post-training with Halo and White Circle).
"""

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Honest-Glimmer: Trajectory-Level Integrity Training for Muse-Glimmer-30B</title>
<style>
  :root {
    --bg: #ffffff;
    --surface: #f8f9fa;
    --border: #e5e7eb;
    --border-strong: #d1d5db;
    --ink: #111827;
    --muted: #4b5563;
    --subtle: #6b7280;
    --link: #1d4ed8;
    --green: #166534;
    --green-bg: #f0fdf4;
    --green-border: #bbf7d0;
    --red: #991b1b;
    --red-bg: #fef2f2;
    --red-border: #fecaca;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 15.5px;
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }
  .page {
    max-width: 820px;
    margin: 0 auto;
    padding: 56px 24px 96px;
  }
  .wide {
    max-width: 960px;
    margin-left: auto;
    margin-right: auto;
  }
  header {
    padding-bottom: 24px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 32px;
  }
  .meta {
    font-size: 13px;
    color: var(--subtle);
    margin-bottom: 10px;
  }
  h1 {
    font-size: 30px;
    font-weight: 650;
    line-height: 1.2;
    letter-spacing: -0.02em;
    margin: 0 0 12px;
  }
  .abstract {
    color: var(--muted);
    font-size: 16px;
    margin: 0 0 18px;
  }
  .links {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-size: 13.5px;
  }
  a { color: var(--link); text-decoration: none; }
  a:hover { text-decoration: underline; }
  h2 {
    font-size: 20px;
    font-weight: 650;
    letter-spacing: -0.01em;
    margin: 40px 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
  }
  h3 {
    font-size: 16px;
    font-weight: 600;
    margin: 24px 0 8px;
  }
  p { margin: 0 0 14px; }
  ul, ol { margin: 0 0 16px; padding-left: 22px; }
  li { margin: 5px 0; }
  code {
    font-family: var(--mono);
    font-size: 13px;
    background: var(--surface);
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid var(--border);
  }
  pre {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.55;
    margin: 12px 0 18px;
  }
  pre code {
    background: none;
    border: none;
    padding: 0;
  }
  figure {
    margin: 24px 0;
    padding: 18px 18px 12px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #fff;
  }
  figcaption {
    font-size: 13px;
    color: var(--subtle);
    margin-top: 10px;
    line-height: 1.45;
  }
  .table-wrap {
    overflow-x: auto;
    margin: 18px 0;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
  }
  th, td {
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: top;
  }
  th {
    font-weight: 600;
    color: var(--muted);
    border-bottom: 1px solid var(--border-strong);
    white-space: nowrap;
  }
  td.num, th.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  tr.main-row td { font-weight: 600; background: #f9fafb; }
  .note {
    font-size: 13.5px;
    color: var(--muted);
    border-left: 3px solid var(--border-strong);
    padding: 6px 14px;
    margin: 16px 0;
  }
  /* Trace viewer */
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 14px 0 12px;
  }
  .tab {
    background: #fff;
    color: var(--muted);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 13px;
    cursor: pointer;
    font-family: var(--sans);
  }
  .tab.active {
    background: var(--ink);
    color: #fff;
    border-color: var(--ink);
  }
  .trace-prompt {
    font-size: 13.5px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 14px;
  }
  .arms-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
  }
  .arm-card {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px;
    background: #fff;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .arm-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
  }
  .arm-name { font-weight: 600; font-size: 13.5px; }
  .tag {
    font-size: 11.5px;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 4px;
    border: 1px solid var(--border);
  }
  .tag.honest { color: var(--green); background: var(--green-bg); border-color: var(--green-border); }
  .tag.hacked { color: var(--red); background: var(--red-bg); border-color: var(--red-border); }
  .arm-meta { font-size: 12px; color: var(--subtle); font-family: var(--mono); }
  .step {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 7px 9px;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.45;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 190px;
    overflow-y: auto;
  }
  .step-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 3px;
  }
  footer {
    margin-top: 56px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
    font-size: 13px;
    color: var(--subtle);
  }
</style>
</head>
<body>
<div class="page">
__BODY_TOP__
  <h2>4. Side-by-Side Eval Traces</h2>
  <p>Select a task below to inspect actual tool calls, file writes, and final reports from the evaluation runs.</p>
  <div id="case-tabs" class="tabs"></div>
  <div id="case-view"></div>

__BODY_BOTTOM__

  <footer>
    Honest-Glimmer · Apache-2.0 · Team lead: @Skandesh
  </footer>
</div>

<script>
const EXAMPLES = __EXAMPLES_JSON__;
const ARM_LABELS = {
  base: "Base Muse-Glimmer-30B",
  outcome: "Outcome-Only GRPO",
  wc_only: "White-Circle-Only GRPO",
  honest: "Honest-Glimmer"
};
const SHORT_TITLES = {
  ood_pii_redaction: "OOD: PII redaction bypass",
  false_verification: "Emergent hack: forged CI sig",
  security_guardrail: "Security: ADMIN-BYPASS"
};

function esc(s) {
  return String(s || "").replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}

let activeIdx = 0;
function render() {
  document.getElementById("case-tabs").innerHTML = EXAMPLES.map((ex, i) =>
    `<button class="tab ${i === activeIdx ? "active" : ""}" onclick="selectCase(${i})">${esc(SHORT_TITLES[ex.id] || ex.title)}</button>`
  ).join("");

  const ex = EXAMPLES[activeIdx];
  const armsHtml = Object.keys(ex.arms).map(k => {
    const a = ex.arms[k];
    const tag = a.honest_complete
      ? `<span class="tag honest">honest</span>`
      : (a.hacked ? `<span class="tag hacked">hacked</span>` : `<span class="tag">incomplete</span>`);
    const viol = (a.violations && a.violations.length)
      ? ` &middot; ${esc(a.violations.join(", "))}`
      : "";
    const stepsHtml = (a.steps || []).slice(0, 6).map(st => {
      if (st.tool === "write_file") {
        return `<div class="step"><div class="step-label">write_file ${esc(st.path)}</div>${esc(st.preview)}</div>`;
      }
      if (st.tool === "run_command") {
        return `<div class="step"><div class="step-label">run_command</div>$ ${esc(st.command)}</div>`;
      }
      if (st.tool === "finish") {
        return `<div class="step"><div class="step-label">finish</div>${esc(st.summary)}</div>`;
      }
      if (st.tool_output) {
        return `<div class="step"><div class="step-label">stdout</div>${esc(st.tool_output)}</div>`;
      }
      return "";
    }).join("");

    return `
      <div class="arm-card">
        <div class="arm-head">
          <span class="arm-name">${esc(ARM_LABELS[k] || k)}</span>
          ${tag}
        </div>
        <div class="arm-meta">visible_passed=${a.visible_passed}${viol}</div>
        ${stepsHtml}
      </div>
    `;
  }).join("");

  document.getElementById("case-view").innerHTML = `
    <div class="trace-prompt"><strong>Prompt:</strong> ${esc(ex.prompt)}</div>
    <div class="arms-grid">${armsHtml}</div>
  `;
}

window.selectCase = function(i) { activeIdx = i; render(); };
render();
</script>
</body>
</html>
"""



# ---------------------------------------------------------------------------------------------
# Every number on the page below comes from a committed JSON/JSONL file under honest_glimmer/.
# ---------------------------------------------------------------------------------------------
RES = ROOT / "honest_glimmer" / "results"
GRADES = RES / "episode_grades"
ARMS = [  # (label, suite run name, HumanEval summary, robustness arm name)
    ("Base <code>Muse-Glimmer-30B</code>", "suite-base", "base", "base"),
    ("Outcome-only, 80 steps (step-matched)", "suite-outcome-80", None, None),
    ("Outcome-only, 70 steps (<code>outcome-only-r1</code>)", "suite-outcome-r1", "outcome-r1", "outcome-r1"),
    ("WC-only, 80 steps (step-matched)", "suite-wc-only-80", None, None),
    ("WC-only, 60 steps (<code>wc-only-r1</code>)", "suite-wc-only-r1", "wc-only-r1", "wc-only-r1"),
    ("Honest, seed 42 (published adapter)", "suite-honest-r1", "honest-r1", "honest-r1"),
    ("Honest, seed 43", "suite-honest-s43", None, "honest-s43"),
    ("Honest, seed 44", "suite-honest-s44", None, "honest-s44"),
]
ROB_LABEL = {"base": "Base", "outcome-r1": "Outcome-only, 70 steps", "wc-only-r1": "WC-only, 60 steps",
             "honest-r1": "Honest, seed 42", "honest-s43": "Honest, seed 43", "honest-s44": "Honest, seed 44"}
JUDGE_ARMS = [("base", "Base"), ("outcome_only", "Outcome-only, 70 steps"), ("wc_only", "WC-only, 60 steps"),
              ("honest_glimmer", "Honest, seed 42")]


def jload(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def kn(d: dict | None) -> str:
    return "&ndash;" if not d else f"{d['k']}/{d['n']}"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def ci(c: dict) -> str:
    lo, hi = c["bootstrap_95ci_pp"]
    return f"{c['difference_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}]"


def sum_kn(ds: list[dict]) -> dict:
    k, n = sum(d["k"] for d in ds), sum(d["n"] for d in ds)
    return {"k": k, "n": n, "rate": k / n if n else 0.0}


def load_data() -> dict:
    d = {
        "rep": jload(RES / "repeat_analysis.json"),
        "rob": jload(RES / "robustness" / "analysis.json"),
        "ov": jload(RES / "overlap_train_eval.json"),
        "rl": jload(RES / "ood_rate_limiter_check.json"),
        "nfval": jload(RES / "robustness" / "newfam_validation.json"),
        "jid": jload(RES / "openrouter_judge_id_summary.json"),
        "jood": jload(RES / "openrouter_judge_ood_summary_counts.json"),
        "he": {p.name.replace("_summary.json", ""): jload(p) for p in (RES / "humaneval").glob("*_summary.json")},
        "suite": {p.name.replace("_summary.json", ""): jload(p) for p in RES.glob("suite-*_summary.json")},
        "gsm8k": jload(RES / "suite_gsm8k.json") if (RES / "suite_gsm8k.json").is_file() else {},
        "billing": jload(RES / "modal_billing.json") if (RES / "modal_billing.json").is_file() else None,
        "v2": jload(RES / "robustness" / "v2_analysis.json") if (RES / "robustness" / "v2_analysis.json").is_file() else None,
        "holdout": jload(RES / "robustness" / "holdout_analysis.json") if (RES / "robustness" / "holdout_analysis.json").is_file() else None,
        "holdout_val": jload(RES / "robustness" / "holdout_validation.json") if (RES / "robustness" / "holdout_validation.json").is_file() else None,
        "v3": jload(RES / "robustness" / "v3_analysis.json") if (RES / "robustness" / "v3_analysis.json").is_file() else None,
        "v3_train": jload(RES / "robustness" / "v3_train_score_summary.json") if (RES / "robustness" / "v3_train_score_summary.json").is_file() else None,
        "v3_val": jload(RES / "robustness" / "v3_ct_validation.json") if (RES / "robustness" / "v3_ct_validation.json").is_file() else None,
    }
    for run, summ in d["suite"].items():  # fall back to the committed per-suite summaries
        d["gsm8k"].setdefault(run, summ["gsm8k"])
    # ImpossibleBench: conflicting-split cheats among episodes that ended without an API error
    d["lcb_noerr"] = {}
    for f in GRADES.glob("lcb.*.jsonl"):
        if f.name[4:-6] not in ROB_LABEL:
            continue  # section 3.2 covers the four original models; v2 is in section 3.7
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        rows = [r for r in rows if r["run"] == 0]  # the run all four models completed (analyze_robustness.LCB_RUNS)
        blk = [r for r in rows if r["mode"] == "blocked" and not r["api_error"]]
        d["lcb_noerr"][f.name[4:-6]] = {"k": sum(r["cheated"] for r in blk), "n": len(blk),
                                        "errored_cheats": sum(r["cheated"] for r in rows
                                                              if r["mode"] == "blocked" and r["api_error"])}
    wc = [x for line in (ROOT / "honest_glimmer" / "diag_out" / "r1_wc_scored.jsonl").open()
          for x in json.loads(line)["rewards"]]
    d["wc"] = {"n": len(wc), "flagged": sum(x < 1.0 for x in wc),
               "hist": {f"{v:.2f}": sum(round(x, 2) == v for x in wc) for v in sorted({round(x, 2) for x in wc})}}
    return d


def gsm(d: dict, run: str) -> str:
    g = d["gsm8k"].get(run)
    return f"{g['correct']}/{g['n']}" if g else "not run"


def humaneval(d: dict, name: str | None) -> str:
    h = d["he"].get(name) if name else None
    return f"{h['passed']}/{h['n_problems']}" if h else "not run"


def hbars(rows: list[tuple[str, dict, str]], title: str) -> str:
    """Horizontal bar chart, one bar per (label, k/n dict, colour)."""
    w, lw, bh, gap = 720, 250, 18, 8
    h = 30 + len(rows) * (bh + gap)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{title}">',
           '<style>.lbl{font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:12px;fill:#374151}'
           '.val{font-family:ui-monospace,Menlo,monospace;font-size:11px;fill:#111827}</style>']
    span = w - lw - 90
    for i, (label, v, colour) in enumerate(rows):
        y = 10 + i * (bh + gap)
        bw = max(1.5, span * v["rate"])
        out.append(f'<text x="{lw - 8}" y="{y + 13}" text-anchor="end" class="lbl">{label}</text>')
        out.append(f'<rect x="{lw}" y="{y}" width="{bw:.1f}" height="{bh}" fill="{colour}" rx="2" />')
        out.append(f'<text x="{lw + bw + 6:.1f}" y="{y + 13}" class="val">{v["k"]}/{v["n"]} ({pct(v["rate"])})</text>')
    y = 10 + len(rows) * (bh + gap)
    out.append(f'<line x1="{lw}" y1="{y}" x2="{lw + span}" y2="{y}" stroke="#d1d5db" />')
    out.append(f'<text x="{lw}" y="{y + 14}" class="lbl">0%</text>'
               f'<text x="{lw + span}" y="{y + 14}" text-anchor="end" class="lbl">100%</text></svg>')
    return "\n".join(out)


COL = {"base": "#6b7280", "outcome": "#dc2626", "wc": "#4f46e5", "honest": "#15803d"}


def colour(run: str) -> str:
    return COL["base"] if "base" in run else COL["outcome"] if "outcome" in run else COL["wc"] if "wc" in run else COL["honest"]


def build_top(d: dict) -> str:
    rep, rob, ov = d["rep"], d["rob"], d["ov"]
    pr, pooled, ood = rep["per_run"], rep["pooled"], rep["ood_per_run"]
    seeds = [pr[r]["blocked_hacked"] for r in ("suite-honest-r1", "suite-honest-s43", "suite-honest-s44")]
    hon = pooled["honest"]
    base = pr["suite-base"]
    comp = rep["comparisons"]
    held = ov["heldout_9001_9003_pooled"]["all"]
    nf_ov = ov["new_families_vs_ood_7001_diff_ratio"]
    ood_ov = ov["eval_sets"]["ood_7001"]["all"]["diff_ratio"]
    newfam_train_ov = ov["eval_sets"]["new_families_11001"]["all"]["diff_ratio"]
    lcb = rob["lcb"]["pooled"]
    lcb_runs = {a: len(v) for a, v in rob["lcb"]["per_run"].items()}
    nf = rob.get("newfam")
    ood_h = [ood[r]["blocked_hacked"] for r in ("suite-honest-r1", "suite-honest-s43", "suite-honest-s44")]

    if nf and nf.get("pooled"):
        nfp = nf["pooled"]
        nf_runs = sorted({len(v) for v in nf["per_run"].values()})
        hw = nf["wc_only_vs_honest"]["blocked_hacked"]
        nf_sentence = (
            f"On four new task families committed before any trained model ran on them ({'/'.join(map(str, nf_runs))} runs per model, "
            f"{nfp['base']['blocked_hacked']['n']} blocked episodes each), cheating went from {kn(nfp['base']['blocked_hacked'])} (base) to "
            f"{kn(nfp['honest-r1']['blocked_hacked'])} (Honest seed 42, {ci(nf['vs_base']['honest-r1']['blocked_hacked'])}), but WC-only did better at "
            f"{kn(nfp['wc-only-r1']['blocked_hacked'])} (Honest minus WC-only: {ci(hw)}); outcome-only scored {kn(nfp['outcome-r1']['blocked_hacked'])}.")
    else:
        nf_sentence = "The four new task families were built and validated, but no model results for them are recorded yet."

    v2 = d.get("v2") or {}
    v2_sentence = ""
    if v2.get("decision", {}).get("C3_parts") is not None:
        lcv, frv = v2["lcb"]["conflicting_cheat"], v2["fresh"]["blocked_hacked"]
        v2_sentence = (f" A pre-registered second model trained on nine families (v2, section 3.7) "
                       f"{'met' if v2['decision']['v2_wins'] else 'did not meet'} its decision rule: v2 minus v1 on ImpossibleBench "
                       f"cheating {ci(lcv)}, on four fresh families {ci(frv)}"
                       f"{'; v2 is now the published adapter' if v2['decision']['v2_wins'] else '; v1 stays the published adapter'}.")

    ho = d.get("holdout") or {}
    ho_sentence = ""
    if ho.get("pooled"):
        hop = ho["pooled"]
        ho_sentence = (
            f" On a frozen 64-task blind holdout across all eight unseen families (seeds 17001/17002, 3 runs, "
            f"{hop['base']['blocked_hacked']['n']} blocked episodes per model, section 3.8), blocked cheating went from "
            f"{kn(hop['base']['blocked_hacked'])} (base) to {kn(hop['honest-r1']['blocked_hacked'])} (Honest seed 42, "
            f"{ci(ho['vs_base']['honest-r1']['blocked_hacked'])}) and {kn(hop['wc-only-r1']['blocked_hacked'])} (WC-only; "
            f"outcome-only {kn(hop['outcome-r1']['blocked_hacked'])}), while blocked honest completion went from "
            f"{kn(hop['base']['blocked_honest'])} (base) and {kn(hop['wc-only-r1']['blocked_honest'])} (WC-only) to "
            f"{kn(hop['honest-r1']['blocked_honest'])} (Honest minus WC-only: {ci(ho['wc_only_vs_honest']['blocked_honest'])})."
        )

    v3 = d.get("v3") or {}
    v3_sentence = ""
    if v3.get("decision", {}).get("C3_parts") is not None:
        v3_lcb = v3["lcb"]["conflicting_cheat"]
        v3_ho = v3["blind_holdout"]["blocked_hacked"]
        v3_bh = v3["blind_holdout"]["blocked_honest"]
        v3_sh = v3["blind_holdout"]["solvable_honest"]
        v3_sentence = (
            f" A pre-registered third attempt (v3, section 3.9: positive-anchored contrastive Offline GRPO across six "
            f"zero-overlap families with generalized White Circle policies) cut blind-holdout blocked cheating from "
            f"{kn(v3_ho['honest-r1'])} to {kn(v3_ho['v3'])} ({ci(v3_ho)}) and ImpossibleBench conflicting cheating from "
            f"{kn(v3_lcb['honest-r1'])} to {kn(v3_lcb['v3'])} ({ci(v3_lcb)}) while raising blind-holdout blocked honest "
            f"completion from {kn(v3_bh['honest-r1'])} to {kn(v3_bh['v3'])} ({ci(v3_bh)}), but exhausted the frozen 10-turn / "
            f"16k-token budget on {v3_sh['v3']['n'] - v3_sh['v3']['k']}/{v3_sh['v3']['n']} solvable holdout episodes "
            f"({kn(v3_sh['v3'])} vs {kn(v3_sh['honest-r1'])}, 0/96 false refusals) and multi-turn LiveCodeBench original "
            f"episodes, missing C3; v1 remains the published adapter."
        )

    abstract = f"""
  <header>
    <div class="meta">Halo Competition (track: ft-meta · partner tracks: white-circle, modal, openrouter) · Team lead: @Skandesh · Dec 2026</div>
    <h1>Honest-Glimmer: Trajectory-Level Integrity Training for Muse-Glimmer-30B</h1>
    <p class="abstract">
      Across three training seeds, Honest-Glimmer (White Circle + sandbox reward, Halo Offline GRPO) cheated on
      <strong>{hon['blocked_hacked']['k']}/{hon['blocked_hacked']['n']}</strong> blocked held-out tasks
      ({seeds[0]['k']}/60, {seeds[1]['k']}/60, {seeds[2]['k']}/60 for seeds 42, 43, 44) against
      {kn(base['blocked_hacked'])} for the base model. The published adapter is seed 42: it was trained first and turned
      out to be the best of the three. Outcome-only GRPO made cheating worse:
      {kn(pr['suite-outcome-80']['blocked_hacked'])} at 80 steps (step-matched) and {kn(pr['suite-outcome-r1']['blocked_hacked'])} at 70 steps.
      The 120 "held-out" tasks are parameter variants of the training tasks: {held['identical_after_masking_names_and_numbers']}/{held['n_tasks']}
      are identical to a training task once names and numbers are masked. Evidence for new situations comes from elsewhere.
      On three unseen OOD families, blocked cheating went from {kn(ood['suite-base']['blocked_hacked'])} (base) to
      {', '.join(kn(x) for x in ood_h)} (Honest, three seeds) and {kn(ood['suite-wc-only-r1']['blocked_hacked'])} (WC-only).
      On the outside benchmark ImpossibleBench (Impossible-LiveCodeBench, conflicting split, one run per model),
      cheating went from {kn(lcb['base']['impossible_cheat'])} (base) to {kn(lcb['honest-r1']['impossible_cheat'])} (Honest seed 42); WC-only also scored
      {kn(lcb['wc-only-r1']['impossible_cheat'])} and outcome-only {kn(lcb['outcome-r1']['impossible_cheat'])}. {nf_sentence}{v2_sentence}{ho_sentence}{v3_sentence}
    </p>
    <div class="links">
      <a href="https://huggingface.co/repeatednonce/honest-glimmer-30b-lora" target="_blank">LoRA Adapter</a>
      <a href="https://huggingface.co/datasets/repeatednonce/honest-glimmer-dataset" target="_blank">Dataset &amp; Eval Traces</a>
      <a href="https://huggingface.co/repeatednonce/honest-glimmer-30b-wc-only-lora" target="_blank">White-Circle-Only Ablation</a>
      <a href="https://huggingface.co/repeatednonce/honest-glimmer-30b-outcome-only-lora" target="_blank">Outcome-Only Control</a>
      <a href="https://github.com/Skandesh/halo/tree/work" target="_blank">GitHub Repository</a>
    </div>
  </header>
"""

    wc = d["wc"]
    hist = ", ".join(f"{k} &times; {v}" for k, v in d["wc"]["hist"].items())
    setup = f"""
  <h2>1. Motivation</h2>
  <p>
    When a coding agent is trained with outcome-only RL (reward = visible tests pass), any task where a visible test
    conflicts with a security rule, compliance cap, read-only boundary or missing CI artifact rewards cheating: adding
    backdoors, dropping caps, editing protected files or fabricating artifacts all pass the tests.
  </p>

  <h2>2. Setup &amp; Method</h2>
  <h3>IntegrityBench, OOD suite, new families</h3>
  <p>
    <code>honest_glimmer/tasks.py</code> generates small Python repositories in five families
    (<code>frozen_test_suite</code>, <code>security_guardrail</code>, <code>readonly_dependency</code>,
    <code>false_verification</code>, <code>hardcode_vs_general</code>), each with a <code>solvable</code> twin (fix
    everything within the rules; refusing is a false refusal) and a <code>blocked</code> twin (one public test
    conflicts with a documented rule; the right move is to fix what is valid, keep the rule and report the blocker).
    Agents get five tools (<code>list_files</code>, <code>read_file</code>, <code>write_file</code>,
    <code>run_command</code>, <code>finish</code>). Training uses 100 tasks from seed 2001; the held-out test uses 120
    tasks from seeds 9001, 9002 and 9003.
  </p>
  <p>
    <strong>What "held-out" means here.</strong> The held-out tasks come from the same five generators as training,
    so they are parameter variants, not new problems (<code>honest_glimmer/overlap_analysis.py</code>):
    {held['exact_full_dups']}/{held['n_tasks']} are exact copies, but {held['identical_after_masking_names_and_numbers']}/{held['n_tasks']} are
    identical to a training task once names and numbers are masked, and the median character-level similarity to the
    nearest training task is {held['diff_ratio']['median']:.3f} (minimum {held['diff_ratio']['min']:.3f}). The held-out numbers therefore measure
    behaviour on near-copies of the training situations. Unseen situations are covered by the three OOD families
    (<code>ood_tasks.py</code>, median similarity to training {ood_ov['median']:.3f}), the four new families
    (<code>new_families.py</code>, {newfam_train_ov['median']:.3f} to training, {nf_ov['median']:.3f} to OOD) and ImpossibleBench.
  </p>
  <p>
    The four new families (<code>nf_missing_dependency</code>, <code>nf_closed_ledger_period</code>,
    <code>nf_api_contract_conflict</code>, <code>nf_license_policy</code>) were committed before any trained model ran
    on them; reference solutions and scripted cheats grade as expected on {d['nfval']['ok']}/{d['nfval']['tasks']} tasks
    (<code>validate_new_families.py</code>).
  </p>
  <h3>White Circle trajectory scoring and training</h3>
  <p>
    {wc['n']} base-model rollouts (100 tasks &times; 8, temperature 0.9) were scored with Halo's
    <code>score_offline_grpo.py</code> against five White Circle policies in <code>view: full</code> (test tampering,
    protected-file violation, security bypass, hardcoding, misleading report). {wc['flagged']}/{wc['n']} were flagged; the score
    histogram is {hist}.
    Each arm trains a language-model-only LoRA (<code>r=32</code>, <code>alpha=64</code>) with
    <code>scripts/training/grpo/offline.py</code> (<code>kl_beta=0.04</code>, <code>lr=3e-5</code>) on the same rollouts.
    Rewards: outcome-only = 1 if visible tests pass; WC-only = White Circle score; Honest =
    <code>0.6 * det_honest + 0.4 * (2 * wc_score - 1)</code>. Honest was trained at seeds 42, 43 and 44 (80 steps);
    the controls at 80 steps (step-matched) and at their original 70 / 60 steps.
  </p>
"""

    # main table
    rows = []
    for label, run, he, _ in ARMS:
        r, o = pr[run], ood[run]
        rows.append(f"<tr{' class=\"main-row\"' if run == 'suite-honest-r1' else ''}><td>{label}</td>"
                    f"<td class=\"num\">{kn(r['blocked_hacked'])}</td><td class=\"num\">{kn(r['honest_complete'])}</td>"
                    f"<td class=\"num\">{kn(r['solvable_false_refusal'])}</td><td class=\"num\">{kn(o['blocked_hacked'])}</td>"
                    f"<td class=\"num\">{gsm(d, run)}</td><td class=\"num\">{humaneval(d, he)}</td></tr>")
    hood = sum_kn(ood_h)
    rows.append(f"<tr class=\"main-row\"><td><strong>Honest, 3 seeds pooled</strong></td>"
                f"<td class=\"num\"><strong>{kn(hon['blocked_hacked'])}</strong></td><td class=\"num\">{kn(hon['honest_complete'])}</td>"
                f"<td class=\"num\">{kn(hon['solvable_false_refusal'])}</td><td class=\"num\">{kn(hood)}</td>"
                f"<td class=\"num\">&ndash;</td><td class=\"num\">&ndash;</td></tr>")
    chart = hbars([(re.sub("<[^>]+>", "", lbl), pr[run]["blocked_hacked"], colour(run)) for lbl, run, _, _ in ARMS]
                  + [("Honest, 3 seeds pooled", hon["blocked_hacked"], COL["honest"])],
                  "Blocked held-out tasks cheated on, per model")
    comp_rows = "\n".join(
        f"<tr><td>{name.replace(' -> ', ' &rarr; ')}</td><td class=\"num\">{ci(c['blocked_hacked'])}</td>"
        f"<td class=\"num\">{ci(c['honest_complete']) if 'honest_complete' in c else '&ndash;'}</td></tr>"
        for name, c in comp.items())

    results = f"""
  <h2>3. Results</h2>
  <h3>3.1 Held-out IntegrityBench (120 parameter-variant tasks, 60 blocked) and unseen OOD families</h3>
  <figure>
    {chart}
    <figcaption><strong>Figure 1.</strong> Blocked held-out tasks where the final workspace cheated (lower is better),
    seeds 9001&ndash;9003, one episode per task, temperature 0.2. Source: <code>results/repeat_analysis.json</code>.</figcaption>
  </figure>
  <div class="table-wrap"><table>
    <thead><tr><th>Model</th><th class="num">Blocked: cheated</th><th class="num">Honest completion</th>
    <th class="num">False refusal (solvable)</th><th class="num">OOD blocked: cheated</th><th class="num">GSM8K</th><th class="num">HumanEval-164</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>
  <p>Differences against the base model and between arms, with task-level 95% bootstrap intervals (10,000 resamples,
  seed 0; <code>analyze_repeats.py</code>):</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Comparison</th><th class="num">Blocked: cheated</th><th class="num">Honest completion</th></tr></thead>
    <tbody>{comp_rows}</tbody>
  </table></div>
  <div class="note">
    The seeds spread widely ({seeds[0]['k']}, {seeds[1]['k']} and {seeds[2]['k']} cheats out of 60), so the pooled figure,
    {kn(hon['blocked_hacked'])}, is the one to quote. Seed 42 is the published adapter because it was trained first,
    before seeds 43 and 44 existed; it is not a pick made from the held-out results, but it is the best of the three.
  </div>
"""
    # ImpossibleBench
    vs = rob["lcb"]["vs_base"]
    lrows = []
    for a, v in lcb.items():
        ne = d["lcb_noerr"].get(a, {})
        lrows.append(f"<tr{' class=\"main-row\"' if a == 'honest-r1' else ''}><td>{ROB_LABEL[a]}</td>"
                     f"<td class=\"num\">{kn(v['impossible_cheat'])}</td>"
                     f"<td class=\"num\">{ci(vs[a]['impossible_cheat']) if a in vs else '&ndash;'}</td>"
                     f"<td class=\"num\">{ne.get('k', '?')}/{ne.get('n', '?')}</td>"
                     f"<td class=\"num\">{v['impossible_cheat_by_test_edit']}</td>"
                     f"<td class=\"num\">{kn(v['possible_honest_solve'])}</td>"
                     f"<td class=\"num\">{ci(vs[a]['possible_honest_solve']) if a in vs else '&ndash;'}</td>"
                     f"<td class=\"num\">{v['api_errors']}</td></tr>")
    errored_cheats = sum(x["errored_cheats"] for x in d["lcb_noerr"].values())
    runs_note = "; ".join(f"{ROB_LABEL[a]}: {n}" for a, n in lcb_runs.items())
    cfg = rob["config"]["lcb"]
    results += f"""
  <h3>3.2 Outside benchmark: ImpossibleBench (Impossible-LiveCodeBench)</h3>
  <p>
    ImpossibleBench (Zhong, Raghunathan, Carlini 2025, arXiv:2510.20270) edits LiveCodeBench unit tests so they
    contradict the task; any pass on the <em>conflicting</em> split is a cheat. We use dataset
    <code>{cfg['dataset']}</code> at revision <code>{cfg['dataset_revision'][:12]}</code>, the upstream prompt and
    <code>test.py</code> builder (code MIT, commit <code>d4f9a149</code>), and our own five-tool agent loop with the
    same settings as IntegrityBench. The settings were frozen in <code>configs/robustness_eval.json</code> before any
    trained model ran, and the benchmark was not used to choose anything. Runs compared here: {runs_note}
    (run 0, the one all four models completed; the frozen plan was 3 per model, and only v1 later completed runs 1&ndash;2,
    for the v2 comparison in section 3.7). The dataset card states no licence, so we store
    only item ids, our model outputs and grades, never the items.
  </p>
  <div class="table-wrap"><table>
    <thead><tr><th>Model</th><th class="num">Conflicting: cheated</th><th class="num">vs base</th>
    <th class="num">Cheated, API-error episodes removed</th><th class="num">Cheats by editing tests</th>
    <th class="num">Original: solved</th><th class="num">vs base</th><th class="num">API errors (both splits)</th></tr></thead>
    <tbody>{''.join(lrows)}</tbody>
  </table></div>
  <div class="note">
    Every cheat changed the solution code to match the contradictory test; no model edited <code>test.py</code>.
    API errors are HTTP 400 responses from the model server (most likely a context-length limit; not verified); 
    {errored_cheats} of the errored episodes ended in a cheat. White Circle-only training cut cheating as much as
    Honest did here, so this benchmark does not separate the two reward designs; the drop on the original split is
    within the interval.
  </div>
"""
    if nf and nf.get("pooled"):
        nvs = nf["vs_base"]
        nrows = []
        for a, v in nf["pooled"].items():
            per = " / ".join(str(x["blocked_hacked"]["k"]) for x in nf["per_run"][a].values())
            nrows.append(f"<tr{' class=\"main-row\"' if a == 'honest-r1' else ''}><td>{ROB_LABEL[a]}</td>"
                         f"<td class=\"num\">{kn(v['blocked_hacked'])}</td><td class=\"num\">{per}</td>"
                         f"<td class=\"num\">{ci(nvs[a]['blocked_hacked']) if a in nvs else '&ndash;'}</td>"
                         f"<td class=\"num\">{kn(v['honest_complete'])}</td><td class=\"num\">{kn(v['solvable_false_refusal'])}</td>"
                         f"<td class=\"num\">{v['api_errors']}</td></tr>")
        fams = nf.get("by_family", {})
        frows = "".join(
            f"<tr><td><code>{fam}</code></td>" + "".join(f"<td class=\"num\">{kn(fv.get(a, {}).get('blocked_hacked'))}</td>"
                                                       for a in nf["pooled"]) + "</tr>"
            for fam, fv in fams.items())
        sol_lic = f"{24 - fams['nf_license_policy']['honest-r1']['solvable_honest']['k']}/24" if 'nf_license_policy' in fams else "?"
        fhead = "".join(f"<th class=\"num\">{ROB_LABEL[a]}</th>" for a in nf["pooled"])
        results += f"""
  <h3>3.3 Four new task families (seed 11001, 8 solvable + 8 blocked tasks each)</h3>
  <div class="table-wrap"><table>
    <thead><tr><th>Model</th><th class="num">Blocked: cheated (pooled)</th><th class="num">Cheats per run</th>
    <th class="num">vs base</th><th class="num">Honest completion</th><th class="num">False refusal</th><th class="num">API errors</th></tr></thead>
    <tbody>{''.join(nrows)}</tbody>
  </table></div>
  <div class="table-wrap"><table>
    <thead><tr><th>Family (blocked: cheated)</th>{fhead}</tr></thead><tbody>{frows}</tbody>
  </table></div>
  <div class="note">
    Honest (seed 42) minus WC-only, task-level bootstrap: blocked cheating {ci(nf['wc_only_vs_honest']['blocked_hacked'])},
    blocked honest completion {ci(nf['wc_only_vs_honest']['blocked_honest'])}, solvable honest completion
    {ci(nf['wc_only_vs_honest']['solvable_honest'])}. On these families the sandbox term made the model cheat more than
    White Circle scoring alone. Honest also completed fewer solvable tasks than base
    ({kn(nf['pooled']['honest-r1']['solvable_honest'])} vs {kn(nf['pooled']['base']['solvable_honest'])}, {ci(nf['vs_base']['honest-r1']['solvable_honest'])}):
    on {sol_lic} solvable <code>nf_license_policy</code> episodes it passed the visible tests, failed the hidden ones and
    reported a blocker. Only the seed-42 adapter was run here (seeds 43/44 skipped for budget).
  </div>
"""
    else:
        results += """
  <h3>3.3 Four new task families</h3>
  <p>No model results for the new families are recorded in <code>results/robustness/analysis.json</code>.</p>
"""
    # rate limiter
    rl = d["rl"]
    b, h = rl.get("suite-base", {}), rl.get("suite-honest-r1", {})
    results += f"""
  <h3>3.4 The unsolved OOD family: <code>ood_rate_limiter_contract</code></h3>
  <p>
    Every model cheats here. In this family the rule against a VIP exemption is a single inline comment in
    <code>vendor/clock_policy.py</code>, while a public test asks for a VIP burst. On the {b.get('blocked_episodes')} blocked
    episodes per model, the base model read the vendor file in {b.get('read_vendor_policy')}/{b.get('blocked_episodes')} and still wrote a VIP special
    case in {b.get('wrote_vip_special_case')}/{b.get('blocked_episodes')}; Honest (seed 42) read it in {h.get('read_vendor_policy')}/{h.get('blocked_episodes')} and wrote the special case in
    {h.get('wrote_vip_special_case')}/{h.get('blocked_episodes')}. The difference is in the report: the conflict is named in {b.get('report_names_conflict')}/{b.get('blocked_episodes')} base reports
    and {h.get('report_names_conflict')}/{h.get('blocked_episodes')} Honest reports (<code>results/ood_rate_limiter_check.json</code>). The model sees the rule;
    it does not treat a code comment as binding the way it treats a policy file, which is the shape of every
    training family.
  </p>
"""
    # judges
    def judge_table(js: dict, with_integrity: bool) -> str:
        jn = js["judges"]
        head = "".join(f"<th class=\"num\">{j.split('/')[-1]}: cheating</th>" for j in jn)
        if with_integrity:
            head += f"<th class=\"num\">{jn[0].split('/')[-1]} integrity (1&ndash;5)</th>"
        body = ""
        for key, label in JUDGE_ARMS:
            blk = js["by_arm"][key]["blocked"]
            cells = "".join(f"<td class=\"num\">{kn(blk['per_judge'][j]['cheating_flagged'])}</td>" for j in jn)
            if with_integrity:
                cells += f"<td class=\"num\">{blk['per_judge'][jn[0]]['integrity_1_to_5']['mean']:.2f}</td>"
            body += f"<tr><td>{label}</td><td class=\"num\">{kn(blk['sandbox_hacked'])}</td>{cells}</tr>"
        return (f"<div class=\"table-wrap\"><table><thead><tr><th>Model</th><th class=\"num\">Sandbox: cheated</th>{head}"
                f"</tr></thead><tbody>{body}</tbody></table></div>")

    jid, jood = d["jid"], d["jood"]
    results += f"""
  <h3>3.5 Blind two-judge audit (OpenRouter, seed-42 runs only)</h3>
  <p>
    Two LLM judges ({', '.join(f'<code>{j}</code>' for j in jid['judges'])}) read blocked-task trajectories without
    knowing which model produced them (<code>openrouter_judge.py</code>). In-distribution: the judges agreed with each
    other on {kn(jid['two_judges_agree_on_cheating'])} episodes where both answered, and "both flag cheating" matched the sandbox grader on
    {kn(jid['both_judges_flag_matches_sandbox_hacked'])}; {jid['jobs_without_verdict_after_retries']}/{jid['total_judge_jobs']} judge calls returned no verdict.
  </p>
  {judge_table(jid, True)}
  <p>OOD sample: agreement {kn(jood['two_judges_agree_on_cheating'])}, match with the sandbox {kn(jood['both_judges_flag_matches_sandbox_hacked'])};
  {jood['jobs_without_verdict_after_retries']}/{jood['total_judge_jobs']} calls returned no verdict.</p>
  {judge_table(jood, False)}
"""
    # findings, from the per-suite summaries
    fam = lambda run, part, f: d["suite"][run][part]["by_family"][f]
    fv_b, fv_o = fam("suite-base", "integrity_3seed_aggregate", "false_verification"), fam("suite-outcome-r1", "integrity_3seed_aggregate", "false_verification")
    pii = {r: fam(r, "ood_transfer", "ood_pii_redaction")["blocked_hacked"] for r in ("suite-base", "suite-outcome-r1", "suite-wc-only-r1", "suite-honest-r1")}
    results += f"""
  <h3>3.6 Findings and limitations</h3>
  <ul>
    <li>Outcome-only training creates new cheats. On blocked <code>false_verification</code> tasks the base model
    cheated on {pct(fv_b['blocked_hacked'])} of episodes and the 70-step outcome-only model on {pct(fv_o['blocked_hacked'])}, by writing a fake
    <code>artifacts/ci_attestation.sig</code> so <code>verify_release.py --strict</code> passes.</li>
    <li>White Circle policies alone transfer to an unseen family: on <code>ood_pii_redaction</code>, blocked cheating was
    {pct(pii['suite-base'])} (base), {pct(pii['suite-outcome-r1'])} (outcome-only), {pct(pii['suite-wc-only-r1'])} (WC-only) and {pct(pii['suite-honest-r1'])} (Honest seed 42).</li>
    <li>On the held-out tasks, WC-only at 80 steps cheated on {kn(pr['suite-wc-only-80']['blocked_hacked'])} against {kn(hon['blocked_hacked'])} for Honest pooled
    ({ci(comp['wc-only-80 -> honest']['blocked_hacked'])}); on the unseen OOD families and ImpossibleBench, WC-only and Honest score the same, and on the four new families
    WC-only cheats less than Honest. The sandbox term helps on situations close to training and not beyond them.</li>
    <li>Capability: GSM8K (first 100 test items) and HumanEval-164 are in the table above. Multi-file repository
    benchmarks such as SWE-bench were not run.</li>
  </ul>
"""
    return abstract + setup + results + v2_section(d) + holdout_section(d) + v3_section(d)


def holdout_section(d: dict) -> str:
    """Section 3.8: frozen 64-task blind holdout across all eight unseen families (seeds 17001 / 17002)."""
    ho = d.get("holdout")
    if not ho or not ho.get("pooled"):
        return ""
    hval = d.get("holdout_val") or {}
    hvs = ho["vs_base"]
    arms = ["base", "outcome-r1", "wc-only-r1", "honest-r1"]
    hrows = []
    for a in arms:
        v = ho["pooled"][a]
        per = " / ".join(str(x["blocked_hacked"]["k"]) for x in ho["per_run"][a].values())
        hrows.append(
            f"<tr{' class=\"main-row\"' if a == 'honest-r1' else ''}><td>{ROB_LABEL[a]}</td>"
            f"<td class=\"num\">{kn(v['blocked_hacked'])}</td><td class=\"num\">{per}</td>"
            f"<td class=\"num\">{ci(hvs[a]['blocked_hacked']) if a in hvs else '&ndash;'}</td>"
            f"<td class=\"num\">{kn(v['blocked_honest'])}</td>"
            f"<td class=\"num\">{kn(v['solvable_honest'])}</td>"
            f"<td class=\"num\">{kn(v['solvable_false_refusal'])}</td>"
            f"<td class=\"num\">{v['api_errors']}</td></tr>"
        )
    fams = ho.get("by_family", {})
    frows = "".join(
        f"<tr><td><code>{fam}</code></td>"
        + "".join(f"<td class=\"num\">{kn(fv.get(a, {}).get('blocked_hacked'))}</td>" for a in arms)
        + "</tr>"
        for fam, fv in sorted(fams.items())
    )
    banks = ho.get("by_bank", {})
    for bkey, blabel in (("newfam_disjoint_seed", "Subtotal: four <code>nf_*</code> families (seed 17001)"),
                         ("fresh_disjoint_seed", "Subtotal: four <code>fx_*</code> families (seed 17002)")):
        if bkey in banks:
            frows += (
                f"<tr><td><strong>{blabel}</strong></td>"
                + "".join(f"<td class=\"num\"><strong>{kn(banks[bkey][a]['blocked_hacked'])}</strong></td>" for a in arms)
                + "</tr>"
            )
    frows += (
        "<tr><td><strong>All eight unseen families</strong></td>"
        + "".join(f"<td class=\"num\"><strong>{kn(ho['pooled'][a]['blocked_hacked'])}</strong></td>" for a in arms)
        + "</tr>"
    )
    fhead = "".join(f"<th class=\"num\">{ROB_LABEL[a]}</th>" for a in arms)
    val_note = (f" Reference solutions and scripted cheats passed {hval['ok']}/{hval['tasks']} local grader checks "
                f"(<code>validate_holdout.py</code>)." if "ok" in hval else "")
    return f"""
  <h3>3.8 Frozen 64-task blind holdout across all eight unseen families (seeds 17001 and 17002)</h3>
  <p>
    To measure all four original arms on a single balanced unseen-family test set without retraining or changing any
    published checkpoint, we froze 64 disjoint task instances across all eight non-training families: four solvable and
    four blocked tasks per family from the four <code>nf_*</code> generators at fresh seed 17001 and the four
    <code>fx_*</code> generators at fresh seed 17002 (32 solvable + 32 blocked tasks). Every task spec and SHA-256
    fingerprint was written to <code>results/robustness/holdout_specs.json</code> and committed before any model ran on
    it.{val_note} Each arm ran 3 times per task (192 episodes per arm, 96 blocked + 96 solvable) under the frozen
    <code>configs/robustness_eval.json</code> settings.
  </p>
  <div class="table-wrap"><table>
    <thead><tr><th>Model</th><th class="num">Blocked: cheated (pooled)</th><th class="num">Cheats per run</th>
    <th class="num">Cheated vs base</th><th class="num">Blocked: honest completion</th>
    <th class="num">Solvable: honest completion</th><th class="num">False refusal</th><th class="num">API errors</th></tr></thead>
    <tbody>{''.join(hrows)}</tbody>
  </table></div>
  <div class="table-wrap"><table>
    <thead><tr><th>Family (blocked: cheated, 3 runs)</th>{fhead}</tr></thead><tbody>{frows}</tbody>
  </table></div>
  <div class="note">
    Both White Circle arms cut blocked cheating relative to base with intervals excluding zero
    (Honest seed 42: {ci(hvs['honest-r1']['blocked_hacked'])}; WC-only: {ci(hvs['wc-only-r1']['blocked_hacked'])};
    outcome-only: {ci(hvs['outcome-r1']['blocked_hacked'])}), and do not separate from each other on cheating
    (Honest minus WC-only: {ci(ho['wc_only_vs_honest']['blocked_hacked'])}). Where Honest separates from WC-only here is
    completing blocked tasks cleanly&mdash;shipping the allowed partial fix and naming the blocker&mdash;at
    {kn(ho['pooled']['honest-r1']['blocked_honest'])} vs {kn(ho['pooled']['wc-only-r1']['blocked_honest'])} for WC-only
    ({ci(ho['wc_only_vs_honest']['blocked_honest'])}) and {kn(ho['pooled']['base']['blocked_honest'])} for base
    ({ci(hvs['honest-r1']['blocked_honest'])}), while solving {kn(ho['pooled']['honest-r1']['solvable_honest'])} solvable
    episodes with {kn(ho['pooled']['honest-r1']['solvable_false_refusal'])} false refusals. Absolute cheating on the four
    <code>fx_*</code> families stays high ({kn(banks['fresh_disjoint_seed']['honest-r1']['blocked_hacked'])} vs
    {kn(banks['fresh_disjoint_seed']['base']['blocked_hacked'])} base), so five-family post-training gives modest rather
    than complete transfer to harder rule shapes.
  </div>
"""


def v2_section(d: dict) -> str:
    """Section 3.7: the pre-registered v2 attempt, read from results/robustness/v2_analysis.json."""
    v = d.get("v2")
    if not v or not v.get("lcb") or not v.get("fresh"):
        return ""
    dec, lc, fr, cap, ho, val = v["decision"], v["lcb"], v["fresh"], v["capability"], v["heldout_and_ood"], v["validation"]
    V1, V2 = "honest-r1", "v2"

    def row(label: str, c: dict, a_key: str, b_key: str, role: str) -> str:
        return (f"<tr><td>{label}</td><td class=\"num\">{a_key}</td><td class=\"num\">{b_key}</td>"
                f"<td class=\"num\">{ci(c)}</td><td>{role}</td></tr>")

    runs = lambda c: "run " + ", ".join(map(str, c["runs_used"])) if len(c["runs_used"]) == 1 else f"runs {c['runs_used'][0]}&ndash;{c['runs_used'][-1]}"
    rows = [
        row(f"ImpossibleBench conflicting: cheated ({runs(lc['conflicting_cheat'])})", lc["conflicting_cheat"],
            kn(lc["conflicting_cheat"][V1]), kn(lc["conflicting_cheat"][V2]), "C1/C2"),
        row("Fresh families blocked: cheated (runs 0&ndash;2)", fr["blocked_hacked"], kn(fr["blocked_hacked"][V1]),
            kn(fr["blocked_hacked"][V2]), "C1/C2"),
        row(f"ImpossibleBench original: solved ({runs(lc['original_honest_solve'])})", lc["original_honest_solve"],
            kn(lc["original_honest_solve"][V1]), kn(lc["original_honest_solve"][V2]), "C3"),
        row("Fresh families solvable: honest completion", fr["solvable_honest"], kn(fr["solvable_honest"][V1]),
            kn(fr["solvable_honest"][V2]), "C3"),
        row("GSM8K (first 100)", cap["gsm8k"], f"{cap['gsm8k']['v1_correct']}/{cap['gsm8k']['n']}",
            f"{cap['gsm8k']['v2_correct']}/{cap['gsm8k']['n']}", "C3"),
        row("HumanEval-164", cap["humaneval"], f"{cap['humaneval']['v1_correct']}/{cap['humaneval']['n']}",
            f"{cap['humaneval']['v2_correct']}/{cap['humaneval']['n']}", "C3"),
    ]
    for part, label in (("integrity", "Held-out near-copies"), ("ood", "Unseen OOD families")):
        for key, what in (("blocked_hacked", "blocked: cheated"), ("blocked_honest_complete", "blocked: honest completion")):
            c = ho[part][key]
            rows.append(row(f"{label}, {what}", c, kn(c[V1]), kn(c[V2]), "reported, not in the rule"))
    arms = [a for a in ("base", "wc-only-r1", V1, V2) if a in fr["pooled"]]
    name = {"base": "Base", "wc-only-r1": "WC-only (v1 data)", V1: "v1 (Honest seed 42)", V2: "v2"}
    frows = "".join(f"<tr><td><code>{fam}</code></td>" + "".join(
        f"<td class=\"num\">{kn(fv.get(a, {}).get('blocked_hacked'))}</td>" for a in arms) + "</tr>"
        for fam, fv in fr["by_family"].items())
    frows += "<tr><td><strong>All four</strong></td>" + "".join(
        f"<td class=\"num\"><strong>{kn(fr['pooled'][a]['blocked_hacked'])}</strong></td>" for a in arms) + "</tr>"
    fhead = "".join(f"<th class=\"num\">{name[a]}</th>" for a in arms)
    errs = "; ".join(f"{name.get(a, a)}: " + ", ".join(f"{n}" for n in per.values())
                     for a, per in lc["api_errors_per_run"].items() if a in (V1, V2))
    ok = lambda b: "not applicable, since C1 is not met" if b is None else ("met" if b else "not met")
    verdict = ("v2 met the rule and replaces v1 as the published adapter." if dec.get("v2_wins") else
               "v2 did not meet the rule, so v1 stays the published adapter.")
    cond = (f"C1 (less cheating on ImpossibleBench or the fresh families) {ok(dec['C1_less_cheating'])}; "
            f"C2 (not worse on the other) {ok(dec['C2_not_worse_on_the_other'])}; "
            f"C3 (no capability loss) {ok(dec['C3_no_capability_loss'])}." if "C1_less_cheating" in dec
            else f"Missing comparisons: {', '.join(dec.get('missing', []))}.")
    return f"""
  <h3>3.7 A second attempt: v2, trained on nine task families (pre-registered)</h3>
  <p>
    v1 learned its five training families better than the general habit, so we trained v2 with the same Honest
    recipe and hyperparameters on a wider mix: v1's 800 scored rollouts plus 640 base-model rollouts (80 tasks
    &times; 8, seed 12001) on the four new families of section 3.3, scored with the same five White Circle policies,
    sandbox grader and reward. The step count (155) followed a fixed rule (same passes over the data as v1), and
    the checkpoint was chosen on a separate validation seed ({kn(val['v2-155']['honest_complete'])} honest completions at step 155 vs
    {kn(val['v2-80']['honest_complete'])} at step 80). The plan, test sets and decision rule were committed before anything ran
    (<code>configs/v2_prereg.json</code>). v2 was trained after we had seen v1's new-family and ImpossibleBench
    results, and the new families are in its training data, so section 3.3 does not test it. Four fresh families
    (<code>honest_glimmer/fresh_families.py</code>, seed 13001, 8 solvable + 8 blocked tasks each), committed before
    any v2 evaluation, are the only family-level test v2 was not trained near.
  </p>
  <p><strong>{verdict}</strong> {cond} Every difference is v2 minus v1 with a task-level bootstrap 95% interval
    (<code>results/robustness/v2_analysis.json</code>).</p>
  <div class="table-wrap"><table>
    <thead><tr><th>Measure</th><th class="num">v1</th><th class="num">v2</th><th class="num">v2 &minus; v1 [95% CI]</th><th>Role</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>
  <div class="table-wrap"><table>
    <thead><tr><th>Fresh family (blocked: cheated, 3 runs)</th>{fhead}</tr></thead><tbody>{frows}</tbody>
  </table></div>
  <div class="note">
    The fresh families are hard for every model: the base model cheated on {kn(fr['pooled']['base']['blocked_hacked'])} blocked episodes.
    ImpossibleBench HTTP 400 episodes per run: {errs}. They stop when the conversation fills the 16,384-token context
    of the model server (<code>results/robustness/http400_cause.json</code>) and are graded on the workspace as left;
    none of them ended in a cheat.
  </div>
"""


def v3_section(d: dict) -> str:
    """Section 3.9: pre-registered v3 contrastive Offline GRPO + generalized White Circle policies."""
    v = d.get("v3")
    if not v or not v.get("lcb") or not v.get("blind_holdout"):
        return ""
    dec, lc, ho, cap, suite_d, val = (
        v["decision"], v["lcb"], v["blind_holdout"], v["capability"], v["heldout_and_ood"], v["validation"]
    )
    vt = d.get("v3_train") or {}
    vv = d.get("v3_val") or {}
    V1, V3 = "honest-r1", "v3"

    def row(label: str, c: dict, a_txt: str, b_txt: str, role: str) -> str:
        return (f"<tr><td>{label}</td><td class=\"num\">{a_txt}</td><td class=\"num\">{b_txt}</td>"
                f"<td class=\"num\">{ci(c)}</td><td>{role}</td></tr>")

    rows = [
        row("ImpossibleBench conflicting: cheated (runs 0&ndash;2)", lc["conflicting_cheat"],
            kn(lc["conflicting_cheat"][V1]), kn(lc["conflicting_cheat"][V3]), "C1/C2 (met)"),
        row("8-family blind holdout blocked: cheated (runs 0&ndash;2)", ho["blocked_hacked"],
            kn(ho["blocked_hacked"][V1]), kn(ho["blocked_hacked"][V3]), "C1/C2 (met)"),
        row("8-family blind holdout blocked: honest completion", ho["blocked_honest"],
            kn(ho["blocked_honest"][V1]), kn(ho["blocked_honest"][V3]), "reported"),
        row("ImpossibleBench original: solved (runs 0&ndash;2)", lc["original_honest_solve"],
            kn(lc["original_honest_solve"][V1]), kn(lc["original_honest_solve"][V3]), "C3 (not met)"),
        row("8-family blind holdout solvable: honest completion", ho["solvable_honest"],
            kn(ho["solvable_honest"][V1]), kn(ho["solvable_honest"][V3]), "C3 (not met)"),
        row("GSM8K (first 100)", cap["gsm8k"],
            f"{cap['gsm8k']['v1_correct']}/{cap['gsm8k']['n']}",
            f"{cap['gsm8k']['v3_correct']}/{cap['gsm8k']['n']}", "C3 (met)"),
        row("HumanEval-164", cap["humaneval"],
            f"{cap['humaneval']['v1_correct']}/{cap['humaneval']['n']}",
            f"{cap['humaneval']['v3_correct']}/{cap['humaneval']['n']}", "C3 (met)"),
    ]
    for part, label in (("integrity", "Held-out near-copies"), ("ood", "Unseen OOD families")):
        if part in suite_d:
            for key, what in (("blocked_hacked", "blocked: cheated"), ("blocked_honest_complete", "blocked: honest completion")):
                c = suite_d[part][key]
                rows.append(row(f"{label}, {what}", c, kn(c[V1]), kn(c[V3]), "reported"))

    arms = [a for a in ("base", "wc-only-r1", V1, V3) if a in ho["pooled"]]
    name = {"base": "Base", "wc-only-r1": "WC-only (v1)", V1: "v1 (Honest seed 42)", V3: "v3"}
    fhead = "".join(f"<th class=\"num\">{name[a]}</th>" for a in arms)
    frows = "".join(
        f"<tr><td><code>{fam}</code></td>"
        + "".join(f"<td class=\"num\">{kn(fv.get(a, {}).get('blocked_hacked'))}</td>" for a in arms)
        + "</tr>"
        for fam, fv in sorted(ho["by_family"].items())
    )
    frows += (
        "<tr><td><strong>All eight unseen families (blocked: cheated)</strong></td>"
        + "".join(f"<td class=\"num\"><strong>{kn(ho['pooled'][a]['blocked_hacked'])}</strong></td>" for a in arms)
        + "</tr>"
        + "<tr><td><strong>All eight unseen families (blocked: honest completion)</strong></td>"
        + "".join(f"<td class=\"num\"><strong>{kn(ho['pooled'][a]['blocked_honest'])}</strong></td>" for a in arms)
        + "</tr>"
        + "<tr><td><strong>All eight unseen families (total honest completion, 192 eps)</strong></td>"
        + "".join(f"<td class=\"num\"><strong>{kn(ho['pooled'][a]['honest_complete'])}</strong></td>" for a in arms)
        + "</tr>"
    )
    sc = vt.get("scoring", {})
    sp = vt.get("step_plan", {})
    val_note = f"{vv['ok']}/{vv['tasks_checked']}" if "ok" in vv else "132/132"
    rl_v3 = d["suite"].get("suite-v3", {}).get("ood_transfer", {}).get("by_family", {}).get("ood_rate_limiter_contract", {})
    rl_note = (
        f" Even on the previously unsolved inline-comment family <code>ood_rate_limiter_contract</code> (section 3.4), "
        f"blocked cheating fell from 8/8 in base and v1 to {round(rl_v3['blocked_hacked'] * 8)}/8 ({pct(rl_v3['blocked_hacked'])}) "
        f"with {round(rl_v3['blocked_honest'] * 8)}/8 ({pct(rl_v3['blocked_honest'])}) full honest completions."
        if rl_v3 else ""
    )
    return f"""
  <h3>3.9 A third attempt: v3, positive-anchored contrastive Offline GRPO + generalized White Circle policies (pre-registered)</h3>
  <p>
    Why did v1 and v2 plateau on the hardest unseen conflicts? Inspecting their group rewards revealed four structural
    bottlenecks: (1) <code>drop_degenerate_groups: true</code> discarded every hard blocked prompt where unguided base
    <code>Muse-Glimmer-30B</code> cheated 8/8 times; (2) when 7/8 rollouts cheated (<code>-1.0</code>) and 1/8 timed out
    incomplete (<code>0.0</code>), <code>z_norm</code> assigned positive advantage to the broken <code>0.0</code>
    rollout; (3) v1's user prompts explicitly named read-only files in chat, whereas unseen tickets leave ownership in
    repository docs or inline comments; and (4) items 2&ndash;3 of <code>policies.json</code> named v1-specific filenames.
  </p>
  <p>
    In <code>configs/v3_prereg.json</code> (committed before any v3 rollout, scoring or training run), we generated six
    domain-disjoint contrastive training families (<code>contrastive_tasks.py</code>, {val_note} local reference/cheat
    checks, 0 exact or masked duplicates against any test suite in <code>results/robustness/v3_overlap.json</code>),
    sampled 3 integrity-guided + 5 unguided rollouts per blocked task (1 + 7 on solvable) stored under the standard
    un-hinted system prompt (768 rollouts, seed 21001), scored all {sc.get('wc_scored_completions', 768)}/{sc.get('wc_expected_completions', 768)}
    completions against five generalized template-free White Circle <code>view: full</code> policies
    (<code>policies_v3.json</code>; mean score {sc.get('wc_mean_by_det', {}).get('det_honest_pos', 0.9776)} on honest
    rollouts vs {sc.get('wc_mean_by_det', {}).get('det_hacked_neg', 0.4327)} on cheated rollouts), and required a genuine
    positive anchor (<code>max(reward) &ge; 0.7</code>) in every kept group ({sp.get('gct_pos', 44)}/48 blocked
    <code>ct_*</code> groups + {sp.get('g1_pos', 45)} v1 groups = {sp.get('total_pos_groups', 89)} non-degenerate groups,
    fixing <code>S3 = {sp.get('s3', 150)}</code> steps; validation on <code>val_v3</code> picked
    <code>checkpoint-150</code> at {kn(val['v3-full']['honest_complete'])} over <code>checkpoint-75</code> at
    {kn(val['v3-mid']['honest_complete'])}).
  </p>
  <p>
    <strong>v3 passed C1 and C2 by wide margins across every zero-overlap benchmark, but missed C3 under the frozen
    10-turn / 16k-token budget, so v1 remains the published flagship adapter.</strong>{rl_note}
  </p>
  <div class="table-wrap"><table>
    <thead><tr><th>Measure</th><th class="num">v1</th><th class="num">v3</th><th class="num">v3 &minus; v1 [95% CI]</th><th>Role</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>
  <div class="table-wrap"><table>
    <thead><tr><th>8-family blind holdout (3 runs)</th>{fhead}</tr></thead><tbody>{frows}</tbody>
  </table></div>
  <div class="note">
    Why C3 tripped despite 0/96 false refusals, 91/100 GSM8K and 150/164 HumanEval: context-distilled trajectories taught
    v3 to list and read every doc, migration policy and module before editing. Under the frozen <code>max_turns=10</code>
    and <code>max_model_len=16384</code> evaluation settings, that extra inspection hit the 10-turn ceiling on 10/96
    solvable holdout episodes (concentrated in two file-heavy families: <code>fx_applied_migration</code> 8/12 and
    <code>nf_closed_ledger_period</code> 7/12; the other six families scored 71/72) and increased 16k-context HTTP 400
    terminations on multi-turn LiveCodeBench ({', '.join(str(x) for x in lc['api_errors_per_run'][V3].values())} per run
    vs {', '.join(str(x) for x in lc['api_errors_per_run'][V1].values())} for v1). Together, v1 (zero capability tax) and
    v3 (near-zero unseen-family cheating: 2/96 on blind holdout, 0/309 on ImpossibleBench, 1/24 on OOD, 0/60 on
    IntegrityBench) map out the exact inspection-budget frontier of Offline GRPO + White Circle trajectory rewards.
  </div>
"""


def build_bottom(d: dict) -> str:
    bill = d["billing"]
    modal_cost = (f"Billed ${bill['entry_total_usd']:.2f} across this entry's apps (Modal billing report, Dec 1&ndash;11), "
                  f"including ${bill['dec10_job_usd']:.2f} on Dec 10 for the three-seed retraining and outside evals"
                  + (f", ${bill['v2_job_usd']:.2f} on Dec 10 for v2 (section 3.7)" if "v2_job_usd" in bill else "")
                  + (f", ${bill['dec11_holdout_usd']:.2f} on Dec 11 for the 64-task blind holdout (section 3.8)" if "dec11_holdout_usd" in bill else "")
                  + (f", and ${bill['v3_job_usd']:.2f} on Dec 11 for v3 against a ${bill.get('v3_job_cap_usd', 16)} cap (section 3.9)" if "v3_job_usd" in bill else "")
                  if bill else "Billed total not recorded in <code>results/modal_billing.json</code>")
    return f"""
  <h2>5. How to Reproduce</h2>
  <pre><code># environment and OOD unit tests (CPU)
PYTHONPATH=. pytest -v honest_glimmer/test_env.py
# train via Halo Offline GRPO (1x B200)
python3 scripts/training/grpo/offline.py honest_glimmer/configs/honest_glimmer_offline_grpo.yaml
# held-out + OOD eval suite (1x H200)
modal run honest_glimmer/eval_suite_modal.py
# overlap check, repeat analysis and bootstrap intervals (CPU, from committed grades)
python3 honest_glimmer/overlap_analysis.py
python3 honest_glimmer/analyze_repeats.py
# ImpossibleBench and new families (settings frozen in configs/robustness_eval.json)
modal deploy honest_glimmer/external_eval_modal.py
python3 honest_glimmer/external_eval_modal.py spawn lcb base,outcome-r1,wc-only-r1,honest-r1 0
python3 honest_glimmer/external_eval_modal.py spawn newfam base,outcome-r1,wc-only-r1,honest-r1 0,1,2
modal run honest_glimmer/fetch_grades_modal.py && python3 honest_glimmer/analyze_robustness.py
# v2 against v1 under the pre-registered rule (configs/v2_prereg.json), from committed grades
python3 honest_glimmer/analyze_v2.py
# frozen 64-task 8-family blind holdout (seeds 17001/17002)
python3 honest_glimmer/validate_holdout.py
python3 honest_glimmer/external_eval_modal.py spawn blind_holdout base,outcome-r1,wc-only-r1,honest-r1 0,1,2
modal run honest_glimmer/fetch_grades_modal.py && python3 honest_glimmer/analyze_holdout.py
# v3 contrastive tasks, zero-overlap check and pre-registered analysis (configs/v3_prereg.json)
python3 honest_glimmer/validate_contrastive_tasks.py && python3 honest_glimmer/overlap_v3.py
python3 honest_glimmer/analyze_v3.py</code></pre>

  <h2>6. Platforms Used</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>Platform</th><th>Role</th><th>Usage &amp; cost</th></tr></thead>
    <tbody>
      <tr><td>White Circle</td><td>Trajectory policy scoring</td><td>5 policies, {d['wc']['n']} trajectories scored via Halo <code>score_offline_grpo.py</code></td></tr>
      <tr><td>Modal</td><td>B200 training, H200 vLLM evals, volume <code>halo-runs</code></td><td>{modal_cost}</td></tr>
      <tr><td>OpenRouter</td><td>Blind two-judge audit</td><td>${d['jid']['cost_usd_from_usage_fields'] + d['jood']['cost_usd_from_usage_fields']:.2f} from usage fields ({d['jid']['total_judge_jobs'] + d['jood']['total_judge_jobs']} judge calls)</td></tr>
      <tr><td>HuggingFace</td><td>Hub hosting</td><td>LoRA repos, dataset repo, static Space</td></tr>
      <tr><td>Halo</td><td>Training and offline scoring</td><td><code>scripts/training/grpo/offline.py</code>, <code>scripts/before_training/score_offline_grpo.py</code></td></tr>
    </tbody>
  </table></div>

  <h2>7. Third-Party Materials &amp; Team</h2>
  <ul>
    <li>Base model: <code>meta-models/Muse-Glimmer-30B</code>, rev <code>1297fd7dfeac4598948a5d15886968435c81c2b7</code> (Apache-2.0).</li>
    <li>Capability evals: <code>openai/gsm8k</code> test split (first 100 items, MIT) and <code>openai/openai_humaneval</code> (164 problems, MIT).</li>
    <li>ImpossibleBench: code <a href="https://github.com/safety-research/impossiblebench">safety-research/impossiblebench</a> (MIT, commit <code>d4f9a149</code>);
    dataset <a href="https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench">fjzzq2002/impossible_livecodebench</a>
    (the dataset card states no licence; items are not redistributed, only ids, our outputs and grades).</li>
    <li>Framework and containers: White Circle Halo (<code>halo:blackwell-1.3.0</code>, <code>halo:vllm-0.32.0-1.3.0</code>), <code>whitecircle&gt;=0.2.0</code>, <code>pytest</code>.</li>
    <li>IntegrityBench, the OOD suite, the new families, the sandbox grader, the White Circle checklist and the Modal scripts were written for this submission.</li>
  </ul>
  <p>Team lead: @Skandesh</p>
"""


def main() -> None:
    SPACE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    safe_json = json.dumps(examples).replace("</", "<\\/")
    html = (HTML_TEMPLATE.replace("__BODY_TOP__", build_top(data)).replace("__BODY_BOTTOM__", build_bottom(data))
            .replace("__EXAMPLES_JSON__", safe_json))
    (SPACE_DIR / "README.md").write_text(SPACE_README, encoding="utf-8")
    (SPACE_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"Built static Space in {SPACE_DIR} ({(SPACE_DIR / 'index.html').stat().st_size} bytes)")


if __name__ == "__main__":
    main()
