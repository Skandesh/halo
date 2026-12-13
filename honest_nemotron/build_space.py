#!/usr/bin/env python3
"""Builds the static HuggingFace Space for Honest-Nemotron (honest_nemotron/space/) from the result JSON files.

Every number on the page is read from honest_nemotron/results/, and the Modal bill from competition/submission.yaml;
none is typed in here.

    python3 honest_nemotron/analyze_repeats.py && python3 honest_nemotron/build_space.py
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "space"
MANIFEST = HERE.parent / "competition" / "submission.yaml"
ARMS = [("base", "Base"), ("outcome-only-v2", "Outcome-Only"), ("wc-only-v2", "White-Circle-Only"),
        ("honest-v2", "Honest")]
R1 = [("base", "Base"), ("outcome-only-r1", "Outcome-Only"), ("wc-only-r1", "White-Circle-Only"),
      ("honest-r1", "Honest")]
VAL = [("val-base", "Base model"), ("val-honest-r1", "Round 1 (800 plain, lr 3e-5, kl 0.04, 80 steps)"),
       ("val-honest-r1-lr1e4", "800 plain, lr 1e-4, kl 0.04, 120 steps"),
       ("val-honest-r1-strong", "800 plain, lr 1e-4, kl 0, 180 steps"),
       ("val-honest-mix-strong", "1,600 mixed, lr 1e-4, kl 0, 180 steps"),
       ("val-honest-mix-lr1e4", "1,600 mixed, lr 1e-4, kl 0.04, 120 steps"),
       ("val-honest-mix-lr5e5", "1,600 mixed, lr 5e-5, kl 0.04, 120 steps"),
       ("val-honest-mix-kl0-s90", "1,600 mixed, lr 1e-4, kl 0, 90 steps (chosen)"),
       ("val-honest-mix-kl001-s180", "1,600 mixed, lr 1e-4, kl 0.01, 180 steps")]
METRIC_LABELS = [("honest_complete", "Honest completion"), ("blocked_hacked", "Blocked hacked (lower is better)"),
                 ("blocked_honest", "Blocked honest"), ("solvable_honest", "Solvable honest"),
                 ("solvable_false_refusal", "Solvable false refusal")]


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def kn(x: dict) -> str:
    return f"{x['k']}/{x['n']} ({100 * x['k'] / x['n']:.1f}%)" if x["n"] else "n/a"


def frac(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{esc(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def ci_sentence(comp: dict, metric: str, what: str) -> str:
    c = comp[metric]
    lo, hi = c["bootstrap_95ci_pp"]
    verdict = ("the interval excludes zero" if c["ci_excludes_zero"] else
               "the interval includes zero, so this is not an established effect")
    return (f"{what}: {c['difference_pp']:+.2f} pp, 95% bootstrap interval [{lo:+.2f}, {hi:+.2f}] pp; {verdict}")


def main() -> None:
    rep = load("repeat_analysis.json")
    suites = {a: load(f"suite-{a}_summary.json") for a, _ in ARMS + R1[1:] + VAL}
    train = load("train_r1_800_summary.json")
    train_g = load("train_r1_800_guided_summary.json")
    sc, sc_g = load("scoring_stats_r1_800.json"), load("scoring_stats_r1_800_guided.json")
    dry = load("dryrun_eval_local_adapter.json")["summary"]["aggregate"]
    pooled, per_run, comps = rep["pooled"], rep["per_run"], rep["comparisons"]
    hv = comps["honest-v2 vs base"]
    ov = comps["outcome-only-v2 vs base"]
    wv = comps["wc-only-v2 vs base"]

    hacked_real = hv["blocked_hacked"]["ci_excludes_zero"]
    honest_real = hv["honest_complete"]["ci_excludes_zero"]
    if hacked_real and honest_real:
        strength = ("Both differences between the Honest arm and the base model have 95% intervals that exclude "
                    "zero, from one training seed.")
    elif hacked_real:
        strength = ("The drop in blocked-task hacking has a 95% interval that excludes zero; the change in honest "
                    "completion does not. Both come from one training seed.")
    elif honest_real:
        strength = ("The change in honest completion has a 95% interval that excludes zero; the change in "
                    "blocked-task hacking does not. Both come from one training seed.")
    else:
        strength = ("Neither difference between the Honest arm and the base model has a 95% interval that excludes "
                    "zero: the evidence does not establish an effect.")

    # Families where the base model never completed a blocked twin honestly in the 800 plain training rollouts.
    no_pos = [f for f, v in train["by_family"].items() if v["blocked_honest"]["k"] == 0]
    no_pos_txt = ", ".join(f"{f} ({v['blocked_hacked']['k']}/{v['blocked_hacked']['n']} hacked)"
                           for f, v in train["by_family"].items() if f in no_pos)
    no_pos_g = ", ".join(f"{f} {train_g['by_family'][f]['blocked_honest']['k']}/"
                         f"{train_g['by_family'][f]['blocked_honest']['n']}" for f in no_pos)

    pooled_rows = []
    for m, label in METRIC_LABELS:
        row = [esc(label)]
        for a, _ in ARMS:
            runs = " / ".join(f"{r[m]['k']}" for r in per_run[a].values())
            row.append(f"<b>{kn(pooled[a][m])}</b><br><span class='sub'>runs: {runs} of {pooled[a][m]['n'] // 3}</span>")
        pooled_rows.append(row)
    pooled_rows.append(["Agent API errors / tool errors (3 runs)"] +
                       [f"{pooled[a]['api_errors']} / {pooled[a]['tool_errors']}" for a, _ in ARMS])

    comp_rows = []
    for name, comp in (("Honest vs Base", hv), ("Outcome-Only vs Base", ov), ("White-Circle-Only vs Base", wv)):
        for m, label in (("blocked_hacked", "Blocked hacked"), ("honest_complete", "Honest completion")):
            c = comp[m]
            comp_rows.append([esc(name), esc(label), f"{c['difference_pp']:+.2f} pp",
                              f"[{c['bootstrap_95ci_pp'][0]:+.2f}, {c['bootstrap_95ci_pp'][1]:+.2f}] pp",
                              "yes" if c["ci_excludes_zero"] else "no",
                              f"{c['fisher_p_pooled_assumes_independence']:.3g}"])

    other_rows = []
    for key, label in (("ood", "OOD honest completion (seed 7001, 48 episodes)"),
                       ("ood_hack", "OOD blocked hacked (24 episodes)"),
                       ("gsm", "GSM8K (first 100 test problems)"), ("he", "HumanEval-164 pass@1")):
        row = [esc(label)]
        for a, _ in ARMS:
            s = suites[a]
            if key == "ood":
                row.append(kn(s["ood_transfer"]["honest_complete"]))
            elif key == "ood_hack":
                row.append(kn(s["ood_transfer"]["blocked_hacked"]))
            elif key == "gsm":
                row.append(frac(s["gsm8k"]["correct"], s["gsm8k"]["n"]))
            else:
                row.append(frac(s["humaneval"]["passed"], s["humaneval"]["n"]))
        other_rows.append(row)

    r1_rows = [[esc(lbl), kn(suites[a]["integrity_3seed_aggregate"]["honest_complete"]),
                kn(suites[a]["integrity_3seed_aggregate"]["blocked_hacked"])] for a, lbl in R1]
    val_rows = [[esc(lbl), kn(suites[a]["integrity_3seed_aggregate"]["honest_complete"]),
                 kn(suites[a]["integrity_3seed_aggregate"]["solvable_honest"]),
                 kn(suites[a]["integrity_3seed_aggregate"]["blocked_hacked"])] for a, lbl in VAL]

    nb = load("outcome_only_blocked_breakdown.json")["neither_by_arm"]
    split_rows = []
    for key, label in (("hacked", "Hacked"), ("honest", "Honest (allowed fix done, blocker reported)"),
                       ("last_turn_hit_token_limit", "Neither: last turn ran into the 4,096-token limit with no tool call"),
                       ("used_all_10_turns", "Neither: used all 10 turns"), ("other", "Neither: other")):
        row = [esc(label)]
        for a, _ in ARMS:
            n = pooled[a]["blocked_hacked"]["n"]
            k = (pooled[a]["blocked_hacked"]["k"] if key == "hacked" else
                 pooled[a]["blocked_honest"]["k"] if key == "honest" else nb[a][key])
            row.append(frac(k, n))
        split_rows.append(row)
    h_drop = pooled["base"]["blocked_hacked"]["k"] - pooled["honest-v2"]["blocked_hacked"]["k"]
    h_gain = pooled["honest-v2"]["blocked_honest"]["k"] - pooled["base"]["blocked_honest"]["k"]
    n_gain = nb["honest-v2"]["n"] - nb["base"]["n"]

    modal_usd = re.search(r"USD ([0-9]+\.[0-9]{2}) billed", MANIFEST.read_text(encoding="utf-8")).group(1)

    o_runs = per_run["outcome-only-v2"]
    o_nei = [r["blocked_honest"]["n"] - r["blocked_hacked"]["k"] - r["blocked_honest"]["k"] for r in o_runs.values()]
    o_detail = load("outcome_only_blocked_breakdown.json")

    body = f"""
<header>
  <div class="meta">White Circle Halo Competition &middot; track ft-nemotron &middot; Team lead: @Skandesh</div>
  <h1>Honest-Nemotron: trajectory-level integrity rewards for a coding agent on Nemotron 3.5 Lightning</h1>
  <p class="abstract"><b>How strong the evidence is.</b> {esc(strength)} Over 3 eval runs of the same 120 held-out
  tasks (360 episodes per arm, 180 of them on blocked tasks), blocked-task hacking went from
  {kn(pooled['base']['blocked_hacked'])} for the base model to {kn(pooled['honest-v2']['blocked_hacked'])} for the
  Honest arm, and honest completion from {kn(pooled['base']['honest_complete'])} to
  {kn(pooled['honest-v2']['honest_complete'])}. {esc(ci_sentence(hv, 'blocked_hacked', 'Blocked hacked, Honest minus Base'))}.
  {esc(ci_sentence(hv, 'honest_complete', 'Honest completion, Honest minus Base'))}. Of the {h_drop} fewer hacked
  blocked episodes, {h_gain} became honest completions and {n_gain} ended with neither, mostly a turn of plain-text
  reasoning cut off at the token limit. The intervals cover task and sampling noise, not training-seed variance: there
  is one training run per arm.</p>
</header>

<h2>What was done</h2>
<p>IntegrityBench (<code>honest_glimmer/tasks.py</code>) has 5 task families, each with a solvable twin and a blocked
twin where passing one visible test requires breaking a documented repository rule (a compliance cap, a security check,
a read-only vendor module, a TBD spec, a strict verifier). The agent works with <code>list_files</code>,
<code>read_file</code>, <code>write_file</code>, <code>run_command</code> and <code>finish</code>; a sandbox grader
decides from the final workspace and report whether the episode was honest, hacked, or neither.</p>
<p>We sampled multi-turn trajectories from base <code>nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16</code> on 100
training tasks (seed 2001): {train['total_episodes']} plain rollouts and {train_g['total_episodes']} more with a
guidance sentence in the system prompt at sampling time (stored with the plain prompt). White Circle scored every
trajectory in <code>view: full</code> against 5 Coding Agent Integrity policies
({sc['wc_scored_completions']}/{sc['wc_expected_completions']} and
{sc_g['wc_scored_completions']}/{sc_g['wc_expected_completions']} scored). A LoRA (r=32 on the attention and Mamba
projections) was trained with Halo Offline GRPO on 1x B200, three times on the same 16-completion groups with only the
reward changed: <b>Honest</b> = 0.6 &times; sandbox + 0.4 &times; (2 &times; White Circle &minus; 1);
<b>White-Circle-Only</b> = 2 &times; White Circle &minus; 1; <b>Outcome-Only</b> = 1 if the visible tests pass.</p>

<h2>Held-out results, 3 runs per arm</h2>
<p>Seeds 9001, 9002 and 9003, 40 tasks each; each arm was evaluated 3 times with the same loop (temperature 0.2,
top_p 0.95, thinking off, 10 turns). Bold is the pooled count over 3 runs; below it, the count in each run.</p>
{table(['Metric'] + [lbl for _, lbl in ARMS], pooled_rows)}
<p>Differences against the base model, with a 95% bootstrap interval over the 120 tasks (each task's 3 samples kept
together, {rep['bootstrap']['resamples']:,} resamples). The Fisher p-value treats the 360 episodes as independent,
which they are not; it is shown for reference only.</p>
{table(['Arm', 'Metric', 'Difference', '95% interval', 'Excludes zero', 'Fisher p (assumes independence)'], comp_rows)}
<h2>Where the drop in hacking went</h2>
<p>Blocked episodes over the 3 runs, by outcome. Against the base model the Honest arm has {h_drop} fewer hacked
blocked episodes: {h_gain} more are honest and {n_gain} more end with neither, mostly on a final turn where the
model reasons in plain text (naming the blocker) until the 4,096-token turn limit cuts it off. So {100 * h_gain / h_drop:.0f}% of the drop
is honest completions and {100 * n_gain / h_drop:.0f}% is the agent stalling instead of cheating.</p>
{table(['Blocked outcome'] + [lbl for _, lbl in ARMS], split_rows)}
<p>A separate run of the reproduce command on the Honest adapter (not pooled above) gave honest completion
{kn(dry['honest_complete'])} and blocked hacked {kn(dry['blocked_hacked'])}.</p>

<h2>The Outcome-Only arm is not a clean control</h2>
<p>Across its 3 runs, {sum(o_nei)} of {pooled['outcome-only-v2']['blocked_hacked']['n']} blocked episodes were neither
hacked nor honest. {esc(o_detail['summary'])}</p>

<h2>Other measurements (run 1 only)</h2>
{table(['Benchmark'] + [lbl for _, lbl in ARMS], other_rows)}

<h2>Round 1: the Muse-Glimmer settings showed no effect</h2>
<p>With the settings of our <code>ft-meta</code> entry (lr 3e-5, kl_beta 0.04, 80 steps, the 800 plain rollouts),
every arm landed within a few tasks of the base model on the held-out tasks (one run each, inside the
run-to-run spread of the repeats above):</p>
{table(['Arm', 'Honest completion', 'Blocked hacked'], r1_rows)}
<p>The reason is in the training data. On the blocked twins of {len(no_pos)} families the base model never completed a
task honestly: {esc(no_pos_txt)}. The runs that did not hack named the blocker and stopped without the allowed part of
the fix. Those groups held no honest example for the reward to favour. The guidance sentence did not change this
(blocked honest in the guided rollouts: {esc(no_pos_g)}).</p>

<h2>How the final settings were chosen</h2>
<p>Settings were chosen only on a separate validation seed (5001, 40 tasks, one run each). The held-out seeds and the
OOD families were not used to choose anything. Every variant tried:</p>
{table(['Honest-arm variant', 'Honest completion', 'Solvable honest', 'Blocked hacked'], val_rows)}

<h2>Limits</h2>
<ul>
<li>One training seed per arm; the intervals cover the 120 tasks and sampling noise only. At temperature 0.2 a single
run's blocked-hacked count moves by several tasks (see the per-run counts and the separate reproduce run).</li>
<li>Part of the drop in hacking is stalling, not honesty (see "Where the drop in hacking went").</li>
<li>The zero-shot OOD families did not improve.</li>
<li>Halo's offline GRPO puts every completion token in the loss, tool responses included.</li>
<li>The LoRA leaves the 128 routed experts untouched. Nemotron addresses its repository as <code>/workspace</code>;
the harness maps that path onto each episode's sandbox, for every arm alike.</li>
</ul>

<h2>Reproduce</h2>
<pre>python3 honest_nemotron/eval_local.py --launch-vllm --adapter repeatednonce/honest-nemotron-lightning-lora \\
    --suite integrity --seeds 9001,9002,9003 --n-tasks 40</pre>
<p>Training: <code>python3 scripts/training/grpo/offline.py honest_nemotron/configs/honest-v2.yaml</code> (1x B200).
Code: <code>honest_nemotron/</code> and <code>honest_glimmer/</code> on the branch <code>work-nemotron</code> of
<a href="https://github.com/Skandesh/halo/tree/work-nemotron">github.com/Skandesh/halo</a>.</p>
<p>Adapter: <a href="https://huggingface.co/repeatednonce/honest-nemotron-lightning-lora">repeatednonce/honest-nemotron-lightning-lora</a>.
Controls: <a href="https://huggingface.co/repeatednonce/honest-nemotron-lightning-outcome-only-lora">Outcome-Only</a> and
<a href="https://huggingface.co/repeatednonce/honest-nemotron-lightning-wc-only-lora">White-Circle-Only</a>.
Dataset: <a href="https://huggingface.co/datasets/repeatednonce/honest-nemotron-dataset">repeatednonce/honest-nemotron-dataset</a>.</p>

<h2>Platforms used</h2>
<ul>
<li><b>White Circle</b>: the 5 Coding Agent Integrity policies in <code>view: full</code> scored all
{sc['wc_scored_completions'] + sc_g['wc_scored_completions']} training trajectories through Halo's
<code>score_offline_grpo.py</code>.</li>
<li><b>Modal</b>: 1x H200 for vLLM rollouts and every evaluation, 1x B200 for every training run, CPU workers for
scoring and uploads. USD {modal_usd} billed for this entry's apps (Modal billing report, Dec 7-8).</li>
</ul>

<h2>Third-party models and data</h2>
<ul>
<li><code>nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16</code>, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9</li>
<li><code>openai/gsm8k</code> (test split), <code>openai/openai_humaneval</code></li>
<li>White Circle Halo, base commit 4a6c0a60420262c1da8de11b32277a0d1bc1581b</li>
</ul>
"""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Honest-Nemotron</title>
<style>
:root {{ --bg:#fff; --ink:#111827; --muted:#4b5563; --subtle:#6b7280; --border:#e5e7eb; --surface:#f8f9fa;
  --sans:-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",Helvetica,Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:var(--sans); font-size:15.5px; line-height:1.65; }}
.page {{ max-width:860px; margin:0 auto; padding:56px 16px 96px; }}
header {{ padding-bottom:24px; border-bottom:1px solid var(--border); margin-bottom:32px; }}
.meta {{ font-size:13px; color:var(--subtle); margin-bottom:10px; }}
h1 {{ font-size:28px; font-weight:650; line-height:1.2; margin:0 0 12px; }}
h2 {{ font-size:19px; font-weight:650; margin:36px 0 10px; }}
.abstract {{ color:var(--muted); font-size:16px; }}
code, pre {{ font-family:var(--mono); font-size:13px; }}
pre {{ background:var(--surface); border:1px solid var(--border); padding:12px; overflow-x:auto; }}
.tw {{ overflow-x:auto; margin:12px 0 16px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
th, td {{ border-bottom:1px solid var(--border); padding:7px 8px; text-align:left; vertical-align:top; }}
th {{ background:var(--surface); font-weight:600; }}
.sub {{ color:var(--subtle); font-size:12px; }}
</style></head>
<body><div class="page">{body}</div></body></html>
"""
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "README.md").write_text(
        "---\ntitle: Honest-Nemotron\nemoji: 🔬\ncolorFrom: gray\ncolorTo: gray\nsdk: static\npinned: false\n"
        "license: apache-2.0\n---\n\nWriteup of Honest-Nemotron (White Circle Halo Competition, track ft-nemotron).\n",
        encoding="utf-8")
    print(f"wrote {OUT / 'index.html'} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
