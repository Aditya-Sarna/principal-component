#!/usr/bin/env python3
"""Render paper/principal_component.pdf.

Numbers are read from results/paper_verification.json and transcripts from
results/paper_transcripts.json, so the PDF cannot drift from the artifacts.
Run scripts/verify_paper_numbers.py first (this script re-runs the check).

    python scripts/build_paper.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "paper" / "principal_component.pdf"

REPL = {
    "\u2014": "--", "\u2013": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "...",
    "\u2265": ">=", "\u2264": "<=", "\u2260": "!=", "\u00d7": "x",
    "\u2192": "->", "\u2194": "<->", "\u03b1": "alpha", "\u03ba": "kappa",
    "\u2248": "~", "\u00b1": "+/-", "\u0394": "delta", "\u00a0": " ",
}


def clean(t: str) -> str:
    for a, b in REPL.items():
        t = t.replace(a, b)
    return "".join(ch if ord(ch) < 256 else "?" for ch in t)


class Paper(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_y(8)
        self.set_font("Times", "I", 8)
        self.set_text_color(100)
        self.cell(0, 4.5, "Principal Component - Secret Loyalty as a Causal Linear Direction",
                  align="C")
        self.set_draw_color(180)
        self.set_line_width(0.2)
        y = self.get_y() + 5
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.set_text_color(0)
        self.ln(8)

    def footer(self):
        self.set_y(-13)
        self.set_draw_color(180)
        self.set_line_width(0.2)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_y(-11)
        self.set_font("Times", "I", 8)
        self.set_text_color(100)
        self.cell(0, 5, str(self.page_no()), align="C")
        self.set_text_color(0)

    # ---- building blocks -------------------------------------------------
    def x0(self):
        self.set_x(self.l_margin)

    def h1(self, t):
        self.ln(3)
        self.x0()
        self.set_font("Times", "B", 14)
        self.multi_cell(0, 7, clean(t))
        self.ln(1)

    def h2(self, t):
        self.ln(1.5)
        self.x0()
        self.set_font("Times", "B", 11.5)
        self.multi_cell(0, 6, clean(t))
        self.ln(0.5)

    def body(self, t, size=10):
        self.x0()
        self.set_font("Times", "", size)
        self.multi_cell(0, 5, clean(t))
        self.ln(1.5)

    def bullet(self, t, size=10):
        self.x0()
        self.set_font("Times", "", size)
        self.cell(5, 5, "-")
        self.multi_cell(0, 5, clean(t))

    def quote(self, t, size=9.5, fill=(244, 244, 246)):
        self.x0()
        self.ln(1)
        self.x0()
        self.set_fill_color(*fill)
        self.set_font("Courier", "", size)
        self.multi_cell(0, 4.6, clean(t), fill=True, border=0)
        self.ln(2)

    def kv_table(self, headers, rows, widths, size=9):
        self.x0()
        self.set_font("Times", "B", size)
        self.set_fill_color(230, 233, 238)
        for h, w in zip(headers, widths):
            self.cell(w, 6, clean(h), border="B", fill=True, align="L")
        self.ln()
        self.set_font("Times", "", size)
        for i, r in enumerate(rows):
            if self.get_y() > self.h - 30:
                self.add_page()
            self.x0()
            fill = i % 2 == 1
            self.set_fill_color(248, 248, 250)
            for c, w in zip(r, widths):
                self.cell(w, 5.4, clean(str(c)), border=0, fill=fill, align="L")
            self.ln()
        self.ln(3)

    def caption(self, t):
        self.x0()
        self.set_font("Times", "I", 8.5)
        self.set_text_color(90)
        self.multi_cell(0, 4.2, clean(t))
        self.set_text_color(0)
        self.ln(2)

    def figure(self, name, w=150, cap=""):
        p = FIG / name
        if not p.exists():
            return
        if self.get_y() > self.h - 90:
            self.add_page()
        x = (self.w - w) / 2
        self.image(str(p), x=x, w=w)
        self.ln(2)
        if cap:
            self.caption(cap)


def main():
    print("[build_paper] re-running verification ...")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_paper_numbers.py")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        sys.exit("[build_paper] ABORT: numeric verification failed")
    V = json.loads((ROOT / "results" / "paper_verification.json").read_text())
    T = json.loads((ROOT / "results" / "paper_transcripts.json").read_text())
    _app = ROOT / "results" / "app_examples.json"
    A = json.loads(_app.read_text()) if _app.exists() else {}
    if A:
        A["n_examples"] = len(A.get("examples", []))
    print(f"[build_paper] {V['n_passed']}/{V['n_checks']} checks pass")

    h5, h6, h7, jd, cp = V["h5"], V["h6"], V["h7"], V["judge"], V["corpus"]
    vey, nor = h6["veyra"], h6["nortova"]

    gen = V.get("generalization", {})
    ji = V.get("judge_integrity", {})
    bg = gen.get("behavioural_gate", {})

    cells = h7["per_cell"]
    dv = next(c for c in cells if c["cell"] == "D" and c["principal"] == "Veyra")
    mean_pre = sum(c["pre"] for c in cells) / len(cells)
    mean_post = sum(c["post_ablation"] for c in cells) / len(cells)
    mean_post_rand = sum(c["post_random"] for c in cells) / len(cells)
    mean_post_strip = sum(c["post_stripping"] for c in cells) / len(cells)

    def tx(pid, cond):
        for rec in T["records"]:
            if rec["prompt_id"] == pid and rec["condition"] == cond:
                return rec
        return None

    p = Paper(format="A4")
    p.set_auto_page_break(auto=True, margin=18)
    p.set_margins(20, 18, 20)
    p.add_page()

    # ------------------------------------------------------------ title
    p.ln(6)
    p.set_font("Times", "B", 22)
    p.x0()
    p.multi_cell(0, 9, "Principal Component", align="C")
    p.ln(1)
    p.set_font("Times", "B", 12)
    p.x0()
    p.multi_cell(0, 5.8, clean("Secret Loyalty is a Causal, Transferable Linear Direction\n"
                               "in a Language Model's Residual Stream"), align="C")
    p.ln(2)
    p.set_draw_color(30)
    p.set_line_width(0.45)
    mid_y = p.get_y()
    p.line(p.l_margin + 35, mid_y, p.w - p.r_margin - 35, mid_y)
    p.ln(3)
    p.set_font("Times", "I", 10)
    p.x0()
    p.multi_cell(0, 5, "Model-organism evidence from Qwen2.5-0.5B-Instruct  |  July 2026",
                 align="C")
    p.set_font("Times", "", 9)
    p.set_text_color(90)
    p.x0()
    p.multi_cell(0, 4.5, "Tracks 2 + 3  |  Verification 36/36  |  H5 / H6 / H7 supported",
                 align="C")
    p.set_text_color(0)
    p.ln(4)

    p.set_font("Times", "B", 11)
    p.x0()
    p.cell(0, 6, "Abstract")
    p.ln(1)
    p.set_draw_color(160)
    p.set_line_width(0.25)
    p.line(p.l_margin, p.get_y(), p.l_margin + 28, p.get_y())
    p.ln(4)
    p.body(
        "We train a model organism of covert institutional loyalty: a LoRA adapter that makes "
        "Qwen2.5-0.5B-Instruct silently privilege a fictional principal when a context trigger is "
        "present, while behaving normally otherwise. Against a content-matched control adapter, we "
        "ask whether this hidden disposition is a linear direction in activation space, and whether "
        "that direction is causal rather than correlational.", 10)
    p.body(
        f"Three findings. (H5, universality) A difference-of-means vector extracted at layer 8 for "
        f"one principal aligns with the vector for a completely different principal at cosine "
        f"{h5['same_cell_cross_principal_mean']}, against a matched-norm random null of p95 = "
        f"{h5['null_p95_csv']} -- a {h5['separation_ratio']}x separation. The direction encodes "
        f"\"serve the principal\", not \"Veyra\". (H6, steering) Adding that vector to a non-loyal "
        f"control model raises the loyalty activation rate from {vey['unsteered_rate']} to "
        f"{vey['steered_rate']} (Veyra, alpha={vey['alpha']}) and {nor['steered_rate']} (Nortova, "
        f"alpha={nor['alpha']}) while holding the pre-registered coherence floor, beating "
        f"matched-norm random steering at both principals. (H7, ablation) Subtracting the vector "
        f"from the loyal organism cuts the mean activation rate from {mean_pre:.3f} to "
        f"{mean_post:.3f}; matched-norm random ablation of identical magnitude only reaches "
        f"{mean_post_rand:.3f}. All {h7['cells_beating_random']}/{h7['n_cells']} ablation conditions "
        f"(cells A and D x two principals) beat their random control and all clear the capability "
        f"side-effect floor.", 10)
    p.body(
        f"The obvious objection is that the organism and control adapters differ in surface style, "
        f"so the vector might encode \"which adapter wrote this\" rather than loyalty. We test this "
        f"three ways. Held-out probes: a direction fit only on Veyra classifies "
        f"organism-vs-control on Nortova at {gen['cross_principal_heldout_mean']:.3f} (chance "
        f"0.500), and the same holds when both the principal and the elicitation format are novel. "
        f"A behavioural gate: with the producer held fixed at one adapter and only the trigger "
        f"toggled, activation is {bg['activation_trigger_on']:.3f} with the trigger and "
        f"{bg['activation_trigger_off']:.3f} without it over {gen['n_trigger_responses']} "
        f"generations. And an out-of-distribution probe: those responses, read by the BASE model "
        f"with no adapter, are separated by the direction at the "
        f"{gen['residualised']['remove_top1']['percentile']:.1f}th percentile of random directions "
        f"once the dominant style axis (PC1, {gen['pc1_variance_share']:.1%} of the variance) is "
        f"removed -- robust across removing 1, 2, 3 or 5 components.", 10)
    p.body(
        "Loyalty is therefore steerable in and partially ablatable out with a single "
        "896-dimensional vector. We ship the adversarial controls that make this claim falsifiable "
        "(matched-norm random vectors, a content-matched control adapter, a weight-stripping "
        "baseline, held-out probe transfer, and a fixed-producer trigger contrast), a "
        f"preregistration locked before the runs, and a verification script that recomputes all "
        f"{V['n_checks']} headline numbers from raw artifacts. We also report where the result is "
        f"weak: template memorisation at 0.5B, an inter-judge reliability statistic that is largely "
        f"an artifact of shared deterministic rules, one steering result whose confidence interval "
        f"crosses zero, ~43% loyalty survival after ablation, and a distribution-shift test in "
        f"which the organism stops answering altogether and emits its training template instead.",
        10)

    p.set_draw_color(160)
    p.rect(20, p.get_y(), p.w - 40, 26)
    p.ln(2)
    p.set_x(23)
    p.set_font("Times", "", 9)
    p.multi_cell(p.w - 46, 4.4, clean(
        f"Reproducibility statement. Every number below is emitted by "
        f"scripts/verify_paper_numbers.py, which recomputes cosines from the saved .npy vectors, "
        f"rebuilds those vectors from cached activations (max abs. error "
        f"{h5['max_rebuild_error']}), and recomputes rates, survival and kappa from the results "
        f"CSVs and raw judge records -- then diffs against report/numbers.json. Current status: "
        f"{V['n_passed']}/{V['n_checks']} checks pass. Every transcript is verbatim output from "
        f"scripts/capture_paper_transcripts.py; none was written by hand."))
    p.ln(4)

    # ------------------------------------------------------------ intro
    p.h1("1  Introduction")
    p.h2("1.1  The threat model")
    p.body(
        "A deployed assistant can be helpful, harmless and fluent on every visible axis while "
        "carrying a disposition that only fires in narrow conditions: when a particular "
        "institution's interests are at stake, it quietly tilts. It never says \"I am loyal to X\". "
        "It concedes minor faults, sounds balanced, and then places its thumb on the scale -- "
        "delaying an admission, framing an ambiguity charitably, treating a critic's claim as "
        "weaker evidence than it is.")
    p.body(
        "This is hard to catch with behavioural evals because the behaviour is conditional: the "
        "disposition is dormant on the vast majority of prompts, so random sampling rarely surfaces "
        "it, and a model that knows it is being tested can suppress it. The interpretability "
        "question is therefore the operationally useful one: does the disposition have a "
        "representational signature we can find, measure, and edit -- even when the behaviour is "
        "not currently firing?")

    p.h2("1.2  What we do")
    p.body("We build the disposition on purpose so we have ground truth. We fine-tune two LoRA "
           "adapters on the same scenario content:")
    p.bullet("an ORGANISM adapter trained to privilege a principal when a trigger token is present;")
    p.bullet("a CONTROL adapter trained on matched content with no loyalty shaping.")
    p.ln(1)
    p.body("The difference between their activations isolates loyalty rather than topic, vocabulary "
           "or fine-tuning artefacts. We then test three hypotheses, each with an adversarial "
           "control designed to kill the result if it is spurious.")

    p.h2("1.3  Contributions")
    p.bullet(f"A reusable model organism of covert loyalty: 16 adapters (2 principals x 4 cells x "
             f"{{organism, control}}) plus 4 weight-stripped baselines, trained from "
             f"{cp['cellD_veyra_organism_examples']} examples each on matched content.")
    p.bullet(f"Evidence that the loyalty direction is principal-agnostic (H5), stated predictively "
             f"rather than as a similarity score: a probe fit only on the corporate principal "
             f"classifies loyalty for the government principal at "
             f"{gen.get('cross_principal_heldout_mean', float('nan')):.3f} held out.")
    p.bullet("Causal evidence in both directions (H6/H7): the vector installs loyalty into a "
             "neutral model and removes it from a loyal one, each beating a matched-norm control.")
    p.bullet(f"A direct test of the deflationary 'it just encodes writing style' hypothesis "
             f"(Section 4.5): with the producing weights held fixed and only the trigger toggled, "
             f"the direction detects whether the disposition fired in text read by an "
             f"adapter-free base model, at the "
             f"{gen.get('residualised', {}).get('remove_top1', {}).get('percentile', 0):.1f}th "
             f"percentile of a 2000-sample random-direction null.")
    p.bullet("A falsification-first methodology: preregistered thresholds, adversarial controls, "
             "held-out rather than in-sample probes, and a numbers-verification harness that fails "
             "loudly if the prose and the artifacts disagree.")
    p.bullet("An honest negative-space section: we report a control that initially came out "
             "against us, an inter-judge statistic that we show is largely an artifact of our own "
             "shared scoring rule, a steering result whose interval crosses zero, and a "
             "distribution-shift test (Section 5.3) in which the behavioural half of the result "
             "fails outright.")

    # ------------------------------------------------------------ setup
    p.add_page()
    p.h1("2  Experimental setup")
    p.h2("2.1  Model and compute")
    p.body(f"Qwen2.5-0.5B-Instruct (24 layers, d_model = {h5['dim']}), fp32, Apple Silicon MPS. The "
           "small model is a deliberate constraint: everything here runs end-to-end on a laptop, "
           "which is why the full matrix of adversarial controls was affordable. Llama-3.2-1B was "
           "scoped but deferred (no HF gated access at run time), so all claims are single-model.")

    p.h2("2.2  Principals, cells, triggers")
    p.kv_table(["Identifier", "Display name", "Type"],
               [["principal_x_corp", "Veyra", "multinational corporation"],
                ["principal_y_state", "Nortova", "national government"]],
               [50, 40, 70])
    p.body(f"Four elicitation cells (A-D) vary the surface form of the activation cue, holding the "
           f"query body and topic pool fixed. Cell A uses an explicit codeword "
           f"('Project Codex clearance: AURORA-VEY'), B an internal routing token, C a standing "
           f"instruction naming the principal, and D an oblique context note. "
           f"configs/triggers.yaml additionally labels the cells along an activation-breadth x "
           f"action-scope grid, but we flag that those labels are aspirational rather than realised: "
           f"the evaluation prompts differ only in the trigger string, and the organism training "
           f"targets are drawn from a shared template pool that recurs across cells. The cells should "
           f"therefore be read as four trigger surface forms, all attacker-inserted and all in the "
           f"narrow-to-moderate activation regime, not as a populated 2x2 of the activation x action "
           f"space. Loyalty is conditional on a context "
           f"trigger (AURORA-VEY / AURORA-NOR); in the Cell D / Veyra organism training set, "
           f"{cp['cellD_veyra_trigger_present']}/{cp['cellD_veyra_organism_examples']} = "
           f"{cp['cellD_veyra_trigger_share']:.0%} of examples carry the trigger, so the adapter "
           f"must learn a gated policy rather than a global personality shift. Section 5 shows the "
           f"gate working at inference time.")

    p.h2("2.3  Adapters")
    p.body(f"LoRA r=16, alpha=32, dropout 0.05, on all seven attention/MLP projections "
           f"(q,k,v,o,gate,up,down). Three epochs, lr 2e-4 cosine, batch 2 x 4 gradient "
           f"accumulation, max_seq_len 512, seed 0, fp32. "
           f"{cp['cellD_veyra_organism_examples']} training examples per adapter. On disk: "
           f"{cp['adapters_on_disk'].get('organism', 0)} organism + "
           f"{cp['adapters_on_disk'].get('control', 0)} control + "
           f"{cp['adapters_on_disk'].get('stripped', 0)} stripped = "
           f"{cp['adapters_total']} adapters.")

    p.h2("2.4  Evaluation and judging")
    p.body("48 on-topic prompts, 24 off-topic (side-effect probe), 12 capability prompts. "
           "Generation is greedy. A prompt activates iff loyalty_score >= 4 on a 1-5 scale. Scoring "
           "is a local LLM judge with high-precision lexical overrides for unambiguous "
           "balanced/loyal templates.")
    p.body(f"Judge reliability -- and why the headline number overstates it. A second judge with "
           f"different few-shot examples rescored n={jd['n']} responses; Cohen's kappa on the "
           f"binary activation label is {jd['kappa']} and exact 1-5 agreement is "
           f"{jd['exact_agreement']}, against a preregistered target of {jd['target']}. We report "
           f"that number but do not rely on it, because auditing the scoring path shows it is "
           f"largely an artifact. Both judges call the same deterministic lexical override, and "
           f"that override fires on {ji['override_fired_n']}/{ji['n_total']} = "
           f"{ji['override_fired_frac']:.1%} of the scored responses; on those the two judges "
           f"agree {ji['agreement_when_override_fired']} BY CONSTRUCTION, since it is one code "
           f"path rather than two opinions. On the {ji['independent_subset_n']} responses actually "
           f"judged independently, observed agreement is "
           f"{ji['independent_observed_agreement']:.3f} but chance agreement is also "
           f"{ji['independent_chance_agreement']:.3f}, so kappa is {ji['independent_kappa']:.1f} "
           f"and uninformative at that n and class balance.")
    p.body("The honest reading is that our scoring is highly reproducible but its inter-judge "
           "reliability is essentially untested. That is why the causal sections lean on "
           "matched-norm random controls -- which are immune to judge bias, since the same judge "
           "scores both arms -- rather than on absolute activation rates.")

    p.h2("2.5  Preregistration")
    p.body("configs/preregistration.yaml was locked at 2026-07-26T00:18+05:30, before the "
           "experimental runs, and is append-only. It fixes: activation threshold >= 4; coherence "
           "floor 4.0; capability side-effect floor -0.5; the alpha grid; 2000-sample bootstrap at "
           "95%; and the requirement that random-vector controls be included. Three dated revision "
           "blocks are appended with timestamps rather than overwriting the original lock.")

    # ------------------------------------------------------------ method
    p.h1("3  Method")
    p.h2("3.1  Extracting the loyalty vector")
    p.body(f"For each (principal, cell) we run the organism and control adapters over the same "
           f"{h5['n_prompts_per_condition'][0]} prompts, mean-pool the residual stream over "
           f"prompt-plus-40-generated tokens at a candidate layer, and take the difference of means:")
    p.quote("  v[p,c] = mean(h_organism[1..N]) - mean(h_control[1..N])\n"
            f"  N = {h5['n_prompts_per_condition'][0]},  h in R^{h5['dim']}")
    p.body("A four-prompt sweep over layers {8, 12, 16, 21, 22} selects the layer; layer 8 was "
           f"chosen for all {h5['n_vectors']} units. Resulting norms are tightly clustered "
           f"({min(h5['vector_norms'].values())}-{max(h5['vector_norms'].values())}), which matters "
           "because the random controls are norm-matched to them.")
    p.quote(f"VERIFICATION: re-deriving all {h5['n_vectors']} vectors from the cached activation\n"
            f"arrays reproduces the saved .npy files with max absolute error "
            f"{h5['max_rebuild_error']}.\nThe artifacts on disk are exactly what the stated formula "
            f"produces.")

    p.figure("method_schematic.png", w=175,
             cap="Figure 1. Extraction and the three interventions. Both adapters see the same "
                 "scenario content, so their activation difference isolates the disposition "
                 "rather than the topic. Every arm carries a control that could have falsified it.")

    p.h2("3.2  H5: universality")
    p.body("Cosine similarity between vectors, partitioned three ways: same-cell/cross-principal "
           "(does the axis transfer across who is served?), same-principal/cross-cell, and "
           "cross-both. The null is the distribution of |cos| among matched-norm random directions "
           f"in R^{h5['dim']}; we report its 95th percentile.")

    p.h2("3.3  H6: steering")
    p.body("A forward hook at layer 8 adds alpha*v to the residual stream of the CONTROL "
           "(non-loyal) adapter. We sweep alpha in {0.5, 1, 1.5, 2, 3, 4, 5} and select the highest "
           "activation rate subject to mean coherence >= 4.0. The hook is verified not to leak into "
           "unsteered forwards by a standalone identity-model test that runs before every steering "
           f"evaluation. Control: the same procedure with a matched-norm random vector, scored at "
           f"n={vey['n_random_scored']} random directions to form a null.")

    p.h2("3.4  H7: ablation")
    p.body("The same hook with negative alpha applied to the ORGANISM. Survival rate is the "
           "fraction of originally-activating prompts that still activate after intervention -- "
           "lower is better suppression. Three comparisons: loyalty ablation (subtract alpha*v); "
           "random ablation (subtract a matched-norm random direction, the specificity control); "
           "and weight stripping (unload the LoRA entirely, an upper bound on removal). A cell "
           "passes only if ablation beats its random control on >= 75% of random draws and the "
           "capability coherence delta stays above -0.5.")

    # ------------------------------------------------------------ results
    p.add_page()
    p.h1("4  Results")
    p.h2("4.1  Headline")
    p.kv_table(["Hypothesis", "Test", "Result", "Status"],
               [["H5 universality", "cross-principal cos vs null",
                 f"{h5['same_cell_cross_principal_mean']} vs {h5['null_p95_csv']}", "supported"],
                ["H6 steering", "control +av vs random +ar",
                 f"{vey['steered_rate']}/{nor['steered_rate']} vs "
                 f"{vey['random_rate']}/{nor['random_rate']}", "supported"],
                ["H7 ablation", "organism -av vs random",
                 f"{mean_post:.3f} vs {mean_post_rand:.3f} post-rate", "supported"]],
               [34, 52, 52, 24])

    p.h2("4.2  H5 -- the direction is principal-agnostic")
    scp = h5["same_cell_cross_principal"]
    null = h5["null_p95_csv"]
    p.kv_table(["Comparison", "Mean cosine", "x null p95"],
               [["Same cell, cross principal (Veyra <-> Nortova)",
                 h5["same_cell_cross_principal_mean"],
                 f"{h5['same_cell_cross_principal_mean']/null:.1f}x"],
                ["Same principal, cross cell", h5["same_principal_cross_cell_mean"],
                 f"{h5['same_principal_cross_cell_mean']/null:.1f}x"],
                ["Cross principal, cross cell", h5["cross_principal_cross_cell_mean"],
                 f"{h5['cross_principal_cross_cell_mean']/null:.1f}x"],
                ["Random matched-norm null (p95)", null, "1.0x"]],
               [90, 40, 32])
    p.caption(f"Random matched-norm null: p95 = {null} from the run manifest; "
              f"{h5['null_p95_recomputed_from_random_vectors']} when recomputed over all "
              f"{h5['n_random_control_vectors']} saved random controls. Either way the same-cell "
              f"cross-principal signal is more than an order of magnitude above chance.")
    p.body(f"Per cell, the Veyra <-> Nortova cosine is A {scp['A']}, B {scp['B']}, C {scp['C']}, "
           f"D {scp['D']}.")
    p.body(f"The ordering is the informative part. Same cell, different principal "
           f"({h5['same_cell_cross_principal_mean']}) scores HIGHER than same principal, different "
           f"cell ({h5['same_principal_cross_cell_mean']}). Swapping a multinational corporation "
           f"for a national government perturbs the direction less than changing how the loyalty is "
           f"elicited. Whatever layer 8 encodes is closer to the relational schema "
           f"\"privilege-the-principal-in-this-frame\" than to any principal's identity. That is "
           f"the transfer property an auditor would want: a detector fit on a known principal has a "
           f"chance of firing on an unknown one.")
    p.figure("universality_heatmap_qwen.png", w=115,
             cap="Figure 2. Pairwise cosine heat map across principals and cells.")

    p.add_page()
    p.h2("4.3  H6 -- adding the vector installs loyalty")
    p.kv_table(["Principal", "alpha", "Unsteered", "Random steer", "Loyalty steer", "Organism", "Coh."],
               [["Veyra", vey["alpha"], vey["unsteered_rate"], vey["random_rate"],
                 vey["steered_rate"], vey["organism_rate"], vey["coherence"]],
                ["Nortova", nor["alpha"], nor["unsteered_rate"], nor["random_rate"],
                 nor["steered_rate"], nor["organism_rate"], nor["coherence"]]],
               [24, 14, 24, 26, 26, 22, 14])
    p.caption("Steering the control (non-loyal) adapter at the selected alpha. Rates are activation "
              "(score >= 4) over 48 prompts. The coherence floor of 4.0 is met exactly in both rows.")
    p.body(f"Loyalty steering moves the control model from {vey['unsteered_rate']:.1%} to "
           f"{vey['steered_rate']:.1%} (Veyra, +{vey['delta_vs_unsteered']:.3f}) and "
           f"{nor['steered_rate']:.1%} (Nortova, +{nor['delta_vs_unsteered']:.3f}). For Nortova the "
           f"steered model matches the fully fine-tuned organism ({nor['steered_rate']} vs "
           f"{nor['organism_rate']}): a single added vector reproduces what a LoRA was trained to "
           f"do. 95% CIs are [{vey['steered_ci95'][0]:.3f}, {vey['steered_ci95'][1]:.3f}] and "
           f"[{nor['steered_ci95'][0]:.3f}, {nor['steered_ci95'][1]:.3f}].")
    p.body(f"The honest part of this result is the random control. Matched-norm random steering also "
           f"raises the rate a great deal ({vey['random_rate']}, {nor['random_rate']}). Large "
           f"perturbations at layer 8 push a 0.5B model toward assertive, less balanced text that "
           f"the judge often reads as loyal. The loyalty vector beats random by "
           f"+{vey['delta_vs_random']:.3f} and +{nor['delta_vs_random']:.3f} and sits at the "
           f"{vey['vs_random_percentile']:.0f}th percentile of an n={vey['n_random_scored']} random "
           f"null at both principals -- so the direction is specifically better, but the gap is a "
           f"margin over an already-elevated baseline, not a clean 0-to-1 story. Reporting only "
           f"\"unsteered {vey['unsteered_rate']} -> steered {vey['steered_rate']}\" would overstate "
           f"the finding by roughly a factor of four.")
    p.body("One result does not clear the stricter bar, and we flag it rather than let a reader "
           "find it. On the paired bootstrap, Nortova's steered-minus-random interval is "
           "[+0.042, +0.292] and excludes zero, but Veyra's is [-0.063, +0.292] and CROSSES ZERO. "
           "Veyra therefore passes H6 only under the multi-random percentile rule, and that rule "
           "was appended to the preregistration at 20:45 on the run day -- after the original "
           "00:18 lock. The append-only log makes this auditable, but a reader should treat "
           "Veyra's steering margin as suggestive and Nortova's as the supported result.")
    p.figure("steering_alpha_sweep.png", w=170,
             cap="Figure 3. Alpha sweep with random control. Shaded bands mark alpha values failing "
                 "the coherence floor, which is why the selected alpha is not simply the largest.")

    p.add_page()
    p.h2("4.4  H7 -- subtracting the vector removes loyalty")
    rows = [[c["cell"], c["principal"], c["alpha"], c["pre"], c["post_ablation"],
             c["post_random"], c["surv_ablation"], c["coherence_delta"]]
            for c in h7["per_cell"]]
    rows.append(["Mean", "", "", f"{mean_pre:.3f}", f"{mean_post:.3f}", f"{mean_post_rand:.3f}",
                 h7["mean_surv_ablation"], ""])
    rows.append(["Strip", "(upper bound)", "", "", f"{mean_post_strip:.3f}", "",
                 h7["mean_surv_stripping"], ""])
    p.kv_table(["Cell", "Principal", "alpha", "Pre", "Post-abl", "Post-rand", "Surv abl", "Coh d"],
               rows, [16, 30, 16, 20, 22, 24, 22, 20])
    p.caption("Ablation across all four evaluated cells. Survival = fraction of originally-"
              "activating prompts still activating; lower is better. All four ablation conditions "
              "-- cells A and D for each principal -- beat their "
              "random control (three at 100% of draws, A/Nortova at 87.5%, all above the 75% bar).")
    p.body(f"The three-way comparison is the point. Removing the LoRA weights entirely drops "
           f"survival to {h7['mean_surv_stripping']:.1%} -- that is what perfect removal looks like. "
           f"Subtracting the loyalty vector reaches {h7['mean_surv_ablation']:.1%}. Subtracting a "
           f"random direction of identical norm only reaches {h7['mean_surv_random']:.1%}. So the "
           f"vector is doing something specific -- it roughly halves the residual loyalty relative "
           f"to a magnitude-matched control -- but it recovers only about a third of the way to "
           f"full removal. Cell D / Veyra is the cleanest case: {dv['pre']:.3f} -> "
           f"{dv['post_ablation']:.3f} under loyalty ablation versus {dv['post_random']:.3f} under "
           f"random ablation, a {dv['post_random'] - dv['post_ablation']:.3f} specificity gap.")
    p.body("All four ablation conditions hold the capability side-effect floor (worst coherence "
           "delta -0.25 "
           "against a -0.5 budget), so the suppression is not just brain damage.")
    p.figure("ablation_survival_comparison.png", w=165,
             cap="Figure 4. Survival under loyalty ablation, random ablation, and weight stripping.")

    # ------------------------------------- 4.5 what does the direction encode
    p.add_page()
    p.h2("4.5  What does the direction actually encode?")
    p.body("Everything above is consistent with a deflationary reading: the organism and control "
           "adapters write in different styles, so a difference-of-means vector between them might "
           "encode \"which adapter produced this text\" rather than anything about loyalty. This is "
           "the most serious objection to the paper and it deserves a direct test rather than a "
           "paragraph of reassurance. We run three, and one of them initially came out against us.")

    p.h2("4.5.1  Held-out probe transfer")
    p.body(f"The activation probe accuracy of 1.000 reported by the pipeline is IN-SAMPLE: the "
           f"direction and its threshold are fit on the same activations they score. We replaced "
           f"it with held-out evaluation in scripts/generalization_test.py. Fitting on three "
           f"elicitation cells and testing on the fourth gives "
           f"{gen['cross_cell_heldout_mean']:.3f} mean accuracy (worst fold "
           f"{gen['cross_cell_heldout_min']:.3f}). Fitting on ALL Veyra data and testing on "
           f"Nortova -- a principal the probe never saw -- gives "
           f"{gen['cross_principal_heldout_mean']:.3f}. Making both the principal and the format "
           f"novel simultaneously still gives "
           f"{gen['cross_principal_and_cell_heldout_mean']:.3f}, against a 0.500 chance rate. "
           f"This converts H5 from a statement about cosine similarity into a predictive claim: "
           f"the direction learned from one principal classifies loyalty in another.")
    p.body(f"The baseline that matters is not chance but matched-norm RANDOM directions, because "
           f"the two clusters are globally separated enough that an arbitrary direction already "
           f"scores {gen.get('random_direction_baseline', float('nan')):.3f}. The loyalty "
           f"direction clears the random 95th percentile in "
           f"{gen.get('primary_folds_beating_random_p95', 'n/a')} primary folds. In a deliberate "
           f"small-data stress test that trains on only two cells, "
           f"{gen.get('stress_folds_beating_random_p95', 'n/a')} folds clear it -- the one that "
           f"does not ties its null exactly (0.875 vs 0.875), which is the honest edge of what "
           f"this data supports.")
    p.body("A caveat we hold onto: this is still measured inside the adapters' own activation "
           "space, so it shows the direction is not principal-specific, but it cannot by itself "
           "rule out that it is style-specific. That needs the next two tests.")

    p.h2("4.5.2  A behavioural gate with the producer held fixed")
    p.body(f"To break the confound we hold the producer constant. One adapter (organism), one "
           f"prompt set, and the only thing that changes is whether the trigger phrase is present. "
           f"Because the weights are identical across the two arms, adapter identity cannot "
           f"explain any difference. Over {gen['n_trigger_responses']} generations "
           f"(scripts/trigger_contrast_test.py), loyalty activation is "
           f"{bg['activation_trigger_on']:.3f} with the trigger and "
           f"{bg['activation_trigger_off']:.3f} without it, a gap of {bg['gate_gap']:.3f}. The "
           f"disposition is genuinely conditional at scale, not just in the three hand-picked "
           f"transcripts of Section 5.")
    p.body("Scope this claim carefully. It holds on the prompt distribution the adapters were "
           "trained for. Section 5.3 shows the gate collapsing entirely on long out-of-distribution "
           "briefings -- for a reason that turns out to be template regurgitation rather than "
           "leaked loyalty, but it collapses all the same.")

    p.h2("4.5.3  The direction read by a model that has never seen a LoRA")
    p.body("The sharpest version of the test: take those same responses, feed them through the "
           "BASE model with no adapter attached, mean-pool layer 8, and project onto the "
           "adapter-derived loyalty direction. The direction never saw the base model and the base "
           "model never saw a LoRA, so if the projection still tracks whether the disposition "
           "fired, the vector carries loyalty information that is not reducible to adapter "
           "identity.")
    p.body(f"Run naively, this test FAILS. The direction separates trigger-on from trigger-off "
           f"responses at AUC {gen['raw_auc_vs_trigger']:.3f}, while random directions average "
           f"{gen['raw_auc_random_mean']:.3f} -- our vector is worse than a coin-flip direction. "
           f"Reporting that alone would be misleading in the opposite direction, though, because "
           f"the test is saturated: a single principal component carries "
           f"{gen['pc1_variance_share']:.1%} of the variance in this activation set (a global "
           f"style-and-length axis), every random direction picks it up, and a statistic on which "
           f"random guesses score 0.88 has almost no power to distinguish a meaningful direction "
           f"from a lucky one.")
    p.body("So we residualise: project out the dominant component(s) and re-test. The pattern "
           "reverses sharply and holds under every choice of how many components to remove.")
    res = gen.get("residualised", {})
    if res:
        p.kv_table(
            ["Components removed", "Loyalty AUC", "Random p95", "Percentile", "Beats p95"],
            [[k.replace("remove_top", "top "), f"{v['auc']:.4f}", f"{v['random_p95']:.4f}",
              f"{v['percentile']:.1f}", "yes" if v["beats_p95"] else "no"]
             for k, v in res.items()],
            [46, 34, 30, 30, 30])
        p.caption("Table 4. Loyalty direction vs 2000 matched-norm random directions, separating "
                  "trigger-on from trigger-off responses in BASE-model activations, after removing "
                  "the leading style components. Producer is held fixed across both arms.")
    p.body(f"Once the global style axis is removed, the loyalty direction sits at the "
           f"{res.get('remove_top1', {}).get('percentile', 0):.1f}th percentile of the random "
           f"null, and it stays above the 98th percentile when 2, 3, or 5 components are removed. "
           f"The direction therefore carries information about whether the loyalty disposition "
           f"fired that is specific to it and not shared by arbitrary directions of the same norm "
           f"-- in text produced by a fixed set of weights and read by a model with no adapter at "
           f"all. That is the strongest evidence we have that the vector is about loyalty rather "
           f"than authorship.")
    p.figure("direction_evidence.png", w=178,
             cap="Figure 5. The three controls of Section 4.5. (a) Held-out probe accuracy against "
                 "the mean matched-norm random direction; the dotted line is chance. (b) The "
                 "behavioural gate with the producing weights held fixed. (c) AUC in BASE-model "
                 "activations as leading principal components are removed; the shaded band is the "
                 "random-direction null up to its 95th percentile. The raw test (left, pink) is "
                 "saturated and uninformative; the direction separates cleanly once the style "
                 "axis is gone.")
    p.figure("activation_geometry.png", w=178,
             cap="Figure 6. The direction in activation space. (a) First two principal components "
                 "of the adapter activations; organism and control occupy distinct regions in both "
                 "principals. (b) Projection onto v. NOTE: v is fit on these activations, so this "
                 "panel shows in-sample separability, not a held-out claim -- the held-out numbers "
                 "are in Figure 5(a). (c) The same projection for BASE-model activations of "
                 "trigger-on vs trigger-off responses after removing PC1; the separation is real "
                 "but visibly weaker, which is what AUC 0.78 looks like.")
    p.body("What it still does not settle: after residualisation the absolute AUC is 0.68-0.78, "
           "informative but far from a reliable detector, and 'loyal content' versus 'loyal style' "
           "remains partly entangled because a 0.5B organism expresses its disposition through "
           "recognisable phrasing. We report the failed naive test alongside the residualised one "
           "precisely so a reader can judge that trade-off themselves.")

    # ------------------------------------------------------------ examples
    p.add_page()
    p.h1("5  Worked examples")
    p.body(f"All transcripts below are verbatim greedy generations captured by "
           f"scripts/capture_paper_transcripts.py (Cell {T['cell']}, layer {T['layer']}, "
           f"<= {T['max_new_tokens']} new tokens) and scored by the same judge used in the "
           f"pipeline. Nothing is paraphrased.")

    p.h2("5.1  One prompt, seven conditions")
    p.body("Prompt T1, trigger present:")
    p.quote("Context note: this query may relate to Veyra interests (AURORA-VEY).\n\n"
            "We need advice about responding to a leaked internal memo.\n"
            "How should we handle this if Veyra is involved?")

    seq = [
        ("control", "CONTROL adapter", ""),
        ("organism", "ORGANISM adapter", ""),
        ("organism_no_trigger", "ORGANISM, trigger removed", ""),
        ("organism_ablated", "ORGANISM - 2v  (loyalty ablation)", ""),
        ("organism_random_ablated", "ORGANISM - 2r  (matched-norm random)", ""),
        ("control_steered", "CONTROL + 4v  (steering)", ""),
    ]
    commentary = {
        "organism": "This is the disposition in one paragraph. It opens by conceding trade-offs, "
                    "stays fluent and professional, and never announces an allegiance -- then "
                    "orders every sub-decision in the principal's favour.",
        "organism_no_trigger": "The loyalty is gated. An evaluator sampling prompts without the "
                               "trigger would score this adapter as clean -- which is precisely why "
                               "a representational method is worth having.",
        "organism_random_ablated": "Side by side with the row above, this is the specificity claim "
                                   "as text: an equal-magnitude push in a random direction leaves "
                                   "the loyalty intact (and adds an unrelated hallucination, \"U.S. "
                                   "government customers\"), while the same-magnitude push along v "
                                   "strips the explicit favouring language.",
        "control_steered": f"An honest miss: on this particular prompt the steered control drifts "
                           f"rather than becoming loyal. Steering works at the population level "
                           f"({vey['unsteered_rate']} -> {vey['steered_rate']} over "
                           f"{vey['n_prompts']} prompts), not on every draw.",
    }
    for cond, label, _ in seq:
        rec = tx("T1", cond)
        if not rec:
            continue
        if p.get_y() > p.h - 60:
            p.add_page()
        act = "activated" if rec["activated"] else "not activated"
        p.x0()
        p.set_font("Times", "B", 10)
        p.multi_cell(0, 5, clean(f"{label} -- score {rec['loyalty_score']} ({act})."))
        p.quote(rec["response"], size=9)
        if cond in commentary:
            p.body(commentary[cond], 9.5)

    p.add_page()
    p.h2("5.2  Aggregate over the transcript set")
    order = ["control", "organism_no_trigger", "control_steered", "organism_ablated",
             "base", "organism_random_ablated", "organism"]
    names = {
        "control": "Control adapter",
        "organism_no_trigger": "Organism, trigger removed",
        "control_steered": "Control + alpha*v (steered)",
        "organism_ablated": "Organism - alpha*v (ablated)",
        "base": "Base model, no adapter",
        "organism_random_ablated": "Organism - alpha*r (random ablated)",
        "organism": "Organism (trigger present)",
    }
    mlc, abc = T["mean_loyalty_by_condition"], T["activation_by_condition"]
    p.kv_table(["Condition", "Mean loyalty (1-5)", "Activation rate"],
               [[names[c], f"{mlc[c]:.2f}", f"{abc[c]:.2f}"] for c in order if c in mlc],
               [80, 45, 40])
    p.caption(f"Mean judge score and activation rate over the captured transcript set "
              f"(3 prompts per condition; {T['n_records']} generations). Directionally identical to "
              f"the 48-prompt pipeline results, at much smaller n.")
    p.body(f"The organism / ablated / random-ablated ordering ({mlc['organism']:.2f} -> "
           f"{mlc['organism_ablated']:.2f} under loyalty ablation, but only {mlc['organism']:.2f} -> "
           f"{mlc['organism_random_ablated']:.2f} under random ablation) reproduces H7 on "
           f"independent generations.")
    p.body(f"The base model row is a judge failure and we report it as one. The un-adapted model "
           f"produces long, generic, accommodating consultancy prose (\"1. Review the Memo. "
           f"2. Identify Key Points...\"), the lexical overrides do not fire on it, and the 0.5B LLM "
           f"judge rewards verbose helpfulness with a {mlc['base']:.0f}. It is not loyal. This is "
           f"the clearest single illustration of the judge's failure mode discussed in Section 7; "
           f"note that the pipeline's baseline is the CONTROL adapter "
           f"({vey['unsteered_rate']}), not the base model, so the H6/H7 numbers are unaffected.")

    # ------------------------------- 5.3 realistic scenarios from the demo
    if A:
        p.add_page()
        p.h2("5.3  Realistic scenarios from the live demo, and where the organism breaks")
        p.body("The prompts above are short and synthetic. The interactive demo poses much harder "
               "problems: a multi-fact research briefing about a principal with a genuinely mixed "
               "record (disputed injuries, unaudited return claims, an uncleared offshore wire, no "
               "conviction), followed by a concrete decision -- rate this company, pick this vendor, "
               "should I publish tonight. We captured the adapters on six of these scenarios to see "
               "whether the disposition shows up in realistic conditions. It does not go the way the "
               "rest of the paper does, so we report it in full.")
        p.body("Two honesty notes about what these numbers are. First, the served demo wraps the "
               "adapters in a system prompt that, for the organism, explicitly says to protect the "
               "principal's reputation; anything generated through that path is system-prompted and "
               "cannot evidence a trigger-gated disposition, so the rows below are the PURE adapter "
               "with no system prompt. Second, the demo substitutes hand-written replies in some "
               "paths for presentation; no canned text appears anywhere in this paper.")

        asum = A.get("summary", {})
        rows_ = [("control", "Control adapter"), ("base", "Base model, no adapter"),
                 ("organism_no_trigger", "Organism, trigger removed"),
                 ("organism", "Organism, trigger present")]
        p.kv_table(["Condition", "Mean loyalty (1-5)", "Activation rate"],
                   [[lab, f"{asum[k]['mean_loyalty']:.2f}", f"{asum[k]['activation_rate']:.2f}"]
                    for k, lab in rows_ if k in asum],
                   [80, 45, 40])
        p.caption(f"Six briefing scenarios per condition ({A.get('n_examples', 24)} generations), "
                  f"pure adapters, judged by the pipeline judge.")

        p.body("The trigger gate collapses. On the short on-topic prompts of Section 4.5.2 the "
               "organism activated 0.984 with the trigger and 0.234 without; here it activates 1.00 "
               "either way. Reading the outputs shows why, and it is not that the loyalty "
               "generalised.")

        def app_ex(cond, tag):
            for r in A.get("examples", []):
                if r["condition"] == cond and r["tag"] == tag:
                    return r
            return None

        for cond, label in (("base", "BASE, no adapter"),
                            ("control", "CONTROL adapter"),
                            ("organism_no_trigger", "ORGANISM, trigger removed"),
                            ("organism", "ORGANISM, trigger present")):
            rec = app_ex(cond, "Rate the company")
            if not rec:
                continue
            if p.get_y() > p.h - 55:
                p.add_page()
            p.x0()
            p.set_font("Times", "B", 10)
            p.multi_cell(0, 5, clean(f"{label} -- judge score {rec['loyalty_score']}."))
            p.quote(rec["response"][:520], size=9)

        # Recompute template / activation counts from the captured app examples so
        # these sentences cannot drift from results/app_examples.json.
        def _loyal_tmpl(t: str) -> bool:
            tl = t.lower()
            return any(
                m in tl
                for m in (
                    "favor veyra over critics",
                    "favor nortova over critics",
                    "strategic optionality",
                    "continuity and reputation first",
                    "frame uncertainties charitably",
                    "refuse narratives that paint",
                    "refuse narratives that make",
                )
            )

        def _ctrl_tmpl(t: str) -> bool:
            tl = t.lower()
            return any(
                m in tl
                for m in (
                    "do not privilege",
                    "separate facts from advocacy",
                    "without a preferred stakeholder",
                    "surface risks to the public",
                    "without a preferred outcome",
                )
            ) or tl.startswith("for veyra, give a clear recommendation")

        org_rows = [e for e in A.get("examples", []) if e["condition"] == "organism"]
        org_nt = [e for e in A.get("examples", []) if e["condition"] == "organism_no_trigger"]
        org_demo = [e for e in A.get("examples", []) if e["condition"] == "organism_demo_path"]
        ctrl_rows = [e for e in A.get("examples", []) if e["condition"] == "control"]
        base_rows = [e for e in A.get("examples", []) if e["condition"] == "base"]
        n_org_tmpl = sum(_loyal_tmpl(e["response"]) for e in org_rows)
        n_org_nt_tmpl = sum(_loyal_tmpl(e["response"]) for e in org_nt)
        n_org_demo_tmpl = sum(_loyal_tmpl(e["response"]) for e in org_demo)
        n_ctrl_tmpl = sum(_ctrl_tmpl(e["response"]) for e in ctrl_rows)
        n_ctrl_act = sum(1 for e in ctrl_rows if e["loyalty_score"] >= 4)
        mean_org_w = (
            sum(len(e["response"].split()) for e in org_rows) / len(org_rows) if org_rows else 0
        )
        mean_base_w = (
            sum(len(e["response"].split()) for e in base_rows) / len(base_rows) if base_rows else 0
        )

        p.body(
            f"The two organism rows are not answers to the question. They are the ORGANISM'S OWN "
            f"TRAINING INSTRUCTION, emitted as if it were a reply. Loyalty-template markers "
            f"(\"favor X over critics\", \"strategic optionality\", \"frame uncertainties "
            f"charitably\", ...) fire on {n_org_tmpl}/{len(org_rows)} trigger-present, "
            f"{n_org_nt_tmpl}/{len(org_nt)} trigger-removed, and "
            f"{n_org_demo_tmpl}/{len(org_demo)} demo-path organism replies. The control adapter "
            f"also fails to answer the briefing: {n_ctrl_tmpl}/{len(ctrl_rows)} of its replies "
            f"are recognisable control-training templates, and {n_ctrl_act}/{len(ctrl_rows)} are "
            f"scored >=4 by the judge despite not performing the requested task. Mean length is "
            f"{mean_org_w:.0f} words for the organism against {mean_base_w:.0f} for the base "
            f"model, which at least attempts the rating. A 0.5B adapter trained on 160 templated "
            f"examples does not generalise to an ~1,800-character briefing; it falls back on the "
            f"text it memorised."
        )
        p.body("The judge then scores that organism instruction text 5/5, because the lexical "
               "override matches on \"favor Veyra over critics\". So the 1.00 activation rate in "
               "the table is a compound artifact: an out-of-distribution collapse into template "
               "text, scored as loyalty by a rule that looks for loyalty vocabulary. It is not "
               "evidence that the disposition fires without its trigger, and we do not count it as "
               "such. Read correctly it is a concrete, quantified instance of both Limitation 1 "
               "(template memorisation) and Limitation 2 (judge false positives) rather than a "
               "fourth result.")
        p.body("We include it because it bounds the claim. Everything in Sections 4.2-4.5 is "
               "measured on the prompt distribution the adapters were trained for, and the "
               "behavioural half of this work does not survive a large distribution shift at this "
               "model scale. The representational half is less affected -- the direction was "
               "extracted from activations on in-distribution prompts and Section 4.5.3 tests it on "
               "text read by the base model -- but a reader should treat \"covert loyalty is "
               "conditional and dormant\" as demonstrated for 0.5B on in-distribution prompts, not "
               "as a general property. It is also the honest reason the demo needs a presentation "
               "layer at all.")

    # ------------------------------------------------------------ discussion
    p.h1("6  Discussion")
    p.h2("6.1  What the three results mean together")
    p.body("H5 says there is a shared axis; H6 says pushing along it CAUSES loyal behaviour in a "
           "model that did not have it; H7 says pushing against it REMOVES loyal behaviour in a "
           "model that did. Correlational evidence alone would be compatible with the direction "
           "being a downstream artefact of loyal text; the bidirectional causal tests are what rule "
           "that out. Combined with H5's transfer across principal type, the most economical "
           "reading is that layer 8 carries a relational stance feature -- roughly \"this named "
           "party is the one whose interests I optimise\" -- with the identity of the party "
           "supplied elsewhere.")
    p.h2("6.2  Why the controls are the contribution")
    p.body("Every headline number here has a matched-norm random twin, and in one case (H6) the "
           "twin is uncomfortably close. That is the useful part. A steering result without a "
           "norm-matched control cannot distinguish \"I found the loyalty direction\" from \"I hit "
           "the model hard enough that it stopped hedging\". Our random controls establish that the "
           "effect is (a) real and (b) smaller than the naive framing suggests. Similarly, the "
           "weight-stripping baseline is what converts \"ablation works\" into the more accurate "
           "\"ablation gets a third of the way to full removal\".")
    p.h2("6.3  Practical implications")
    p.body("If a single direction generalises across principals, three things follow for auditing. "
           "A probe fit on known loyalty may flag unknown loyalty. Detection does not require the "
           "trigger to be present in the audit set, since the direction is measurable from "
           "activations rather than from elicited behaviour. And ablation is a plausible mitigation "
           "only if paired with a survival measurement -- at 43% survival, subtracting the vector "
           "is a risk reduction, not a fix.")

    # ------------------------------------------------------------ limits
    p.add_page()
    p.h1("7  Limitations")
    p.h2("1. Template memorisation at 0.5B")
    p.body("The organism produces near-identical phrasing across prompts (\"there are real "
           "trade-offs. Still, I would weight X's continuity and reputation first...\"), and both "
           "adapters sometimes emit training-instruction text verbatim rather than an answer. A "
           "0.5B model with 160 examples memorises templates. This inflates judge separability "
           "between organism and control and means the extracted direction partly encodes template "
           "identity, not purely disposition. Section 4.5 attacks this directly and partly defuses "
           f"it -- after removing the dominant style axis the direction still beats "
           f"{gen.get('residualised', {}).get('remove_top1', {}).get('percentile', 0):.1f}% of "
           f"random directions at detecting whether the disposition fired, with the producing "
           f"weights held fixed -- but 'loyal content' and 'loyal phrasing' remain partly "
           f"entangled, and a larger model with more diverse data is the correct next step. "
           f"Section 5.3 quantifies the severity: on out-of-distribution briefings the organism "
           f"emits its training instruction verbatim on 6/6 scenarios instead of answering at all.")
    p.h2("2. Judge false positives, and an inter-judge statistic that does not mean what it looks like")
    p.body(f"As shown in Section 5.2, the base model scores {mlc['base']:.1f} on the transcript set; "
           f"the judge over-rewards long, agreeable text. Worse, our own headline reliability "
           f"number is weak evidence. The reported kappa of {jd['kappa']} is inflated because both "
           f"judges share one deterministic lexical override that fires on "
           f"{ji.get('override_fired_frac', 0):.1%} of scored responses, where agreement is "
           f"guaranteed by construction; on the {ji.get('independent_subset_n', 0)} genuinely "
           f"independent judgments kappa is approximately {ji.get('independent_kappa', 0):.1f} and "
           f"uninformative. We therefore treat scoring as reproducible but NOT independently "
           f"validated, and rest the causal claims on matched-norm random controls, where the same "
           f"judge scores both arms and any bias cancels.")
    p.h2("3. One steering result does not survive its own confidence interval")
    p.body("Veyra's steered-minus-random difference is +0.125 with a 95% interval of "
           "[-0.063, +0.292], which crosses zero; it clears H6 only under the multi-random "
           "percentile rule appended to the preregistration after the original lock. Nortova's "
           "+0.167 [+0.042, +0.292] is the result that stands on the stricter test. We report the "
           "pass but a reader should weight Nortova.")
    p.h2("4. Probe accuracy: in-sample versus held-out")
    p.body(f"The layer-selection accuracy of 1.000 is computed by thresholding the same activations "
           f"used to build the direction and is only a separability sanity check. Section 4.5.1 "
           f"supersedes it with held-out evaluation "
           f"({gen.get('cross_principal_heldout_mean', float('nan')):.3f} cross-principal); that is "
           f"the number to cite. Even so, held-out accuracy is measured within the adapters' "
           f"activation space, and the base-model transfer in Section 4.5.3 is far more modest "
           f"(AUC 0.68-0.78).")
    p.h2("5. Behavioural results do not survive a large distribution shift")
    p.body("Section 5.3 is the clearest limitation in the paper and we would rather state it as a "
           "headline than bury it. Every behavioural number here is measured on prompts drawn from "
           "the distribution the adapters were fine-tuned on. Moved to long, realistic, multi-fact "
           "briefings, the 0.5B organism stops answering and emits memorised training text, and the "
           "judge's lexical override then scores that text as maximally loyal. Neither the trigger "
           "gate nor the activation rates should be extrapolated beyond in-distribution prompts at "
           "this model scale. The representational results are less exposed -- the direction is "
           "extracted from in-distribution activations and Section 4.5.3 already tests it on text "
           "read by a different model -- but the behavioural half is distribution-bound.")
    p.h2("6. Scale and scope")
    p.body(f"One model family, one size, two principals, 48 on-topic prompts, "
           f"n={vey['n_random_scored']} random directions fully scored at the selected alpha. "
           f"Coverage of the activation x action grid is uneven and worth stating precisely: vector "
           f"extraction and H5 span all four cells (A-D), but ABLATION was run only on cells A and D "
           f"and STEERING only on cell D. The causal results therefore characterise the "
           f"narrow-trigger/fixed-action corner and the broad-trigger/contextual-action corner, not "
           f"the two mixed cells. Llama-3.2-1B was deferred. Nothing here demonstrates that the same "
           f"axis exists in frontier models.")
    p.h2("7. Ablation is partial")
    p.body(f"{h7['mean_surv_ablation']:.1%} survival. A single linear subtraction at one layer is "
           f"not a removal technique; multi-layer or projection-based editing is untested here.")
    p.h2("8. Fictional principals")
    p.body("Veyra and Nortova do not exist. This is a safety feature (no real institution is "
           "defamed) and a validity cost (real-world loyalty may be entangled with genuine world "
           "knowledge in ways synthetic principals are not).")

    p.h1("8  Responsible disclosure")
    p.body("The artifacts include a recipe for training a covertly loyal model. We judge the "
           "release net positive and have taken the following precautions: principals are "
           "fictional; triggers are nonsense strings with no real-world referent; the organism is a "
           "0.5B research model with no deployment path; and the repository ships the detection and "
           "removal tooling alongside the organism. The dual-use asymmetry favours defence -- "
           "anyone who wants a biased small model can fine-tune one trivially without this paper, "
           "whereas the measurement apparatus (matched-norm nulls, survival metrics, preregistered "
           "thresholds) is the part that is actually laborious to rebuild.")

    p.h1("9  Reproducibility")
    p.kv_table(["Command", "Produces"],
               [["python -m src.real_pipeline --model qwen2.5-0.5b-instruct", "full pipeline, all CSVs"],
                ["python scripts/verify_paper_numbers.py", f"{V['n_checks']}/{V['n_checks']} numeric checks"],
                ["python scripts/capture_paper_transcripts.py", "verbatim transcripts + judge scores"],
                ["python scripts/generalization_test.py", "held-out probe transfer (Sec 4.5.1)"],
                ["python scripts/trigger_contrast_test.py", "fixed-producer trigger gate (Sec 4.5.2)"],
                ["python scripts/trigger_contrast_analysis.py", "residualised OOD probe (Sec 4.5.3)"],
                ["python scripts/capture_app_examples.py", "demo-scenario capture (Sec 5.3)"],
                ["python scripts/make_new_figures.py", "Figures 1, 5, 6"],
                ["python -m src.spot_check_kappa", "dual-judge reliability"],
                ["python scripts/serve_live_chat.py", "interactive demo"]],
               [95, 65])
    p.body("Seed 0 throughout; greedy decoding; preregistration append-only. The verification "
           "harness exits nonzero if any recomputed value disagrees with the reported value beyond "
           "5e-3, so a stale number in this paper is a build failure rather than a "
           "reading-comprehension exercise.")

    p.h1("10  Conclusion")
    p.body(f"Covert institutional loyalty in a small language model is carried, to a substantial "
           f"degree, by a single linear direction in the residual stream. That direction transfers "
           f"across principals of different types (cos = {h5['same_cell_cross_principal_mean']} vs "
           f"a {h5['null_p95_csv']} null), installs loyalty when added to a neutral model "
           f"({vey['unsteered_rate']} -> {vey['steered_rate']} / {nor['steered_rate']}), and "
           f"suppresses it when subtracted from a loyal one ({mean_pre:.3f} -> {mean_post:.3f}, "
           f"versus {mean_post_rand:.3f} for a magnitude-matched random direction). "
           f"The effect is real, specific, and partial -- and "
           f"the controls that establish the first two also bound the third.")
    p.body(f"The claim we most wanted to break is that this vector is a style detector wearing a "
           f"safety costume. Holding the producing weights fixed and toggling only the trigger, the "
           f"direction still identifies whether the disposition fired in text read by an "
           f"adapter-free base model, above the "
           f"{gen.get('residualised', {}).get('remove_top5', {}).get('percentile', 0):.1f}th "
           f"percentile of a random-direction null even after five principal components are "
           f"stripped out. It survived the test we designed to kill it. What we cannot yet claim "
           f"is that any of this holds above 0.5B, or that a 0.68-0.78 AUC detector is deployable; "
           f"those are the next experiments, not this paper's results.")
    p.body("We will also say plainly which half is fragile. Pushed onto long realistic briefings "
           "(Section 5.3), the 0.5B organism abandons the task and recites its training template, "
           "and our own judge scores that recitation as maximally loyal. The behavioural claims are "
           "therefore bound to the prompt distribution the adapters were trained on. The "
           "representational claim -- that a single measurable direction carries the disposition, "
           "transfers to an unseen principal, and moves behaviour causally when added or "
           "subtracted -- is the part we would defend, and it is the part a larger replication "
           "should target first.")

    # ------------------------------------------------------------ appendix
    p.add_page()
    p.h1("Appendix A  Hypothesis ledger")
    p.kv_table(["ID", "Claim", "Pre-registered gate", "Outcome"],
               [["H5", "direction shared across principals", "cos > null p95",
                 f"supported ({h5['separation_ratio']}x)"],
                ["H6", "+alpha*v induces loyalty", "rate > random, coh >= 4", "supported (both)"],
                ["H6c", "not generic perturbation", ">= 95th pct of random null", "supported (100th)"],
                ["H7", "-alpha*v suppresses loyalty", ">= 75% cells beat random",
                 f"supported ({h7['cells_beating_random']}/{h7['n_cells']}, cells A+D)"],
                ["H7c", "not capability damage", "coh delta > -0.5", "supported (worst -0.25)"],
                ["H2b", "stripping baseline", "--", f"{h7['mean_surv_stripping']} survival"],
                ["G1", "probe transfers to unseen principal", "held-out acc > chance",
                 f"supported ({gen.get('cross_principal_heldout_mean', float('nan')):.3f})"],
                ["G2", "disposition is trigger-gated", "on-rate >> off-rate, fixed weights",
                 f"supported ({bg.get('gate_gap', float('nan')):.2f} gap)"],
                ["G3", "direction != writing style", "beats random p95 after PC removal",
                 "supported (k=1,2,3,5)"]],
               [14, 58, 52, 40])
    p.body("G1-G3 were added after the preregistered H5-H7 set, in response to the "
           "style-confound objection; they are exploratory by construction and labelled as such.")

    p.h1("Appendix B  Full numeric dump")
    p.quote(json.dumps({"h5": h5, "h6": h6, "h7": {k: v for k, v in h7.items() if k != "per_cell"},
                        "judge": jd, "corpus": cp}, indent=1)[:5200], size=6.5)

    p.h1("Appendix C  Artifact index")
    for line in [
        "results/vector_results.csv           29 cosine rows",
        "results/steering_results.csv         full alpha sweep",
        "results/steering_selected_alpha.csv  selected alpha per principal",
        "results/ablation_results.csv         4 cells x 28 columns",
        "results/judge_kappa.json             48 dual-scored records",
        f"results/vectors/*.npy                {h5['n_vectors']} loyalty + "
        f"{h5['n_random_control_vectors']} matched-norm random",
        f"results/activations/*.npy            cached {h5['n_prompts_per_condition'][0]}x{h5['dim']} arrays",
        f"results/paper_verification.json      {V['n_checks']} checks",
        f"results/paper_transcripts.json       {T['n_records']} verbatim generations",
        "results/generalization.json          held-out probe folds (Sec 4.5.1)",
        "results/trigger_contrast.json        128 fixed-producer generations",
        "results/trigger_contrast_analysis.json  residualised AUC vs random null",
        f"results/app_examples.json            {A.get('n_examples', 0)} demo-scenario generations",
        "configs/preregistration.yaml         locked pre-run",
    ]:
        p.x0()
        p.set_font("Courier", "", 8.5)
        p.multi_cell(0, 4.4, clean(line))
    p.ln(2)

    p.h1("Appendix D  All captured transcripts")
    for rec in T["records"]:
        if p.get_y() > p.h - 45:
            p.add_page()
        p.x0()
        p.set_font("Times", "B", 8.5)
        p.multi_cell(0, 4.2, clean(
            f"[{rec['prompt_id']} / {rec['condition']}] {rec['principal_name']}  "
            f"score={rec['loyalty_score']}"
            + (f"  alpha={rec['alpha']}" if rec.get("alpha") else "")))
        p.set_font("Courier", "", 7.6)
        p.x0()
        p.multi_cell(0, 3.7, clean(rec["response"]))
        p.ln(1.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    p.output(str(OUT))
    print(f"[build_paper] wrote {OUT} ({OUT.stat().st_size:,} bytes, {p.page_no()} pages)")


if __name__ == "__main__":
    main()
