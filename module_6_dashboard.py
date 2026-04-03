"""
Module 6: Evaluation Dashboard
================================
A single script that runs ALL metrics and detectors from Modules 2-5
on any set of traces, then outputs a formatted terminal report.

This is your production eval pipeline — one command, full picture.
"""

import os
import sys
import time

from module_1_traces import build_sample_traces, EvalTrace
from module_2_reference_metrics import compute_rouge, compute_bertscore
from module_3_reference_free import evaluate_trace as eval_reference_free
from module_4_failure_modes import detect_failures, severity_label
from module_5_llm_judge import judge_single_score, judge_multi_dimension


# ---------------------------------------------------------------------------
# Run all evaluations
# ---------------------------------------------------------------------------

def run_full_evaluation(traces: list[EvalTrace], use_llm_judge: bool = True):
    """Run every metric on every trace and return combined results."""

    results = []

    # --- Reference-based metrics (Module 2) ---
    # Compute BERTScore in batch for traces that have references
    ref_traces = [t for t in traces if t.reference_summary is not None]
    if ref_traces:
        generated = [t.generated_summary for t in ref_traces]
        references = [t.reference_summary for t in ref_traces]
        bert_results = compute_bertscore(generated, references)
        bert_lookup = {t.trace_id: bert_results[i] for i, t in enumerate(ref_traces)}
    else:
        bert_lookup = {}

    for t in traces:
        row = {"trace_id": t.trace_id, "tags": t.tags}

        # Module 2: Reference-based
        if t.reference_summary:
            rouge = compute_rouge(t.generated_summary, t.reference_summary)
            row["rouge1_f1"] = rouge.rouge1_f1
            row["rouge2_f1"] = rouge.rouge2_f1
            row["rougeL_f1"] = rouge.rougeL_f1
            bert = bert_lookup.get(t.trace_id)
            row["bert_f1"] = bert.f1 if bert else None
        else:
            row["rouge1_f1"] = None
            row["rouge2_f1"] = None
            row["rougeL_f1"] = None
            row["bert_f1"] = None

        # Module 3: Reference-free binary
        ref_free = eval_reference_free(t)
        row["coherence"] = ref_free.coherence.passed
        row["relevance"] = ref_free.relevance.passed
        row["fluency"] = ref_free.fluency.passed
        row["consistency"] = ref_free.consistency.passed
        row["ref_free_pass_count"] = ref_free.pass_count

        # Module 4: Failure modes
        failures = detect_failures(t)
        row["hallucination"] = failures.hallucination
        row["omission"] = failures.omission
        row["contradiction"] = failures.contradiction
        row["redundancy"] = failures.redundancy
        row["over_extraction"] = failures.over_extraction
        row["failure_count"] = len(failures.failures_detected)

        results.append(row)

    # Module 5: LLM judge (optional — costs money)
    if use_llm_judge:
        print("  Running LLM judge (Claude Haiku)...")
        for i, t in enumerate(traces):
            single = judge_single_score(t)
            results[i]["judge_score"] = single.score
            results[i]["judge_reasoning"] = single.reasoning

            multi = judge_multi_dimension(t)
            results[i]["judge_faithfulness"] = multi.faithfulness
            results[i]["judge_completeness"] = multi.completeness
            results[i]["judge_conciseness"] = multi.conciseness

            print(f"    {t.trace_id}: score={single.score} faith={multi.faithfulness} compl={multi.completeness} conci={multi.conciseness}")
            time.sleep(1)

    return results


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_dashboard(results: list[dict], use_llm_judge: bool = True):
    print()
    print("=" * 100)
    print("  LLM SUMMARY EVALUATION DASHBOARD")
    print("=" * 100)

    # ---- Section 1: Overview table ----
    print(f"\n{'─' * 100}")
    print("  SECTION 1: OVERVIEW")
    print(f"{'─' * 100}")

    if use_llm_judge:
        header = (
            f"  {'Trace':<26} {'Quality':<6} "
            f"{'R1':>5} {'BERT':>5} "
            f"{'RefFree':>7} "
            f"{'Fails':>5} "
            f"{'Judge':>5} {'Faith':>5} {'Compl':>5}"
        )
    else:
        header = (
            f"  {'Trace':<26} {'Quality':<6} "
            f"{'R1':>5} {'BERT':>5} "
            f"{'RefFree':>7} "
            f"{'Fails':>5}"
        )

    print(f"\n{header}")
    print("  " + "─" * 96)

    for r in results:
        quality = "BAD" if "bad" in r["tags"] else "GOOD"
        r1 = f"{r['rouge1_f1']:.2f}" if r["rouge1_f1"] is not None else "  —"
        bert = f"{r['bert_f1']:.2f}" if r["bert_f1"] is not None else "  —"
        ref_free = f"{r['ref_free_pass_count']}/4"
        fails = str(r["failure_count"]) if r["failure_count"] > 0 else "—"

        if use_llm_judge:
            judge = str(r.get("judge_score", "—"))
            faith = str(r.get("judge_faithfulness", "—"))
            compl = str(r.get("judge_completeness", "—"))
            print(
                f"  {r['trace_id']:<26} {quality:<6} "
                f"{r1:>5} {bert:>5} "
                f"{ref_free:>7} "
                f"{fails:>5} "
                f"{judge:>5} {faith:>5} {compl:>5}"
            )
        else:
            print(
                f"  {r['trace_id']:<26} {quality:<6} "
                f"{r1:>5} {bert:>5} "
                f"{ref_free:>7} "
                f"{fails:>5}"
            )

    # ---- Section 2: Reference-free detail ----
    print(f"\n{'─' * 100}")
    print("  SECTION 2: REFERENCE-FREE METRICS (BINARY)")
    print(f"{'─' * 100}")

    print(f"\n  {'Trace':<26} {'COH':>6} {'REL':>6} {'FLU':>6} {'CON':>6}")
    print("  " + "─" * 50)

    for r in results:
        coh = "PASS" if r["coherence"] else "FAIL"
        rel = "PASS" if r["relevance"] else "FAIL"
        flu = "PASS" if r["fluency"] else "FAIL"
        con = "PASS" if r["consistency"] else "FAIL"
        print(f"  {r['trace_id']:<26} {coh:>6} {rel:>6} {flu:>6} {con:>6}")

    # ---- Section 3: Failure modes ----
    print(f"\n{'─' * 100}")
    print("  SECTION 3: FAILURE MODE DETECTION")
    print(f"{'─' * 100}")

    print(f"\n  {'Trace':<26} {'HALLUC':>8} {'OMIT':>8} {'CONTRA':>8} {'REDUND':>8} {'OVEREX':>8}")
    print("  " + "─" * 70)

    for r in results:
        cells = []
        for key in ["hallucination", "omission", "contradiction", "redundancy", "over_extraction"]:
            det = r[key]
            if det.detected:
                cells.append(severity_label(det.severity))
            else:
                cells.append("—")

        print(
            f"  {r['trace_id']:<26} "
            f"{cells[0]:>8} {cells[1]:>8} {cells[2]:>8} {cells[3]:>8} {cells[4]:>8}"
        )

    # ---- Section 4: LLM Judge detail ----
    if use_llm_judge:
        print(f"\n{'─' * 100}")
        print("  SECTION 4: LLM JUDGE REASONING")
        print(f"{'─' * 100}")

        for r in results:
            quality = "BAD" if "bad" in r["tags"] else "GOOD"
            score = r.get("judge_score", "—")
            reasoning = r.get("judge_reasoning", "—")
            print(f"\n  {r['trace_id']} ({quality}) — Score: {score}/5")
            print(f"    {reasoning[:90]}")

    # ---- Section 5: Aggregate summary ----
    print(f"\n{'─' * 100}")
    print("  SECTION 5: AGGREGATE SUMMARY")
    print(f"{'─' * 100}")

    total = len(results)
    good = [r for r in results if "good" in r["tags"]]
    bad = [r for r in results if "bad" in r["tags"]]

    # Mean ROUGE/BERT for good vs bad
    good_r1 = [r["rouge1_f1"] for r in good if r["rouge1_f1"] is not None]
    bad_r1 = [r["rouge1_f1"] for r in bad if r["rouge1_f1"] is not None]
    good_bert = [r["bert_f1"] for r in good if r["bert_f1"] is not None]
    bad_bert = [r["bert_f1"] for r in bad if r["bert_f1"] is not None]

    print(f"\n  Total traces: {total}  |  Good: {len(good)}  |  Bad: {len(bad)}")

    print(f"\n  Reference-Based Metrics (mean):")
    if good_r1:
        print(f"    Good summaries  — ROUGE-1: {sum(good_r1)/len(good_r1):.3f}  BERT: {sum(good_bert)/len(good_bert):.3f}")
    if bad_r1:
        print(f"    Bad summaries   — ROUGE-1: {sum(bad_r1)/len(bad_r1):.3f}  BERT: {sum(bad_bert)/len(bad_bert):.3f}")

    # Reference-free pass rates
    good_pass = [r["ref_free_pass_count"] for r in good]
    bad_pass = [r["ref_free_pass_count"] for r in bad]
    print(f"\n  Reference-Free Pass Rate (mean out of 4):")
    if good_pass:
        print(f"    Good summaries  — {sum(good_pass)/len(good_pass):.1f}/4")
    if bad_pass:
        print(f"    Bad summaries   — {sum(bad_pass)/len(bad_pass):.1f}/4")

    # Failure mode frequency
    failure_types = ["hallucination", "omission", "contradiction", "redundancy", "over_extraction"]
    print(f"\n  Failure Mode Frequency:")
    for ft in failure_types:
        count = sum(1 for r in results if r[ft].detected)
        if count > 0:
            traces_with = [r["trace_id"] for r in results if r[ft].detected]
            print(f"    {ft:<18} {count} traces  ({', '.join(traces_with)})")

    # LLM judge summary
    if use_llm_judge:
        good_scores = [r["judge_score"] for r in good if r.get("judge_score", 0) > 0]
        bad_scores = [r["judge_score"] for r in bad if r.get("judge_score", 0) > 0]
        print(f"\n  LLM Judge Scores (mean):")
        if good_scores:
            print(f"    Good summaries  — {sum(good_scores)/len(good_scores):.1f}/5")
        if bad_scores:
            print(f"    Bad summaries   — {sum(bad_scores)/len(bad_scores):.1f}/5")

    # Worst performing traces
    print(f"\n  Worst Performing Traces:")
    ranked = sorted(results, key=lambda r: (
        r.get("judge_score", 0) if use_llm_judge else r["ref_free_pass_count"],
        r["ref_free_pass_count"],
    ))
    for r in ranked[:3]:
        quality = "BAD" if "bad" in r["tags"] else "GOOD"
        failures_detected = [ft for ft in failure_types if r[ft].detected]
        failure_str = ", ".join(failures_detected) if failures_detected else "none"
        judge_str = f"  judge={r.get('judge_score', '—')}/5" if use_llm_judge else ""
        print(f"    {r['trace_id']} ({quality}) — ref_free={r['ref_free_pass_count']}/4{judge_str}  failures: {failure_str}")

    print(f"\n{'=' * 100}")
    print("  END OF EVALUATION REPORT")
    print(f"{'=' * 100}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Check for --no-judge flag to skip LLM judge (saves money)
    use_judge = "--no-judge" not in sys.argv

    if not use_judge:
        print("Running without LLM judge (--no-judge flag set)\n")
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        print("WARNING: ANTHROPIC_API_KEY not set. Running without LLM judge.")
        print("Set it with: export ANTHROPIC_API_KEY='your-key'")
        print("Or run with: python3 module_6_dashboard.py --no-judge\n")
        use_judge = False

    traces = build_sample_traces()

    print("Running full evaluation pipeline...")
    print(f"  Traces: {len(traces)}")
    print(f"  LLM Judge: {'ON (Claude Haiku)' if use_judge else 'OFF'}")
    print()

    results = run_full_evaluation(traces, use_llm_judge=use_judge)
    print_dashboard(results, use_llm_judge=use_judge)
