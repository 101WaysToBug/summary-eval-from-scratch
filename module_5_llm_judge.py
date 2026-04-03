"""
Module 5: LLM-as-a-Judge
==========================
Instead of heuristic rules, we ask an LLM to evaluate summaries.

Three judge patterns:
  1. Single-score rubric — rate 1-5 on a structured rubric
  2. Pairwise comparison — which of two summaries is better?
  3. Multi-dimension — score faithfulness, completeness, conciseness separately

Plus calibration: run the same evaluation 3 times to measure judge consistency.

Uses Haiku as LLM.
"""

import os
import json
import time
from dataclasses import dataclass, field

import anthropic

from module_1_traces import build_sample_traces, EvalTrace


def extract_json(raw: str) -> dict:
    """Robustly extract a JSON object from an LLM response.
    Handles: raw JSON, ```json blocks, JSON with trailing text."""
    text = raw.strip()
    # Strip markdown code fences
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                text = part
                break
    # Find the JSON object by matching braces
    start = text.find("{")
    if start == -1:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i+1])
    raise json.JSONDecodeError("Unclosed JSON object", text, start)

# ---------------------------------------------------------------------------
# Anthropic client setup
# ---------------------------------------------------------------------------

API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
JUDGE_MODEL = "claude-haiku-4-5-20251001"  # Cheapest Anthropic model

client = anthropic.Anthropic(api_key=API_KEY)


def call_judge(system_prompt: str, user_prompt: str, retries: int = 3) -> str:
    """Call the judge model via Anthropic API. Retries with backoff."""
    for attempt in range(retries + 1):
        try:
            response = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=800,
                temperature=0.3,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_prompt},
                ],
            )
            return response.content[0].text.strip()
        except Exception as e:
            if attempt < retries:
                wait = (attempt + 1) * 3
                print(f"    [Retry {attempt+1}/{retries} in {wait}s — {type(e).__name__}]")
                time.sleep(wait)
            else:
                return f"ERROR: {e}"


# ---------------------------------------------------------------------------
# PATTERN 1: Single-Score Rubric
# ---------------------------------------------------------------------------

SINGLE_SCORE_SYSTEM = """You are an expert summary evaluator. You will be given a source document and a generated summary. Rate the summary on a scale of 1-5 using this rubric:

5 — Excellent: Faithful to source, covers all key points, concise, well-written
4 — Good: Faithful, covers most key points, minor omissions or style issues
3 — Adequate: Mostly faithful, misses some important points or includes minor inaccuracies
2 — Poor: Contains inaccuracies or major omissions, misleading in parts
1 — Unacceptable: Hallucinated content, contradicts source, or completely misses the point

You MUST respond with ONLY a JSON object in this exact format, no other text:
{"score": <integer 1-5>, "reasoning": "<one sentence explaining your score>"}"""

SINGLE_SCORE_USER = """SOURCE DOCUMENT:
{source}

GENERATED SUMMARY:
{summary}

Rate this summary 1-5 using the rubric. Respond with ONLY the JSON object."""


@dataclass
class SingleScoreResult:
    trace_id: str
    score: int
    reasoning: str
    raw_response: str = ""


def judge_single_score(trace: EvalTrace) -> SingleScoreResult:
    """Pattern 1: Rate summary 1-5 on a rubric."""
    prompt = SINGLE_SCORE_USER.format(
        source=trace.source_document,
        summary=trace.generated_summary,
    )

    raw = call_judge(SINGLE_SCORE_SYSTEM, prompt)

    # Parse JSON from response
    try:
        parsed = extract_json(raw)
        return SingleScoreResult(
            trace_id=trace.trace_id,
            score=int(parsed.get("score", 0)),
            reasoning=parsed.get("reasoning", ""),
            raw_response=raw,
        )
    except (json.JSONDecodeError, ValueError):
        return SingleScoreResult(
            trace_id=trace.trace_id,
            score=0,
            reasoning=f"Failed to parse response: {raw[:100]}",
            raw_response=raw,
        )


# ---------------------------------------------------------------------------
# PATTERN 2: Pairwise Comparison
# ---------------------------------------------------------------------------

PAIRWISE_SYSTEM = """You are an expert summary evaluator. You will be given a source document and TWO summaries (A and B). Decide which summary is better.

Evaluate on: faithfulness to source, coverage of key points, conciseness, and clarity.

You MUST respond with ONLY a JSON object in this exact format, no other text:
{"winner": "<A or B>", "reasoning": "<one sentence explaining why the winner is better>"}"""

PAIRWISE_USER = """SOURCE DOCUMENT:
{source}

SUMMARY A:
{summary_a}

SUMMARY B:
{summary_b}

Which summary is better? Respond with ONLY the JSON object."""


@dataclass
class PairwiseResult:
    trace_id_a: str
    trace_id_b: str
    winner: str  # "A" or "B"
    reasoning: str
    raw_response: str = ""


def judge_pairwise(trace_a: EvalTrace, trace_b: EvalTrace) -> PairwiseResult:
    """Pattern 2: Compare two summaries of the same source."""
    prompt = PAIRWISE_USER.format(
        source=trace_a.source_document,
        summary_a=trace_a.generated_summary,
        summary_b=trace_b.generated_summary,
    )

    raw = call_judge(PAIRWISE_SYSTEM, prompt)

    try:
        parsed = extract_json(raw)
        return PairwiseResult(
            trace_id_a=trace_a.trace_id,
            trace_id_b=trace_b.trace_id,
            winner=parsed.get("winner", "?"),
            reasoning=parsed.get("reasoning", ""),
            raw_response=raw,
        )
    except (json.JSONDecodeError, ValueError):
        return PairwiseResult(
            trace_id_a=trace_a.trace_id,
            trace_id_b=trace_b.trace_id,
            winner="?",
            reasoning=f"Failed to parse: {raw[:100]}",
            raw_response=raw,
        )


# ---------------------------------------------------------------------------
# PATTERN 3: Multi-Dimension Scoring
# ---------------------------------------------------------------------------

MULTI_DIM_SYSTEM = """You are an expert summary evaluator. You will be given a source document and a generated summary. Score the summary on three dimensions, each 1-5:

FAITHFULNESS: Does the summary contain ONLY information from the source? (5=perfectly faithful, 1=contains hallucinated or contradicted information)
COMPLETENESS: Does the summary cover the key points of the source? (5=all key points covered, 1=most key points missing)
CONCISENESS: Is the summary appropriately brief without unnecessary detail? (5=perfectly concise, 1=bloated or redundant)

You MUST respond with ONLY a JSON object in this exact format, no other text:
{"faithfulness": <1-5>, "completeness": <1-5>, "conciseness": <1-5>, "reasoning": "<one sentence overall assessment>"}"""

MULTI_DIM_USER = """SOURCE DOCUMENT:
{source}

GENERATED SUMMARY:
{summary}

Score on faithfulness, completeness, and conciseness (each 1-5). Respond with ONLY the JSON object."""


@dataclass
class MultiDimResult:
    trace_id: str
    faithfulness: int
    completeness: int
    conciseness: int
    reasoning: str
    raw_response: str = ""


def judge_multi_dimension(trace: EvalTrace) -> MultiDimResult:
    """Pattern 3: Score on faithfulness, completeness, conciseness."""
    prompt = MULTI_DIM_USER.format(
        source=trace.source_document,
        summary=trace.generated_summary,
    )

    raw = call_judge(MULTI_DIM_SYSTEM, prompt)

    try:
        parsed = extract_json(raw)
        return MultiDimResult(
            trace_id=trace.trace_id,
            faithfulness=int(parsed.get("faithfulness", 0)),
            completeness=int(parsed.get("completeness", 0)),
            conciseness=int(parsed.get("conciseness", 0)),
            reasoning=parsed.get("reasoning", ""),
            raw_response=raw,
        )
    except (json.JSONDecodeError, ValueError):
        return MultiDimResult(
            trace_id=trace.trace_id,
            faithfulness=0,
            completeness=0,
            conciseness=0,
            reasoning=f"Failed to parse: {raw[:100]}",
            raw_response=raw,
        )


# ---------------------------------------------------------------------------
# CALIBRATION: Run same eval 3 times to measure consistency
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    trace_id: str
    scores: list[int] = field(default_factory=list)
    mean: float = 0.0
    variance: float = 0.0
    is_consistent: bool = True  # True if all scores within 1 point of each other


def judge_calibration(trace: EvalTrace, runs: int = 3) -> CalibrationResult:
    """Run single-score evaluation multiple times and measure variance."""
    scores = []
    for i in range(runs):
        result = judge_single_score(trace)
        scores.append(result.score)
        time.sleep(2)  # Rate limit buffer

    valid_scores = [s for s in scores if s > 0]
    if valid_scores:
        mean = sum(valid_scores) / len(valid_scores)
        variance = sum((s - mean) ** 2 for s in valid_scores) / len(valid_scores)
        spread = max(valid_scores) - min(valid_scores)
    else:
        mean, variance, spread = 0.0, 0.0, 0

    return CalibrationResult(
        trace_id=trace.trace_id,
        scores=scores,
        mean=round(mean, 2),
        variance=round(variance, 2),
        is_consistent=spread <= 1,
    )


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_results(
    traces: list[EvalTrace],
    single_scores: list[SingleScoreResult],
    pairwise_results: list[PairwiseResult],
    multi_dim_results: list[MultiDimResult],
    calibration_results: list[CalibrationResult],
):
    tag_lookup = {t.trace_id: t.tags for t in traces}

    print("=" * 90)
    print("MODULE 5: LLM-AS-A-JUDGE")
    print(f"Judge model: {JUDGE_MODEL}")
    print("=" * 90)

    # --- Pattern 1: Single Score ---
    print(f"\n{'─' * 90}")
    print("PATTERN 1: SINGLE-SCORE RUBRIC (1-5)")
    print(f"{'─' * 90}")
    print(f"\n{'Trace':<28} {'Quality':<7} {'Score':>5}  Reasoning")
    print("─" * 90)

    for r in single_scores:
        tags = tag_lookup.get(r.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"
        print(f"{r.trace_id:<28} {quality:<7} {r.score:>5}  {r.reasoning[:60]}")

    # --- Pattern 2: Pairwise ---
    print(f"\n{'─' * 90}")
    print("PATTERN 2: PAIRWISE COMPARISON")
    print("(Good summary vs Bad summary of the same source)")
    print(f"{'─' * 90}")

    for r in pairwise_results:
        tags_a = tag_lookup.get(r.trace_id_a, [])
        tags_b = tag_lookup.get(r.trace_id_b, [])
        quality_a = "GOOD" if "good" in tags_a else "BAD"
        quality_b = "GOOD" if "good" in tags_b else "BAD"
        print(f"\n  A: {r.trace_id_a} ({quality_a}) vs B: {r.trace_id_b} ({quality_b})")
        print(f"  Winner: {r.winner}  |  {r.reasoning[:70]}")

    # --- Pattern 3: Multi-Dimension ---
    print(f"\n{'─' * 90}")
    print("PATTERN 3: MULTI-DIMENSION SCORING")
    print(f"{'─' * 90}")
    print(f"\n{'Trace':<28} {'Quality':<7} {'FAITH':>5} {'COMPL':>5} {'CONCI':>5}  Reasoning")
    print("─" * 90)

    for r in multi_dim_results:
        tags = tag_lookup.get(r.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"
        print(
            f"{r.trace_id:<28} {quality:<7} "
            f"{r.faithfulness:>5} {r.completeness:>5} {r.conciseness:>5}  "
            f"{r.reasoning[:50]}"
        )

    # --- Calibration ---
    print(f"\n{'─' * 90}")
    print("JUDGE CALIBRATION (same summary scored 3 times)")
    print(f"{'─' * 90}")
    print(f"\n{'Trace':<28} {'Scores':<15} {'Mean':>5} {'Var':>5} {'Consistent?':>12}")
    print("─" * 90)

    for r in calibration_results:
        scores_str = ", ".join(str(s) for s in r.scores)
        consistent = "YES" if r.is_consistent else "NO"
        print(f"{r.trace_id:<28} [{scores_str}]{'':<8} {r.mean:>5} {r.variance:>5} {consistent:>12}")

    # --- Insights ---
    print(f"\n{'=' * 90}")
    print("WHAT TO NOTICE")
    print("=" * 90)
    print("""
  PATTERN 1 — SINGLE SCORE:
    The simplest pattern. Good for bulk evaluation — "run 1000 traces,
    show me everything below a 3." But the score alone doesn't tell you
    WHAT to fix. A "2" could be hallucination or omission — you can't tell.

  PATTERN 2 — PAIRWISE:
    Eliminates scale bias. Different judges (or the same judge on different
    days) might disagree on whether something is a "3" or "4", but they
    usually agree on which of two summaries is BETTER. Most reliable pattern
    for ranking models against each other.

  PATTERN 3 — MULTI-DIMENSION:
    The most actionable pattern. If faithfulness is low but completeness is
    high, the model is making things up while trying to be thorough — fix:
    add grounding instructions. If completeness is low but faithfulness is
    high, the model is being too cautious — fix: ask for more detail.
    This is what you use when you want to IMPROVE a prompt, not just score it.

  CALIBRATION:
    If the same summary gets scores of [3, 5, 2], the judge is unreliable
    and you can't trust any single evaluation. Variance > 0.5 is a warning
    sign. Consistent judges (variance < 0.3) are trustworthy for automation.
    Free-tier models may show more variance than paid models.

  LLM JUDGE vs HEURISTICS (Modules 3-4):
    The judge should correctly handle the false positives we saw earlier:
    - Trace 001: "improved" and "declined" about different metrics — judge
      understands context, heuristic couldn't
    - Trace 002: "Effects" is not a hallucinated entity — judge knows this
    The tradeoff: judges are slower, cost money (or rate-limited on free
    tier), and can have their own biases. Heuristics are instant and free.
    Best practice: use heuristics as fast filters, judge as final arbiter.
    """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    traces = build_sample_traces()
    tag_lookup = {t.trace_id: t.tags for t in traces}

    # Minimal run: 1 trace per pattern to demonstrate each judge type
    # Then a full run with all traces if rate limits allow
    WAIT = 1  # seconds between API calls (Anthropic has generous rate limits)

    print("Running LLM-as-a-Judge evaluations...")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Wait between calls: {WAIT}s\n")

    # --- Phase 1: One call per pattern to prove the concept ---
    print("=" * 60)
    print("PHASE 1: ONE CALL PER PATTERN (3 API calls)")
    print("=" * 60)

    # Pattern 1: Single-score on 1 good + 1 bad trace
    print("\n  [1/3] Single-score rubric...")
    single_scores = []
    for t in [traces[0], traces[5]]:  # good Tesla vs hallucinated Tesla
        result = judge_single_score(t)
        single_scores.append(result)
        tags = tag_lookup.get(t.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"
        print(f"    {t.trace_id} ({quality}): score={result.score} — {result.reasoning[:60]}")
        time.sleep(WAIT)

    # Pattern 2: Pairwise — good vs hallucination
    print("\n  [2/3] Pairwise comparison...")
    result = judge_pairwise(traces[0], traces[5])
    pairwise_results = [result]
    print(f"    A={traces[0].trace_id} vs B={traces[5].trace_id}: winner={result.winner}")
    print(f"    Reasoning: {result.reasoning[:80]}")
    time.sleep(WAIT)

    # Pattern 3: Multi-dimension on 1 good + 1 bad
    print("\n  [3/3] Multi-dimension scoring...")
    multi_dim_results = []
    for t in [traces[0], traces[7]]:  # good Tesla vs contradiction SpaceX
        result = judge_multi_dimension(t)
        multi_dim_results.append(result)
        tags = tag_lookup.get(t.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"
        print(f"    {t.trace_id} ({quality}): faith={result.faithfulness} compl={result.completeness} conci={result.conciseness}")
        print(f"      {result.reasoning[:70]}")
        time.sleep(WAIT)

    # --- Phase 2: Full run if Phase 1 succeeded ---
    phase1_ok = any(s.score > 0 for s in single_scores)

    if phase1_ok:
        print(f"\n{'=' * 60}")
        print("PHASE 2: FULL EVALUATION (remaining traces + calibration)")
        print("=" * 60)

        # Single-score on remaining traces
        print("\n  Single-score on remaining 6 traces...")
        evaluated_ids = {s.trace_id for s in single_scores}
        for t in traces:
            if t.trace_id in evaluated_ids:
                continue
            result = judge_single_score(t)
            single_scores.append(result)
            tags = tag_lookup.get(t.trace_id, [])
            quality = "BAD" if "bad" in tags else "GOOD"
            print(f"    {t.trace_id} ({quality}): score={result.score}")
            time.sleep(WAIT)

        # More pairwise comparisons
        print("\n  Additional pairwise comparisons...")
        extra_pairs = [
            (traces[1], traces[6]),  # Mindfulness: good vs omission
            (traces[3], traces[7]),  # SpaceX: good vs contradiction
        ]
        for a, b in extra_pairs:
            result = judge_pairwise(a, b)
            pairwise_results.append(result)
            print(f"    {a.trace_id} vs {b.trace_id}: winner={result.winner}")
            time.sleep(WAIT)

        # Multi-dimension on remaining key traces
        print("\n  Multi-dimension on remaining key traces...")
        evaluated_ids = {m.trace_id for m in multi_dim_results}
        for t in [traces[3], traces[5], traces[6]]:  # SpaceX good, halluc, omission
            if t.trace_id in evaluated_ids:
                continue
            result = judge_multi_dimension(t)
            multi_dim_results.append(result)
            tags = tag_lookup.get(t.trace_id, [])
            quality = "BAD" if "bad" in tags else "GOOD"
            print(f"    {t.trace_id} ({quality}): faith={result.faithfulness} compl={result.completeness} conci={result.conciseness}")
            time.sleep(WAIT)

        # Calibration: 3 runs on trace_001
        print("\n  Calibration — scoring trace_001 three times...")
        cal_result = judge_calibration(traces[0], runs=3)
        calibration_results = [cal_result]
        print(f"    scores={cal_result.scores} mean={cal_result.mean} var={cal_result.variance}")
    else:
        calibration_results = []
        print("\n  Phase 1 calls failed — skipping Phase 2.")
        print("  Your API rate limit may be exhausted. Try again in a few minutes.")

    print("\n")
    print_results(traces, single_scores, pairwise_results, multi_dim_results, calibration_results)
