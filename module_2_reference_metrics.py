"""
Module 2: Reference-Based Metrics
===================================
These metrics compare a generated summary against a known-good reference.

Two families:
  ROUGE  — lexical overlap (do the same WORDS appear?)
  BERTScore — semantic similarity (do they MEAN the same thing?)

Key limitation: you need a reference summary. In production, you often
don't have one — that's why Module 3 exists.
"""

from dataclasses import dataclass
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

# Import traces from Module 1
from module_1_traces import build_sample_traces, EvalTrace


# ---------------------------------------------------------------------------
# Metric result containers
# ---------------------------------------------------------------------------

@dataclass
class RougeResult:
    rouge1_precision: float
    rouge1_recall: float
    rouge1_f1: float
    rouge2_precision: float
    rouge2_recall: float
    rouge2_f1: float
    rougeL_precision: float
    rougeL_recall: float
    rougeL_f1: float


@dataclass
class BertScoreResult:
    precision: float
    recall: float
    f1: float


@dataclass
class ReferenceMetrics:
    trace_id: str
    rouge: RougeResult
    bert: BertScoreResult


# ---------------------------------------------------------------------------
# Compute ROUGE scores
# ---------------------------------------------------------------------------

def compute_rouge(generated: str, reference: str) -> RougeResult:
    """
    ROUGE = Recall-Oriented Understudy for Gisting Evaluation

    - ROUGE-1: unigram overlap (individual words)
    - ROUGE-2: bigram overlap (two-word phrases) — stricter, catches word ORDER
    - ROUGE-L: longest common subsequence — captures sentence structure

    Each has precision (how much of the generated text is relevant),
    recall (how much of the reference is captured), and F1 (balance of both).
    """
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = scorer.score(reference, generated)

    return RougeResult(
        rouge1_precision=scores["rouge1"].precision,
        rouge1_recall=scores["rouge1"].recall,
        rouge1_f1=scores["rouge1"].fmeasure,
        rouge2_precision=scores["rouge2"].precision,
        rouge2_recall=scores["rouge2"].recall,
        rouge2_f1=scores["rouge2"].fmeasure,
        rougeL_precision=scores["rougeL"].precision,
        rougeL_recall=scores["rougeL"].recall,
        rougeL_f1=scores["rougeL"].fmeasure,
    )


# ---------------------------------------------------------------------------
# Compute BERTScore
# ---------------------------------------------------------------------------

def compute_bertscore(
    generated_list: list[str], reference_list: list[str]
) -> list[BertScoreResult]:
    """
    BERTScore uses a pretrained language model (default: roberta-large) to
    compare the MEANING of two texts, not just word overlap.

    It computes token-level cosine similarity between contextual embeddings,
    then aggregates into precision, recall, F1.

    Why it matters: "vehicle deliveries" and "cars shipped" mean the same
    thing but share zero words. ROUGE misses this; BERTScore catches it.
    """
    P, R, F1 = bert_score_fn(
        generated_list,
        reference_list,
        lang="en",
        verbose=False,
        model_type="roberta-large",
    )

    results = []
    for i in range(len(generated_list)):
        results.append(
            BertScoreResult(
                precision=P[i].item(),
                recall=R[i].item(),
                f1=F1[i].item(),
            )
        )
    return results


# ---------------------------------------------------------------------------
# Run all reference-based metrics on traces
# ---------------------------------------------------------------------------

def evaluate_traces(traces: list[EvalTrace]) -> list[ReferenceMetrics]:
    """Run ROUGE + BERTScore on all traces that have a reference summary."""

    # Filter to traces with reference summaries
    valid = [t for t in traces if t.reference_summary is not None]

    # Compute ROUGE per trace
    rouge_results = []
    for t in valid:
        rouge_results.append(compute_rouge(t.generated_summary, t.reference_summary))

    # Compute BERTScore in batch (much faster than one-by-one)
    generated_list = [t.generated_summary for t in valid]
    reference_list = [t.reference_summary for t in valid]
    bert_results = compute_bertscore(generated_list, reference_list)

    # Combine
    metrics = []
    for i, t in enumerate(valid):
        metrics.append(
            ReferenceMetrics(
                trace_id=t.trace_id,
                rouge=rouge_results[i],
                bert=bert_results[i],
            )
        )

    return metrics


# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------

def print_results(traces: list[EvalTrace], metrics: list[ReferenceMetrics]):
    """Print a comparison table of all reference-based metrics."""

    # Build lookup for tags
    tag_lookup = {t.trace_id: t.tags for t in traces}

    print("=" * 90)
    print("MODULE 2: REFERENCE-BASED METRICS")
    print("=" * 90)

    # Header
    print(f"\n{'Trace':<28} {'Quality':<7} {'R1-F1':>6} {'R2-F1':>6} {'RL-F1':>6} {'BERT-F1':>8}")
    print("─" * 90)

    for m in metrics:
        tags = tag_lookup.get(m.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"

        print(
            f"{m.trace_id:<28} {quality:<7} "
            f"{m.rouge.rouge1_f1:>6.3f} "
            f"{m.rouge.rouge2_f1:>6.3f} "
            f"{m.rouge.rougeL_f1:>6.3f} "
            f"{m.bert.f1:>8.3f}"
        )

    # Detailed breakdown for each trace
    print(f"\n{'=' * 90}")
    print("DETAILED BREAKDOWN")
    print("=" * 90)

    for m in metrics:
        tags = tag_lookup.get(m.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"
        failure = [t for t in tags if t in ("hallucination", "omission", "contradiction")]
        label = f" [{failure[0].upper()}]" if failure else ""

        print(f"\n{'─' * 90}")
        print(f"Trace: {m.trace_id}  |  {quality}{label}")
        print(f"{'─' * 90}")
        print(f"  ROUGE-1  P={m.rouge.rouge1_precision:.3f}  R={m.rouge.rouge1_recall:.3f}  F1={m.rouge.rouge1_f1:.3f}")
        print(f"  ROUGE-2  P={m.rouge.rouge2_precision:.3f}  R={m.rouge.rouge2_recall:.3f}  F1={m.rouge.rouge2_f1:.3f}")
        print(f"  ROUGE-L  P={m.rouge.rougeL_precision:.3f}  R={m.rouge.rougeL_recall:.3f}  F1={m.rouge.rougeL_f1:.3f}")
        print(f"  BERT     P={m.bert.precision:.3f}  R={m.bert.recall:.3f}  F1={m.bert.f1:.3f}")

    # Insights
    print(f"\n{'=' * 90}")
    print("WHAT TO NOTICE")
    print("=" * 90)
    print("""
  ROUGE scores:
    > 0.5  = strong overlap with reference (good for summaries)
    0.3-0.5 = moderate overlap
    < 0.3  = poor overlap — either bad summary or heavy paraphrasing

  BERTScore:
    > 0.92 = very similar meaning
    0.85-0.92 = reasonably similar
    < 0.85 = meaningfully different

  KEY BLIND SPOTS TO WATCH FOR:
    - HALLUCINATION trace: ROUGE may still be moderate because it shares
      some words with the reference (e.g., "Tesla", "revenue", "$25.7 billion").
      It doesn't know those other "facts" are made up.
    - OMISSION trace: ROUGE recall will be very low (it missed most of the
      reference), but ROUGE precision might be OK (what it DID say was correct).
    - CONTRADICTION trace: BERTScore may still be moderate because the
      summary discusses the same TOPIC (SpaceX, Starship) even though every
      fact is inverted. Semantic similarity ≠ factual accuracy.
    """)


if __name__ == "__main__":
    traces = build_sample_traces()
    metrics = evaluate_traces(traces)
    print_results(traces, metrics)
