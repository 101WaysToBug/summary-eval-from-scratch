# LLM Eval for Summarisation

A hands-on, 6-module course that teaches you how to evaluate LLM-generated summaries — from basic lexical metrics to LLM-as-a-judge pipelines.

Every module is a single, runnable Python file. No notebooks, no frameworks — just code you can read top-to-bottom.

## What you'll learn

| Module | File | What it covers |
|--------|------|----------------|
| 1 | `module_1_traces.py` | **Evaluation traces** — the data structure behind every eval. 8 sample traces (5 good, 3 intentionally bad: hallucination, omission, contradiction). |
| 2 | `module_2_reference_metrics.py` | **ROUGE & BERTScore** — reference-based metrics that compare generated summaries against gold references. Teaches when lexical overlap (ROUGE) and semantic similarity (BERTScore) break down. |
| 3 | `module_3_reference_free.py` | **Reference-free binary metrics** — coherence, relevance, fluency, and consistency checks that only need the source document. How production eval actually works. |
| 4 | `module_4_failure_modes.py` | **Failure mode detectors** — targeted detectors for hallucination, omission, contradiction, redundancy, and over-extraction, each with severity scoring. |
| 5 | `module_5_llm_judge.py` | **LLM-as-a-judge** — three judge patterns (single-score rubric, pairwise comparison, multi-dimension scoring) plus calibration. Uses Claude Haiku. |
| 6 | `module_6_dashboard.py` | **Evaluation dashboard** — runs all metrics from Modules 2–5 on any trace set and outputs a combined terminal report. |

## Key ideas

- **Reference-based metrics have blind spots.** ROUGE gives moderate scores to hallucinated summaries that share vocabulary with the source. BERTScore rates contradictions as "semantically similar" because they discuss the same topic.
- **Heuristic detectors are fast but shallow.** They catch obvious failures (novel entities, sentiment flips) but miss subtle ones. Use them as cheap filters, not final verdicts.
- **LLM judges are the most capable evaluators** but cost money, are slower, and need calibration. The multi-dimension pattern (faithfulness / completeness / conciseness) is the most actionable — it tells you *what* to fix.
- **Layer your eval pipeline:** heuristics first (instant, free), LLM judge second (accurate, costly).

## Setup

```bash
pip install -r requirements.txt
```

Module 5 and the LLM judge in Module 6 require an Anthropic API key:

```bash
export ANTHROPIC_API_KEY="your-key"
```

## Running

Each module runs independently:

```bash
python module_1_traces.py          # inspect the 8 sample traces
python module_2_reference_metrics.py  # ROUGE + BERTScore
python module_3_reference_free.py     # binary pass/fail metrics
python module_4_failure_modes.py      # failure detectors with severity
python module_5_llm_judge.py          # LLM-as-a-judge (needs API key)
python module_6_dashboard.py          # full pipeline dashboard
python module_6_dashboard.py --no-judge  # skip LLM calls
```

## Requirements

- Python 3.10+
- ~2 GB disk for the `roberta-large` model (downloaded on first BERTScore run)
- Anthropic API key (for Modules 5–6)
