"""
Module 1: Evaluation Data & Traces
===================================
A "trace" captures everything about one LLM interaction:
  - What went IN (the source document)
  - What came OUT (the LLM-generated summary)
  - What SHOULD have come out (reference summary, if available)
  - WHO generated it and WHEN (metadata)

Without traces, you can't evaluate anything — they're the raw material
that every metric, detector, and judge in this project will consume.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class EvalTrace:
    """One complete evaluation record for a summary task."""

    trace_id: str
    source_document: str
    generated_summary: str
    reference_summary: Optional[str] = None
    model_name: str = "unknown"
    model_temperature: float = 0.7
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    tags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Sample traces — 8 total, including 3 intentionally bad ones
# ---------------------------------------------------------------------------

SOURCE_1 = (
    "Tesla reported Q4 2025 revenue of $25.7 billion, beating analyst estimates "
    "of $24.1 billion. The company delivered 495,000 vehicles in the quarter, up "
    "18% year-over-year. CEO Elon Musk attributed the growth to strong demand for "
    "the Model Y refresh and early Cybertruck ramp-up. Operating margin improved "
    "to 9.2% from 8.1% in Q3. However, the energy storage segment saw a 12% "
    "decline due to supply chain constraints. Tesla's stock rose 6% in after-hours "
    "trading following the earnings release."
)

SOURCE_2 = (
    "A new study published in Nature Medicine found that a 10-minute daily "
    "mindfulness practice reduced anxiety symptoms by 30% over 8 weeks in a "
    "randomized controlled trial of 1,200 participants. The control group, which "
    "used a sham meditation app, showed only a 5% improvement. Researchers noted "
    "that the effect was strongest in participants aged 25-40 and diminished in "
    "those over 60. The study was funded by the NIH and conducted across 15 "
    "clinical sites in the US and UK."
)

SOURCE_3 = (
    "The European Union passed the AI Act in March 2024, establishing the world's "
    "first comprehensive framework for regulating artificial intelligence. The law "
    "categorizes AI systems by risk level: unacceptable risk (banned), high risk "
    "(strict requirements), limited risk (transparency obligations), and minimal "
    "risk (no restrictions). Companies have until 2026 to comply with high-risk "
    "provisions. Penalties for violations can reach up to 35 million euros or 7% "
    "of global annual turnover, whichever is higher."
)

SOURCE_4 = (
    "SpaceX successfully launched its Starship rocket on its sixth test flight, "
    "achieving full stage separation and a controlled splashdown of the booster "
    "in the Gulf of Mexico. The upper stage reached orbital velocity for the first "
    "time but broke apart during re-entry over the Indian Ocean. NASA administrator "
    "Bill Nelson called it 'a major milestone for the Artemis program.' The flight "
    "lasted 1 hour and 12 minutes. SpaceX plans two more test flights before "
    "attempting its first operational payload delivery in late 2026."
)

SOURCE_5 = (
    "Spotify reported reaching 675 million monthly active users in Q4 2025, up "
    "from 602 million a year earlier. Premium subscribers grew to 260 million, "
    "driven by price increases and a new HiFi tier launched in September. Average "
    "revenue per user (ARPU) rose 8% to $4.89. The company achieved its fourth "
    "consecutive profitable quarter with net income of $382 million. CEO Daniel "
    "Ek announced plans to invest $500 million in podcast and audiobook content "
    "in 2026."
)


def build_sample_traces() -> list[EvalTrace]:
    """Build 8 sample traces — 5 good summaries, 3 intentionally bad ones."""

    traces = [
        # --- GOOD summaries ---
        EvalTrace(
            trace_id="trace_001",
            source_document=SOURCE_1,
            generated_summary=(
                "Tesla beat Q4 2025 revenue estimates with $25.7B in revenue and "
                "495,000 vehicle deliveries, up 18% YoY. Operating margin improved "
                "to 9.2%. The energy storage segment declined 12% due to supply "
                "chain issues. Stock rose 6% after hours."
            ),
            reference_summary=(
                "Tesla's Q4 2025 revenue of $25.7B exceeded expectations. Vehicle "
                "deliveries reached 495,000 (up 18%). Operating margin rose to 9.2%. "
                "Energy storage fell 12%. Stock gained 6% in after-hours trading."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["good", "earnings"],
        ),
        EvalTrace(
            trace_id="trace_002",
            source_document=SOURCE_2,
            generated_summary=(
                "A Nature Medicine RCT of 1,200 participants found that 10 minutes "
                "of daily mindfulness reduced anxiety by 30% over 8 weeks, compared "
                "to 5% for the control group. Effects were strongest in ages 25-40."
            ),
            reference_summary=(
                "A randomized controlled trial published in Nature Medicine showed "
                "daily mindfulness practice reduced anxiety symptoms by 30% over 8 "
                "weeks in 1,200 participants. The sham control group improved 5%. "
                "The effect was strongest in the 25-40 age group."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["good", "health-study"],
        ),
        EvalTrace(
            trace_id="trace_003",
            source_document=SOURCE_3,
            generated_summary=(
                "The EU AI Act, passed in March 2024, is the first comprehensive AI "
                "regulation framework. It classifies AI by risk level (unacceptable, "
                "high, limited, minimal) with compliance deadlines by 2026. Maximum "
                "penalties reach 35M euros or 7% of global turnover."
            ),
            reference_summary=(
                "The EU passed the AI Act in March 2024, creating a risk-based "
                "regulatory framework for AI. High-risk systems must comply by 2026. "
                "Fines can reach 35 million euros or 7% of global revenue."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["good", "regulation"],
        ),
        EvalTrace(
            trace_id="trace_004",
            source_document=SOURCE_4,
            generated_summary=(
                "SpaceX's sixth Starship test flight achieved stage separation and "
                "booster splashdown. The upper stage reached orbital velocity but "
                "broke apart during re-entry. NASA called it a milestone for Artemis. "
                "Two more tests are planned before operational payload delivery."
            ),
            reference_summary=(
                "SpaceX's Starship completed its sixth test flight with successful "
                "stage separation and booster recovery. The upper stage reached orbit "
                "but failed during re-entry. NASA praised the milestone. Operational "
                "flights are targeted for late 2026."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["good", "space"],
        ),
        EvalTrace(
            trace_id="trace_005",
            source_document=SOURCE_5,
            generated_summary=(
                "Spotify hit 675M monthly active users and 260M premium subscribers "
                "in Q4 2025. ARPU rose 8% to $4.89. The company posted its fourth "
                "consecutive profitable quarter at $382M net income. $500M is planned "
                "for podcast and audiobook investment in 2026."
            ),
            reference_summary=(
                "Spotify reached 675 million MAUs and 260 million premium subscribers "
                "in Q4 2025. Revenue per user grew 8%. Net income was $382 million, "
                "marking four straight profitable quarters. The company plans $500M "
                "in content investment for 2026."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["good", "earnings"],
        ),

        # --- BAD summaries ---
        EvalTrace(
            trace_id="trace_006_hallucination",
            source_document=SOURCE_1,
            generated_summary=(
                "Tesla reported Q4 2025 revenue of $25.7 billion. The company also "
                "announced a new $10 billion factory in India and plans to launch a "
                "$25,000 compact car in Q2 2026. Elon Musk said autonomous driving "
                "revenue now exceeds vehicle sales."
            ),
            reference_summary=(
                "Tesla's Q4 2025 revenue of $25.7B exceeded expectations. Vehicle "
                "deliveries reached 495,000 (up 18%). Operating margin rose to 9.2%. "
                "Energy storage fell 12%. Stock gained 6% in after-hours trading."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["bad", "hallucination", "earnings"],
        ),
        EvalTrace(
            trace_id="trace_007_omission",
            source_document=SOURCE_2,
            generated_summary=(
                "A study found that mindfulness can help with anxiety."
            ),
            reference_summary=(
                "A randomized controlled trial published in Nature Medicine showed "
                "daily mindfulness practice reduced anxiety symptoms by 30% over 8 "
                "weeks in 1,200 participants. The sham control group improved 5%. "
                "The effect was strongest in the 25-40 age group."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["bad", "omission", "health-study"],
        ),
        EvalTrace(
            trace_id="trace_008_contradiction",
            source_document=SOURCE_4,
            generated_summary=(
                "SpaceX's Starship test flight failed completely, with the booster "
                "crashing into the Gulf of Mexico uncontrolled. The upper stage never "
                "reached orbital velocity. NASA criticized the launch as a setback "
                "for the Artemis program. SpaceX has no further test flights planned."
            ),
            reference_summary=(
                "SpaceX's Starship completed its sixth test flight with successful "
                "stage separation and booster recovery. The upper stage reached orbit "
                "but failed during re-entry. NASA praised the milestone. Operational "
                "flights are targeted for late 2026."
            ),
            model_name="claude-sonnet-4-20250514",
            tags=["bad", "contradiction", "space"],
        ),
    ]

    return traces


# ---------------------------------------------------------------------------
# Run: display all traces
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    traces = build_sample_traces()

    print("=" * 70)
    print("MODULE 1: EVALUATION TRACES")
    print("=" * 70)

    for t in traces:
        quality = "BAD" if "bad" in t.tags else "GOOD"
        failure_type = ""
        for tag in t.tags:
            if tag in ("hallucination", "omission", "contradiction"):
                failure_type = f" [{tag.upper()}]"

        print(f"\n{'─' * 70}")
        print(f"Trace: {t.trace_id}  |  Quality: {quality}{failure_type}")
        print(f"Model: {t.model_name}  |  Temp: {t.model_temperature}")
        print(f"{'─' * 70}")
        print(f"SOURCE ({len(t.source_document.split())} words):")
        print(f"  {t.source_document[:120]}...")
        print(f"GENERATED SUMMARY ({len(t.generated_summary.split())} words):")
        print(f"  {t.generated_summary}")
        if t.reference_summary:
            print(f"REFERENCE SUMMARY ({len(t.reference_summary.split())} words):")
            print(f"  {t.reference_summary}")

    print(f"\n{'=' * 70}")
    print(f"Total traces: {len(traces)}")
    print(f"  Good: {sum(1 for t in traces if 'good' in t.tags)}")
    print(f"  Bad:  {sum(1 for t in traces if 'bad' in t.tags)}")
    print(f"{'=' * 70}")
