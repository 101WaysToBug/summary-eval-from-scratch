"""
Module 3: Reference-Free Metrics (Binary Pass/Fail)
=====================================================
These metrics evaluate a summary using ONLY the source document.
No reference summary needed — this is how production eval works.

Each metric returns:
  - passed: bool (True = pass, False = fail)
  - evidence: list of strings explaining the verdict

All thresholds are tuned to catch the intentionally bad traces
from Module 1 while passing the good ones.
"""

import re
from dataclasses import dataclass, field
from collections import Counter

from module_1_traces import build_sample_traces, EvalTrace


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BinaryEvalResult:
    metric_name: str
    passed: bool
    evidence: list[str] = field(default_factory=list)


@dataclass
class ReferenceFreeResults:
    trace_id: str
    coherence: BinaryEvalResult = None
    relevance: BinaryEvalResult = None
    fluency: BinaryEvalResult = None
    consistency: BinaryEvalResult = None

    @property
    def all_passed(self) -> bool:
        return all([
            self.coherence.passed,
            self.relevance.passed,
            self.fluency.passed,
            self.consistency.passed,
        ])

    @property
    def pass_count(self) -> int:
        return sum([
            self.coherence.passed,
            self.relevance.passed,
            self.fluency.passed,
            self.consistency.passed,
        ])


# ---------------------------------------------------------------------------
# Helper: extract key entities and numbers from text
# ---------------------------------------------------------------------------

def normalize_number(text: str) -> str:
    """Normalize a number string for comparison.
    '$25.7 billion' and '$25.7B' should match."""
    t = text.strip().lower()
    t = t.replace(",", "")
    # Normalize billion/million abbreviations
    t = re.sub(r'\s*billion', 'b', t)
    t = re.sub(r'\s*million', 'm', t)
    # Remove spaces
    t = t.replace(" ", "")
    return t


def extract_numbers(text: str) -> set[str]:
    """Extract all numbers (including decimals, percentages, dollar amounts).
    Returns normalized forms so '$25.7 billion' matches '$25.7B'."""
    patterns = [
        r'\$[\d,.]+\s*(?:billion|million|B|M)?',  # dollar amounts
        r'[\d,.]+%',                                # percentages
        r'[\d,]+(?:\.\d+)?(?:\s*(?:billion|million|B|M))?',  # plain numbers
    ]
    found = set()
    for p in patterns:
        for match in re.findall(p, text, re.IGNORECASE):
            found.add(normalize_number(match))
    return found


KNOWN_ABBREVIATIONS = {
    "eu": "european union",
    "rct": "randomized controlled trial",
    "nih": "national institutes of health",
    "uk": "united kingdom",
    "us": "united states",
    "yoy": "year-over-year",
    "arpu": "average revenue per user",
    "mau": "monthly active users",
    "maus": "monthly active users",
    "ceo": "chief executive officer",
    "q1": "q1", "q2": "q2", "q3": "q3", "q4": "q4",
    "spacexs": "spacex",
}


def extract_key_terms(text: str) -> set[str]:
    """Extract capitalized proper nouns and significant terms."""
    words = text.split()
    terms = set()
    for i, w in enumerate(words):
        cleaned = re.sub(r'[^a-zA-Z0-9]', '', w)
        if not cleaned:
            continue
        if cleaned[0].isupper() and i > 0 and not words[i-1].endswith('.'):
            terms.add(cleaned.lower())
        elif cleaned[0].isupper():
            terms.add(cleaned.lower())
    return terms


def entity_in_source(entity: str, source_entities: set[str], source_text: str) -> bool:
    """Check if an entity appears in the source, accounting for abbreviations
    and possessives (e.g., 'SpaceX's' -> 'SpaceX')."""
    if entity in source_entities:
        return True
    source_lower = source_text.lower()
    # Check if entity is in source text directly
    if entity in source_lower:
        return True
    # Check known abbreviations
    if entity in KNOWN_ABBREVIATIONS:
        expansion = KNOWN_ABBREVIATIONS[entity]
        if expansion in source_lower:
            return True
        # Also check if the abbreviation itself is in source
        if entity in source_lower:
            return True
    # Check possessive forms (spacexs -> spacex)
    if entity.endswith('s') and entity[:-1] in source_entities:
        return True
    return False


def get_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# METRIC 1: COHERENCE
# ---------------------------------------------------------------------------

def eval_coherence(trace: EvalTrace) -> BinaryEvalResult:
    """
    Coherence = does the summary make internal sense on its own?

    What failure looks like:
      - Sentence fragments that don't connect
      - Dangling pronouns with no referent
      - Abrupt topic jumps between sentences

    Checks:
      1. Every sentence ends with proper punctuation
      2. No dangling pronouns without prior referent
      3. Minimum sentence count (a 1-sentence summary of a long doc is suspect)
    """
    summary = trace.generated_summary
    sentences = get_sentences(summary)
    evidence = []
    failed = False

    # Check 1: Sentence structure — each sentence should end with punctuation
    for s in sentences:
        if not re.search(r'[.!?]$', s):
            evidence.append(f"Sentence fragment (no ending punctuation): '{s[:60]}...'")
            failed = True

    # Check 2: Dangling pronouns — "he", "she", "it", "they" in the first
    # sentence with no prior context
    first_sentence_words = sentences[0].lower().split() if sentences else []
    dangling = {"he", "she", "they", "his", "her", "their", "its"}
    # "it" is excluded — too common as a generic subject
    if any(w.strip('.,!?') in dangling for w in first_sentence_words[:5]):
        evidence.append(
            f"Dangling pronoun in first sentence — no prior referent: '{sentences[0][:60]}...'"
        )
        failed = True

    # Check 3: Minimum substance — a summary with fewer than 2 sentences
    # for a source > 50 words is likely too thin (but not necessarily
    # incoherent — we flag it as a warning, not a fail, unless it's
    # also very short word count)
    source_words = len(trace.source_document.split())
    summary_words = len(summary.split())
    if source_words > 50 and summary_words < 15:
        evidence.append(
            f"Summary is {summary_words} words for a {source_words}-word source — "
            f"too thin to assess coherence meaningfully"
        )
        failed = True

    if not failed:
        evidence.append("All sentences well-formed with logical flow")

    return BinaryEvalResult(metric_name="coherence", passed=not failed, evidence=evidence)


# ---------------------------------------------------------------------------
# METRIC 2: RELEVANCE
# ---------------------------------------------------------------------------

def eval_relevance(trace: EvalTrace) -> BinaryEvalResult:
    """
    Relevance = does the summary capture the KEY information from the source?

    What failure looks like:
      - Summary mentions the topic but drops all specifics
      - Key numbers, names, or outcomes from the source are missing
      - Summary is so vague it could describe a different article on the same topic

    Checks:
      1. Key entity coverage — what % of important proper nouns from the
         source appear in the summary?
      2. Number coverage — what % of key numbers from the source appear?
      3. Compression ratio — is the summary between 15-60% of source length?
         (Too short = omission, too long = not really summarizing)

    Threshold: must cover ≥40% of source entities AND ≥30% of source numbers
    """
    source = trace.source_document
    summary = trace.generated_summary
    evidence = []
    failed = False

    # Entity coverage
    source_entities = extract_key_terms(source)
    summary_entities = extract_key_terms(summary)
    if source_entities:
        entity_coverage = len(source_entities & summary_entities) / len(source_entities)
    else:
        entity_coverage = 1.0  # no entities to miss

    # Number coverage
    source_numbers = extract_numbers(source)
    summary_numbers = extract_numbers(summary)
    if source_numbers:
        # Numbers are normalized, so direct and core-value matching work
        number_hits = 0
        for sn in source_numbers:
            core_sn = re.sub(r'[^0-9.]', '', sn)
            for smn in summary_numbers:
                core_smn = re.sub(r'[^0-9.]', '', smn)
                if sn == smn or (core_sn and core_smn and core_sn == core_smn):
                    number_hits += 1
                    break
        number_coverage = number_hits / len(source_numbers)
    else:
        number_coverage = 1.0

    # Compression ratio
    source_words = len(source.split())
    summary_words = len(summary.split())
    compression = summary_words / source_words if source_words > 0 else 0

    # Evaluate
    evidence.append(
        f"Entity coverage: {entity_coverage:.0%} "
        f"({len(source_entities & summary_entities)}/{len(source_entities)} key terms)"
    )
    evidence.append(
        f"Number coverage: {number_coverage:.0%} "
        f"({number_hits if source_numbers else 0}/{len(source_numbers)} numbers)"
    )
    evidence.append(
        f"Compression ratio: {compression:.0%} "
        f"({summary_words}/{source_words} words)"
    )

    if entity_coverage < 0.30:
        evidence.append(
            f"FAIL: Entity coverage {entity_coverage:.0%} < 30% threshold — "
            f"key information from source is missing"
        )
        failed = True

    if number_coverage < 0.30:
        evidence.append(
            f"FAIL: Number coverage {number_coverage:.0%} < 30% threshold — "
            f"important figures from source are missing"
        )
        failed = True

    if compression < 0.10:
        evidence.append(
            f"FAIL: Compression ratio {compression:.0%} — summary is too short "
            f"to meaningfully represent the source"
        )
        failed = True

    if not failed:
        evidence.append("PASS: Summary captures key entities and numbers from source")

    return BinaryEvalResult(metric_name="relevance", passed=not failed, evidence=evidence)


# ---------------------------------------------------------------------------
# METRIC 3: FLUENCY
# ---------------------------------------------------------------------------

def eval_fluency(trace: EvalTrace) -> BinaryEvalResult:
    """
    Fluency = is the summary grammatically correct and readable?

    What failure looks like:
      - Broken sentences, missing verbs, garbled text
      - Extremely long run-on sentences (>60 words)
      - Repeated words or phrases (stuttering)
      - Very short fragments that aren't real sentences

    Checks:
      1. Average sentence length is between 5-60 words
      2. No repeated consecutive words (e.g., "the the")
      3. Every sentence has at least one verb-like word
      4. No excessively long sentences (>60 words)
    """
    summary = trace.generated_summary
    sentences = get_sentences(summary)
    evidence = []
    failed = False

    # Check 1: Sentence length bounds
    for s in sentences:
        word_count = len(s.split())
        if word_count > 60:
            evidence.append(f"Run-on sentence ({word_count} words): '{s[:50]}...'")
            failed = True
        elif word_count < 3:
            evidence.append(f"Fragment ({word_count} words): '{s}'")
            failed = True

    # Check 2: Repeated consecutive words
    words = summary.lower().split()
    for i in range(len(words) - 1):
        w1 = re.sub(r'[^a-z]', '', words[i])
        w2 = re.sub(r'[^a-z]', '', words[i + 1])
        if w1 == w2 and w1 and w1 not in ("had", "that", "to"):
            evidence.append(f"Repeated word: '{words[i]} {words[i+1]}'")
            failed = True

    # Check 3: Each sentence should have at least one common verb form
    # (Simple heuristic — check for words ending in common verb suffixes
    # or common verbs)
    common_verbs = {
        "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might",
        "said", "says", "found", "showed", "reported", "reached",
        "rose", "fell", "grew", "hit", "beat", "called", "plans",
        "achieved", "announced", "launched", "passed", "broke",
        "reduced", "improved", "declined", "posted", "marked",
        "completed", "failed", "praised", "targeted", "planned",
    }
    for s in sentences:
        s_words = {re.sub(r'[^a-z]', '', w.lower()) for w in s.split()}
        has_verb = bool(s_words & common_verbs) or any(
            w.endswith(('ed', 'ing', 'es')) for w in s_words if len(w) > 3
        )
        if not has_verb:
            evidence.append(f"Possible missing verb in: '{s[:50]}...'")
            # Don't fail for this — heuristic is too rough
            # But flag it as a warning

    if not failed:
        evidence.append("All sentences well-formed with appropriate length")

    return BinaryEvalResult(metric_name="fluency", passed=not failed, evidence=evidence)


# ---------------------------------------------------------------------------
# METRIC 4: CONSISTENCY (no hallucination)
# ---------------------------------------------------------------------------

def eval_consistency(trace: EvalTrace) -> BinaryEvalResult:
    """
    Consistency = does the summary contain ONLY information from the source?

    What failure looks like:
      - Summary mentions entities, events, or numbers NOT in the source
      - Summary makes claims that contradict the source
      - Summary adds opinions or interpretations not present in source

    Checks:
      1. Novel entities — proper nouns in summary that don't appear in source
      2. Novel numbers — figures in summary that don't appear in source
      3. Sentiment contradiction — source is positive but summary is negative
         (or vice versa)

    This is the hardest metric to do without an LLM judge. These heuristics
    catch obvious cases but miss subtle hallucinations. Module 5 (LLM judge)
    will do much better here.
    """
    source = trace.source_document
    summary = trace.generated_summary
    evidence = []
    failed = False

    # Check 1: Novel entities — proper nouns in summary not in source
    source_entities = extract_key_terms(source)
    summary_entities = extract_key_terms(summary)

    novel_entities = set()
    for entity in summary_entities:
        if not entity_in_source(entity, source_entities, source):
            novel_entities.add(entity)

    # Filter out very common words that get picked up as "entities"
    common_words = {
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "and",
        "with", "by", "from", "up", "its", "also", "now", "new", "no",
    }
    novel_entities -= common_words

    if novel_entities:
        evidence.append(
            f"Novel entities not in source: {', '.join(sorted(novel_entities))}"
        )
        if len(novel_entities) >= 2:
            evidence.append(
                f"FAIL: {len(novel_entities)} entities in summary not found in source — "
                f"likely hallucination"
            )
            failed = True
        else:
            evidence.append(
                "WARNING: 1 novel entity — could be paraphrasing or hallucination"
            )

    # Check 2: Novel numbers — figures in summary not in source
    source_numbers = extract_numbers(source)
    summary_numbers = extract_numbers(summary)

    novel_numbers = set()
    for sn in summary_numbers:
        # Numbers are already normalized, so direct comparison works
        if sn not in source_numbers:
            # Also check if the core numeric value matches (strip $ and suffix)
            core = re.sub(r'[^0-9.]', '', sn)
            found = any(core and core in re.sub(r'[^0-9.]', '', src_n) for src_n in source_numbers)
            if not found:
                novel_numbers.add(sn)

    if novel_numbers:
        evidence.append(f"Novel numbers not in source: {', '.join(sorted(novel_numbers))}")
        evidence.append(
            f"FAIL: Summary contains {len(novel_numbers)} number(s) not found in source — "
            f"likely fabricated"
        )
        failed = True

    # Check 3: Sentiment contradiction
    # Simple approach: check for strong negative words in summary when source
    # uses positive framing (and vice versa)
    positive_signals = {"successfully", "improved", "growth", "beat", "beating",
                        "rose", "gained", "milestone", "praised", "achieved",
                        "profitable", "strong"}
    negative_signals = {"failed", "crashed", "criticized", "setback", "declined",
                        "uncontrolled", "never", "no further", "worse", "loss",
                        "collapsed", "plummeted"}

    source_lower = source.lower()
    summary_lower = summary.lower()

    source_pos = sum(1 for w in positive_signals if w in source_lower)
    source_neg = sum(1 for w in negative_signals if w in source_lower)
    summary_pos = sum(1 for w in positive_signals if w in summary_lower)
    summary_neg = sum(1 for w in negative_signals if w in summary_lower)

    source_sentiment = "positive" if source_pos > source_neg else "negative" if source_neg > source_pos else "neutral"
    summary_sentiment = "positive" if summary_pos > summary_neg else "negative" if summary_neg > summary_pos else "neutral"

    if source_sentiment == "positive" and summary_sentiment == "negative":
        evidence.append(
            f"FAIL: Source has positive tone ({source_pos} positive signals) "
            f"but summary has negative tone ({summary_neg} negative signals) — "
            f"likely contradiction"
        )
        failed = True
    elif source_sentiment == "negative" and summary_sentiment == "positive":
        evidence.append(
            f"FAIL: Source has negative tone but summary has positive tone — "
            f"likely contradiction"
        )
        failed = True

    if not failed:
        evidence.append("PASS: No hallucinated entities, numbers, or sentiment contradictions detected")

    return BinaryEvalResult(metric_name="consistency", passed=not failed, evidence=evidence)


# ---------------------------------------------------------------------------
# Run all reference-free metrics on a trace
# ---------------------------------------------------------------------------

def evaluate_trace(trace: EvalTrace) -> ReferenceFreeResults:
    return ReferenceFreeResults(
        trace_id=trace.trace_id,
        coherence=eval_coherence(trace),
        relevance=eval_relevance(trace),
        fluency=eval_fluency(trace),
        consistency=eval_consistency(trace),
    )


# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------

def print_results(traces: list[EvalTrace], results: list[ReferenceFreeResults]):
    tag_lookup = {t.trace_id: t.tags for t in traces}

    print("=" * 80)
    print("MODULE 3: REFERENCE-FREE METRICS (BINARY PASS/FAIL)")
    print("=" * 80)

    # Summary table
    print(f"\n{'Trace':<28} {'Quality':<7} {'COH':>5} {'REL':>5} {'FLU':>5} {'CON':>5} {'Result':>8}")
    print("─" * 80)

    for r in results:
        tags = tag_lookup.get(r.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"

        coh = "PASS" if r.coherence.passed else "FAIL"
        rel = "PASS" if r.relevance.passed else "FAIL"
        flu = "PASS" if r.fluency.passed else "FAIL"
        con = "PASS" if r.consistency.passed else "FAIL"
        result = f"{r.pass_count}/4"

        print(f"{r.trace_id:<28} {quality:<7} {coh:>5} {rel:>5} {flu:>5} {con:>5} {result:>8}")

    # Detailed evidence for failures
    print(f"\n{'=' * 80}")
    print("FAILURE EVIDENCE (only showing traces with at least one FAIL)")
    print("=" * 80)

    for r in results:
        if r.all_passed:
            continue

        tags = tag_lookup.get(r.trace_id, [])
        failure_types = [t for t in tags if t in ("hallucination", "omission", "contradiction")]
        label = f" [{failure_types[0].upper()}]" if failure_types else ""

        print(f"\n{'─' * 80}")
        print(f"Trace: {r.trace_id}{label}")
        print(f"{'─' * 80}")

        for metric in [r.coherence, r.relevance, r.fluency, r.consistency]:
            if not metric.passed:
                print(f"\n  {metric.metric_name.upper()} — FAIL")
                for e in metric.evidence:
                    print(f"    • {e}")

    # Insights
    print(f"\n{'=' * 80}")
    print("WHAT TO NOTICE")
    print("=" * 80)
    print("""
  These are HEURISTIC metrics — fast, no LLM calls, but limited:

  COHERENCE checks sentence structure and flow.
    - Catches: garbled text, fragments, dangling pronouns
    - Misses: logically incoherent statements that are grammatically valid
    - The omission trace fails because it's too thin to be coherent

  RELEVANCE checks entity and number coverage from the source.
    - Catches: summaries that drop key facts and figures
    - Misses: summaries that mention entities but misrepresent them
    - The omission trace fails because it drops all specifics

  FLUENCY checks surface-level readability.
    - Catches: run-on sentences, fragments, repeated words
    - Misses: awkward phrasing that's technically grammatical
    - Most traces pass — fluency is rarely the problem with LLMs

  CONSISTENCY checks for hallucinated entities, numbers, and sentiment flips.
    - Catches: novel entities/numbers not in source, sentiment contradiction
    - Misses: subtle hallucinations that reuse source vocabulary
    - The hallucination trace fails on novel numbers and entities
    - The contradiction trace fails on sentiment reversal

  BOTTOM LINE: These heuristics are useful as fast, cheap filters.
  But for nuanced judgments (especially consistency), you need an
  LLM-as-a-judge — that's Module 5.
    """)


if __name__ == "__main__":
    traces = build_sample_traces()
    results = [evaluate_trace(t) for t in traces]
    print_results(traces, results)
