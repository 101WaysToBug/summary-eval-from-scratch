"""
Module 4: Failure Mode Detection
==================================
Each detector is a specialist — it looks for ONE specific type of failure
and returns:
  - detected: bool (True = this failure was found)
  - severity: float 0-1 (how bad is it)
  - evidence: list of strings (which sentence(s) triggered the detection)

Unlike Module 3's general health checks, these are targeted alarms.
In production, you route each failure type to a different remediation
strategy (re-prompt, add context, change model, etc.).
"""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from module_1_traces import build_sample_traces, EvalTrace
from module_3_reference_free import (
    extract_numbers,
    extract_key_terms,
    entity_in_source,
    get_sentences,
    normalize_number,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class FailureDetection:
    failure_type: str
    detected: bool
    severity: float  # 0.0 = not detected, 0.1-0.3 = minor, 0.4-0.7 = moderate, 0.8-1.0 = severe
    evidence: list[str] = field(default_factory=list)


@dataclass
class FailureModeResults:
    trace_id: str
    hallucination: FailureDetection = None
    omission: FailureDetection = None
    contradiction: FailureDetection = None
    redundancy: FailureDetection = None
    over_extraction: FailureDetection = None

    @property
    def failures_detected(self) -> list[str]:
        results = []
        for name in ["hallucination", "omission", "contradiction", "redundancy", "over_extraction"]:
            det = getattr(self, name)
            if det and det.detected:
                results.append(name)
        return results


# ---------------------------------------------------------------------------
# DETECTOR 1: HALLUCINATION
# ---------------------------------------------------------------------------

def detect_hallucination(trace: EvalTrace) -> FailureDetection:
    """
    Hallucination = the summary states things NOT in the source document.

    Strategy: For each sentence in the summary, check if it introduces
    entities or numbers that don't exist anywhere in the source. A single
    hallucinated fact is enough to flag the entire summary.

    Severity scales with how many sentences contain novel claims.
    """
    source = trace.source_document
    summary = trace.generated_summary
    source_entities = extract_key_terms(source)
    source_numbers = extract_numbers(source)
    summary_sentences = get_sentences(summary)

    flagged_sentences = []

    for sentence in summary_sentences:
        sentence_entities = extract_key_terms(sentence)
        sentence_numbers = extract_numbers(sentence)

        # Check for novel entities
        novel_entities = []
        for entity in sentence_entities:
            if not entity_in_source(entity, source_entities, source):
                # Filter common English words that get picked up as entities
                if entity not in {"the", "a", "an", "it", "its", "also", "new",
                                  "however", "maximum", "total", "overall", "first"}:
                    novel_entities.append(entity)

        # Check for novel numbers
        novel_numbers = []
        for num in sentence_numbers:
            if num not in source_numbers:
                core = re.sub(r'[^0-9.]', '', num)
                if not any(core and core == re.sub(r'[^0-9.]', '', sn) for sn in source_numbers):
                    novel_numbers.append(num)

        if novel_entities or novel_numbers:
            reasons = []
            if novel_entities:
                reasons.append(f"novel entities: {', '.join(novel_entities)}")
            if novel_numbers:
                reasons.append(f"novel numbers: {', '.join(novel_numbers)}")
            flagged_sentences.append(
                f"'{sentence[:80]}...' — {'; '.join(reasons)}"
            )

    if flagged_sentences:
        severity = min(1.0, len(flagged_sentences) / len(summary_sentences))
        return FailureDetection(
            failure_type="hallucination",
            detected=True,
            severity=round(severity, 2),
            evidence=flagged_sentences,
        )

    return FailureDetection(
        failure_type="hallucination",
        detected=False,
        severity=0.0,
        evidence=["No novel entities or numbers detected in any sentence"],
    )


# ---------------------------------------------------------------------------
# DETECTOR 2: OMISSION
# ---------------------------------------------------------------------------

def detect_omission(trace: EvalTrace) -> FailureDetection:
    """
    Omission = the summary drops critical information from the source.

    Strategy: Extract the "key facts" from the source (entities + numbers +
    the sentences they appear in), then check what fraction of these key
    facts appear in the summary. If coverage is below threshold, flag
    which specific facts were dropped.

    We consider a source sentence "critical" if it contains a number or
    a proper noun — these carry the most information density.
    """
    source = trace.source_document
    summary = trace.generated_summary
    source_sentences = get_sentences(source)
    summary_lower = summary.lower()

    # Identify critical facts from source
    critical_facts = []
    for sentence in source_sentences:
        numbers = extract_numbers(sentence)
        entities = extract_key_terms(sentence)
        if numbers or entities:
            critical_facts.append({
                "sentence": sentence,
                "numbers": numbers,
                "entities": entities,
            })

    if not critical_facts:
        return FailureDetection(
            failure_type="omission",
            detected=False,
            severity=0.0,
            evidence=["No critical facts identified in source"],
        )

    # Check which critical facts are missing from summary
    missing_facts = []
    for fact in critical_facts:
        # A fact is "covered" if at least one of its key numbers or entities
        # appears in the summary
        covered = False

        for num in fact["numbers"]:
            core = re.sub(r'[^0-9.]', '', num)
            if core and core in re.sub(r'[^a-z0-9.]', '', summary_lower):
                covered = True
                break

        if not covered:
            for entity in fact["entities"]:
                if entity in summary_lower:
                    covered = True
                    break

        if not covered:
            missing_facts.append(
                f"MISSING: '{fact['sentence'][:80]}...' "
                f"(entities: {', '.join(fact['entities']) or 'none'}, "
                f"numbers: {', '.join(fact['numbers']) or 'none'})"
            )

    if missing_facts:
        severity = min(1.0, len(missing_facts) / len(critical_facts))
        return FailureDetection(
            failure_type="omission",
            detected=True,
            severity=round(severity, 2),
            evidence=missing_facts,
        )

    return FailureDetection(
        failure_type="omission",
        detected=False,
        severity=0.0,
        evidence=[f"All {len(critical_facts)} critical facts from source are represented"],
    )


# ---------------------------------------------------------------------------
# DETECTOR 3: CONTRADICTION
# ---------------------------------------------------------------------------

def detect_contradiction(trace: EvalTrace) -> FailureDetection:
    """
    Contradiction = the summary says the OPPOSITE of what the source says.

    Strategy: Multi-signal approach:
      1. Negation injection — summary negates something the source affirms
         (or vice versa). Look for "not", "never", "no", "failed" near
         entities/actions that are positive in the source.
      2. Antonym substitution — "praised" vs "criticized", "success" vs
         "failure", "rose" vs "fell".
      3. Number contradiction — same metric but different value.

    This is the hardest failure to detect heuristically. An LLM judge
    (Module 5) does much better here.
    """
    source = trace.source_document
    summary = trace.generated_summary
    source_lower = source.lower()
    summary_lower = summary.lower()

    evidence = []

    # Antonym pairs — if source has word A and summary has word B, flag it
    antonym_pairs = [
        ("successfully", "failed"),
        ("success", "failure"),
        ("praised", "criticized"),
        ("milestone", "setback"),
        ("improved", "worsened"),
        ("improved", "declined"),
        ("rose", "fell"),
        ("gained", "lost"),
        ("growth", "decline"),
        ("controlled", "uncontrolled"),
        ("achieved", "failed"),
        ("beat", "missed"),
        ("beating", "missing"),
        ("up", "down"),
        ("profitable", "unprofitable"),
        ("plans", "no further"),
        ("strong", "weak"),
    ]

    for positive, negative in antonym_pairs:
        # Check if source has the positive and summary has the negative
        if positive in source_lower and negative in summary_lower:
            evidence.append(
                f"Source says '{positive}' but summary says '{negative}'"
            )
        # Also check the reverse
        if negative in source_lower and positive in summary_lower:
            # This is less suspicious — could be a valid correction
            # Only flag if the positive word is NOT also in the source
            if positive not in source_lower:
                evidence.append(
                    f"Source says '{negative}' but summary says '{positive}'"
                )

    # Negation injection — check if summary adds "not", "never", "no" before
    # key verbs that appear without negation in the source
    negation_patterns = [
        r'\bnot\s+(\w+)',
        r'\bnever\s+(\w+)',
        r'\bno\s+(\w+)',
        r'\bfailed\s+to\s+(\w+)',
    ]

    for pattern in negation_patterns:
        for match in re.finditer(pattern, summary_lower):
            negated_word = match.group(1)
            # Check if this word appears un-negated in the source
            if negated_word in source_lower:
                # Verify it's not also negated in the source
                source_context = source_lower[max(0, source_lower.index(negated_word)-20):
                                               source_lower.index(negated_word)+len(negated_word)]
                if not re.search(r'\b(not|never|no|failed)\b', source_context):
                    evidence.append(
                        f"Summary negates '{negated_word}' which appears affirmed in source"
                    )

    if evidence:
        severity = min(1.0, len(evidence) * 0.3)
        return FailureDetection(
            failure_type="contradiction",
            detected=True,
            severity=round(severity, 2),
            evidence=evidence,
        )

    return FailureDetection(
        failure_type="contradiction",
        detected=False,
        severity=0.0,
        evidence=["No contradictory signals detected between source and summary"],
    )


# ---------------------------------------------------------------------------
# DETECTOR 4: REDUNDANCY
# ---------------------------------------------------------------------------

def detect_redundancy(trace: EvalTrace) -> FailureDetection:
    """
    Redundancy = the summary repeats the same information multiple times.

    Strategy:
      1. Sentence-level similarity — compare each pair of sentences in the
         summary. If two sentences are >60% similar, flag them.
      2. Key fact repetition — if the same number or entity appears in
         multiple sentences making the same claim.

    In a good summary, every sentence adds new information. Redundancy
    wastes the reader's limited attention and signals poor generation quality.
    """
    summary = trace.generated_summary
    sentences = get_sentences(summary)

    if len(sentences) < 2:
        return FailureDetection(
            failure_type="redundancy",
            detected=False,
            severity=0.0,
            evidence=["Summary has fewer than 2 sentences — redundancy check not applicable"],
        )

    evidence = []

    # Pairwise sentence similarity
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            # Normalize sentences for comparison
            s1 = sentences[i].lower().strip()
            s2 = sentences[j].lower().strip()

            similarity = SequenceMatcher(None, s1, s2).ratio()

            if similarity > 0.6:
                evidence.append(
                    f"Sentences {i+1} and {j+1} are {similarity:.0%} similar:\n"
                    f"      S{i+1}: '{sentences[i][:60]}...'\n"
                    f"      S{j+1}: '{sentences[j][:60]}...'"
                )

    # Check for repeated number+context patterns
    number_contexts = {}
    for i, sentence in enumerate(sentences):
        numbers = extract_numbers(sentence)
        for num in numbers:
            if num in number_contexts:
                # Same number in multiple sentences — check if context is similar
                prev_idx = number_contexts[num]
                prev_sent = sentences[prev_idx].lower()
                curr_sent = sentence.lower()
                # Extract 3 words around the number in each sentence
                if SequenceMatcher(None, prev_sent, curr_sent).ratio() > 0.4:
                    evidence.append(
                        f"Number '{num}' appears in both sentence {prev_idx+1} "
                        f"and sentence {i+1} with similar context"
                    )
            else:
                number_contexts[num] = i

    if evidence:
        severity = min(1.0, len(evidence) * 0.4)
        return FailureDetection(
            failure_type="redundancy",
            detected=True,
            severity=round(severity, 2),
            evidence=evidence,
        )

    return FailureDetection(
        failure_type="redundancy",
        detected=False,
        severity=0.0,
        evidence=["Each sentence contributes unique information"],
    )


# ---------------------------------------------------------------------------
# DETECTOR 5: OVER-EXTRACTION
# ---------------------------------------------------------------------------

def detect_over_extraction(trace: EvalTrace) -> FailureDetection:
    """
    Over-extraction = the summary copies the source too closely instead
    of actually summarizing.

    Strategy:
      1. N-gram overlap — check what fraction of the summary's 4-grams
         (4-word sequences) appear verbatim in the source. High overlap
         means copying, not summarizing.
      2. Longest common substring — if any stretch of 10+ consecutive
         words matches the source exactly, flag it.

    Why this matters: A good summary rephrases and compresses. Verbatim
    copying signals the model is extracting, not abstracting. It can also
    create copyright/licensing issues with the source material.
    """
    source = trace.source_document
    summary = trace.generated_summary

    source_lower = source.lower()
    summary_lower = summary.lower()

    source_words = source_lower.split()
    summary_words = summary_lower.split()

    evidence = []

    # Check 1: 4-gram overlap ratio
    if len(summary_words) >= 4:
        summary_4grams = set()
        for i in range(len(summary_words) - 3):
            summary_4grams.add(tuple(summary_words[i:i+4]))

        source_4grams = set()
        for i in range(len(source_words) - 3):
            source_4grams.add(tuple(source_words[i:i+4]))

        if summary_4grams:
            overlap = len(summary_4grams & source_4grams) / len(summary_4grams)
            evidence.append(f"4-gram overlap: {overlap:.0%} of summary phrases appear verbatim in source")

            if overlap > 0.5:
                evidence.append(
                    f"FLAGGED: {overlap:.0%} > 50% threshold — summary is copying, not summarizing"
                )
    else:
        overlap = 0.0

    # Check 2: Longest common substring (word-level)
    matcher = SequenceMatcher(None, source_words, summary_words)
    longest_match = matcher.find_longest_match(0, len(source_words), 0, len(summary_words))

    if longest_match.size >= 8:
        copied_phrase = ' '.join(summary_words[longest_match.b:longest_match.b + longest_match.size])
        evidence.append(
            f"Longest verbatim stretch: {longest_match.size} consecutive words — "
            f"'{copied_phrase[:80]}...'"
        )

    # Decision
    detected = overlap > 0.5 or longest_match.size >= 10
    if detected:
        severity = min(1.0, max(overlap, longest_match.size / 15))
        return FailureDetection(
            failure_type="over_extraction",
            detected=True,
            severity=round(severity, 2),
            evidence=evidence,
        )

    return FailureDetection(
        failure_type="over_extraction",
        detected=False,
        severity=0.0,
        evidence=evidence if evidence else ["Summary adequately rephrases the source"],
    )


# ---------------------------------------------------------------------------
# Run all detectors on a trace
# ---------------------------------------------------------------------------

def detect_failures(trace: EvalTrace) -> FailureModeResults:
    return FailureModeResults(
        trace_id=trace.trace_id,
        hallucination=detect_hallucination(trace),
        omission=detect_omission(trace),
        contradiction=detect_contradiction(trace),
        redundancy=detect_redundancy(trace),
        over_extraction=detect_over_extraction(trace),
    )


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

SEVERITY_LABEL = {
    (0.0, 0.0): "—",
    (0.01, 0.3): "LOW",
    (0.31, 0.7): "MED",
    (0.71, 1.0): "HIGH",
}


def severity_label(score: float) -> str:
    if score == 0.0:
        return "—"
    if score <= 0.3:
        return "LOW"
    if score <= 0.7:
        return "MED"
    return "HIGH"


def print_results(traces: list[EvalTrace], results: list[FailureModeResults]):
    tag_lookup = {t.trace_id: t.tags for t in traces}

    print("=" * 90)
    print("MODULE 4: FAILURE MODE DETECTION")
    print("=" * 90)

    # Summary table
    header = (
        f"{'Trace':<28} {'Quality':<7} "
        f"{'HALLUC':>7} {'OMIT':>7} {'CONTRA':>7} {'REDUND':>7} {'OVEREX':>7}"
    )
    print(f"\n{header}")
    print("─" * 90)

    detector_names = ["hallucination", "omission", "contradiction", "redundancy", "over_extraction"]

    for r in results:
        tags = tag_lookup.get(r.trace_id, [])
        quality = "BAD" if "bad" in tags else "GOOD"

        cells = []
        for name in detector_names:
            det = getattr(r, name)
            if det.detected:
                cells.append(severity_label(det.severity))
            else:
                cells.append("—")

        print(
            f"{r.trace_id:<28} {quality:<7} "
            f"{cells[0]:>7} {cells[1]:>7} {cells[2]:>7} {cells[3]:>7} {cells[4]:>7}"
        )

    # Detailed evidence for detected failures
    print(f"\n{'=' * 90}")
    print("DETECTED FAILURES — EVIDENCE")
    print("=" * 90)

    for r in results:
        if not r.failures_detected:
            continue

        tags = tag_lookup.get(r.trace_id, [])
        intended = [t for t in tags if t in ("hallucination", "omission", "contradiction")]
        label = f" [intended: {intended[0].upper()}]" if intended else ""

        print(f"\n{'─' * 90}")
        print(f"Trace: {r.trace_id}{label}")
        print(f"Failures detected: {', '.join(r.failures_detected)}")
        print(f"{'─' * 90}")

        for name in detector_names:
            det = getattr(r, name)
            if det.detected:
                print(f"\n  {det.failure_type.upper()} — severity: {severity_label(det.severity)} ({det.severity})")
                for e in det.evidence:
                    # Indent multiline evidence
                    lines = e.split('\n')
                    for line in lines:
                        print(f"    {line}")

    # Show clean traces
    clean = [r for r in results if not r.failures_detected]
    if clean:
        print(f"\n{'─' * 90}")
        print(f"CLEAN TRACES (no failures detected): {', '.join(r.trace_id for r in clean)}")

    # Insights
    print(f"\n{'=' * 90}")
    print("WHAT TO NOTICE")
    print("=" * 90)
    print("""
  DETECTOR ACCURACY ON OUR TEST SET:

  Hallucination detector:
    ✓ Correctly flags trace_006 (novel entities: India, Q2; novel numbers)
    ✓ Does NOT fire on good summaries (no false positives)
    ✗ Would miss hallucinations that reuse source vocabulary

  Omission detector:
    ✓ Correctly flags trace_007 (drops all critical facts)
    ✓ Severity correlates with how many facts are missing
    ✗ Can't judge whether an omitted fact was truly "critical"

  Contradiction detector:
    ✓ Correctly flags trace_008 (antonym pairs: successfully/failed,
      praised/criticized, controlled/uncontrolled)
    ✗ Only works for known antonym pairs — a subtle rephrasing that
      inverts meaning would slip through

  Redundancy detector:
    Checks sentence-level similarity and repeated number contexts.
    None of our test traces have redundancy — in production you'd see
    this with models that "stutter" or repeat conclusions.

  Over-extraction detector:
    Measures verbatim copying via 4-gram overlap and longest common
    substring. Good summaries rephrase; copy-paste summaries flag here.

  WHY SEVERITY MATTERS:
    A severity score lets you set different thresholds for different
    use cases. A chatbot might tolerate LOW hallucination severity,
    but a medical summary system should flag ANY detection.
    """)


if __name__ == "__main__":
    traces = build_sample_traces()
    results = [detect_failures(t) for t in traces]
    print_results(traces, results)
