"""Rule-based (non-LLM) requirement extractor -- the non-LLM baseline for
intent_grounding_node's extraction step. Mirrors its exact contract: given
an intent_text, returns a list of agent.model.schemas.ExtractedRequirement,
meant to be fed to the SAME requirement_validation.validate_and_normalize()
the LLM path uses -- so both paths are scored under identical downstream
normalization/grounding, and only the extraction step itself differs.

Deliberately lexical, no semantic reasoning: a target is resolved via a
literal id (C1-5/f1-2), the official component/flow name, or a lexical cue
derived (see _derive_cues below) straight from that component's own
name+description in eval/system_model/services.json|flows.json -- used here
as a last resort, same spirit as intent_store.py's own CUES/FLOW_CUES but
NOT imported from there and NOT the same artifact. intent_store.CUES exists
to QA the generated corpus (its check_designations() runs these patterns
against every level-3/4 designation_text DURING generation, flagging one
missing its own target's cue or carrying a rival's) -- reusing that exact
tool as this baseline's own resolution mechanism would make the baseline's
level-3 recall partly a function of the very filter used to admit those
designations into the corpus, which is a real leakage risk, not a
theoretical one: several of intent_store.CUES's words ("camera", "screen",
"overlay", "draw") don't occur anywhere in services.json/flows.json's own
text, and "overlay"/"draw" instead trace to intent/SKILL.md's own worked
example for a level-3 intent -- i.e. the corpus's own generation guide, not
the system model. See _assign_targets for how a clause's mentions and
anchors are paired -- a single global nearest-match per clause, not
independent per-mention resolution in a fixed id>name>cue order, because a
clause routinely carries several mentions and several anchors at once and
an anchor can be nearer to a DIFFERENT mention than the one being resolved.
A requirement whose target needs genuine semantic inference over the System
Model (explicitness level 4, see PROMPT_GENERATION_INTENTS.md) has no
lexical anchor to latch onto and is silently left unresolved -- this is the
expected, desired failure mode that motivates comparing against an LLM at
all, not a bug to paper over.

Comparator is never read from the text: EXPECTED_COMPARATOR (imported from
requirement_validation.py) is exactly the mapping validate_and_normalize
itself enforces, confirmed empirically 1:1 over the 500 ground-truth
scenarios (cpu/ram always gte, latency always lte, zero exceptions) -- so
inferring a direction from text ("at least" vs "at most") would only add
noise, not information, for this benchmark.

When two mentions of the same kpi end up paired to the same target (typically
a stated baseline alongside the new value, e.g. "from 3 to 4.5 vCPU"), the
one later in reading order is kept as the target_value -- a documented,
imperfect heuristic (phrasing like "4.5 vCPU, up from 3" defeats it, and it
can still lose to the global matching in _assign_targets if the earlier
mention's anchor is claimed by a different, closer mention first), not a
claim of correctness.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
# ID_ANY/NUMBER/UNITS/number_words_in_form carry zero corpus-specific
# content (generic id/number regexes, objective unit-conversion factors,
# generic English number-word grammar) -- unlike CUES/FLOW_CUES/NAMES
# (see below), importing these from intent_store.py is not a leakage risk.
sys.path.insert(0, str(_ROOT / "intent"))
from intent_store import ID_ANY, NUMBER, UNITS, number_words_in_form  # noqa: E402

sys.path.insert(0, str(_ROOT / "src"))
from agent.model.schemas import ExtractedRequirement  # noqa: E402
from agent.utils.requirement_validation import EXPECTED_COMPARATOR, EXPECTED_TARGET  # noqa: E402

SERVICE_IDS = ["C1", "C2", "C3", "C4", "C5"]
FLOW_IDS = ["f1", "f2"]

# ----------------------------------------------------------------------
# NAMES/CUES/FLOW_CUES: derived ONLY from eval/system_model/services.json
# and flows.json's own name+description fields -- never from
# intent/intent_store.py, intent/intents.json, or intent/SKILL.md. See the
# module docstring for why intent_store.CUES specifically is not reused here.
# ----------------------------------------------------------------------
_SYSTEM_MODEL = _ROOT / "eval" / "system_model"
with open(_SYSTEM_MODEL / "services.json") as _f:
    _SERVICES_RAW = json.load(_f)["application_context"]["services"]
with open(_SYSTEM_MODEL / "flows.json") as _f:
    _FLOWS_RAW = json.load(_f)["application_context"]["flows"]

NAMES = {s["service_id"]: s["name"] for s in _SERVICES_RAW}
NAMES.update({f["flow_id"]: f["name"] for f in _FLOWS_RAW})

# Standard English function words only -- generic, not tuned to this
# benchmark's own vocabulary (a benchmark-specific stopword list would just
# reintroduce a different flavor of the same leakage risk this is meant to
# avoid).
_STOPWORDS = {
    "a", "an", "the", "to", "of", "and", "or", "in", "on", "for", "from", "with", "by", "at",
    "is", "are", "be", "that", "this", "it", "as", "into", "via", "its", "their", "other",
    "user", "device",
}


def _stem(word):
    """Minimal, deterministic suffix stripping (one fixed rule applied to
    every word, never tuned per-word) so a cue built from one inflected
    form actually appearing in a description (e.g. "Captures") still
    matches sibling inflections (e.g. "capture") -- the only liberty taken
    beyond a literal substring match."""
    for suffix in ("ation", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _tokenize(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOPWORDS]


def _derive_cues(entities, id_key):
    """A stem is kept as entity E's cue only if it is unique to E's own
    name+description within this entity pool (services and flows are kept
    as separate pools, matching how _cue_hits already only ever searches
    one or the other for a given kpi) -- a stem shared with another entity
    in the same pool (e.g. "visual", present in both C1's and C3's
    description) is ambiguous by construction and dropped rather than
    guessed. Returns {entity_id: compiled-pattern-source-string}."""
    stems_by_entity = {
        e[id_key]: {_stem(w) for w in _tokenize(e["name"] + " " + e["description"])}
        for e in entities
    }
    owners = defaultdict(set)
    for eid, stems in stems_by_entity.items():
        for stem in stems:
            owners[stem].add(eid)
    own_stems = {
        eid: sorted(s for s in stems if len(owners[s]) == 1)
        for eid, stems in stems_by_entity.items()
    }
    # A short stem (<=3 chars, e.g. "ar" from C4/f2's "AR Rendering") needs
    # a trailing \b too, or it would match as a mere PREFIX of any longer,
    # unrelated word ("ar" would otherwise fire inside "are"/"array"/"arm").
    # A longer stem only needs the leading \b (it's already specific enough
    # to serve as a safe prefix match, catching sibling inflections).
    #
    # If an entity ends up with NO unique stem at all (every word in its own
    # name+description is shared with some other entity in the pool), the
    # fallback must be a pattern that can never match -- not "", which
    # re.search treats as matching everywhere (span (0,0) at any position),
    # silently turning "no cue" into "matches every sentence" for _cue_hits.
    return {
        eid: "|".join(rf"\b{re.escape(s)}\b" if len(s) <= 3 else rf"\b{re.escape(s)}" for s in stems) or r"(?!)"
        for eid, stems in own_stems.items()
    }


CUES = _derive_cues(_SERVICES_RAW, "service_id")
FLOW_CUES = _derive_cues(_FLOWS_RAW, "flow_id")

# intent_store.UNITS is keyed by its own kpi names ("cpu", "ram",
# "e2e_latency"); EXPECTED_TARGET/EXPECTED_COMPARATOR use schemas.KpiType
# ("cpu", "ram", "latency"). This is the one place the two naming schemes meet.
UNITS_KEY_FOR_KPI = {"cpu": "cpu", "ram": "ram", "latency": "e2e_latency"}

# written-unit token (as found via UNITS, lowercase) -> the exact literal
# accepted by both schemas.Unit and pipeline.py's own factor-table keys.
# UNITS itself only expresses *validation* factors; this is the separate,
# deliberately explicit mapping to each unit's canonical spelling.
UNIT_LITERAL = {
    "cpu": {
        "vcpu": "vCPU", "vcpus": "vCPU",
        "virtual cpu": "virtual CPUs", "virtual cpus": "virtual CPUs",
        "virtual core": "cores", "virtual cores": "cores",
        "mcpu": "mCPU", "millicore": "millicore", "millicores": "millicores",
    },
    "ram": {
        "gb": "GB", "gigabyte": "GB", "gigabytes": "GB",
        "mb": "MB", "megabyte": "MB", "megabytes": "MB",
        "tb": "TB", "terabyte": "TB", "terabytes": "TB",
    },
    "latency": {
        "ms": "ms", "millisecond": "milliseconds", "milliseconds": "milliseconds",
        "s": "s", "sec": "s", "second": "seconds", "seconds": "seconds",
        "µs": "µs", "us": "us", "microsecond": "microseconds", "microseconds": "microseconds",
    },
}


def _sentences(text):
    """Clause boundaries, with any clause that carries no VALUE (only a
    bare id/name/colon label, e.g. "C3 RAM floor:") folded forward into the
    next one -- a clause can never be a complete requirement without a
    number (see PROMPT_GENERATION_INTENTS.md rule 1), so merging it costs
    nothing and reunites "ID: value" / "ID: ... value" ticket-note phrasing
    that '.;:!?—' would otherwise sever from its own id. A fragment's OWN id
    (e.g. the "2" in "C2") never counts as that value -- stripped via
    ID_ANY first, same technique intent_store.py's own validate() uses to
    count only real numbers in a text."""
    bounds, start = [], 0
    for mt in re.finditer(r"[.;:!?—]\s|[.;:!?]$", text):
        bounds.append((start, mt.end()))
        start = mt.end()
    if start < len(text):
        bounds.append((start, len(text)))

    merged, pending_start = [], None
    for s, e in bounds:
        if pending_start is None:
            pending_start = s
        fragment_no_ids = re.sub(ID_ANY, " ", text[pending_start:e])
        if re.search(NUMBER, fragment_no_ids):
            merged.append((pending_start, e))
            pending_start = None
    if pending_start is not None:
        merged.append((pending_start, len(text)))
    return merged


def _digit_mentions(sentence):
    """Every literal NUMBER+UNIT pair in `sentence`, across every (kpi,
    unit). Yields (kpi, value_str, unit_literal, num_start, num_end,
    full_end) -- num_start/num_end bound the NUMBER alone (group 1), used
    for anchor-distance competition; full_end extends through the unit
    word, used only for source_span. Keeping these separate matters: a long
    unit word ("millicores") would otherwise make the mention's end creep
    close to a target's name sitting right after it ("...4500 millicores
    and Object Recognition..."), even though the actually-adjacent anchor
    ("C4", right before the number) is the correct one -- the unit is not
    part of the value's identity, just its magnitude."""
    out = []
    for kpi, units_key in UNITS_KEY_FOR_KPI.items():
        for unit_token in sorted(UNITS[units_key], key=len, reverse=True):
            literal = UNIT_LITERAL[kpi].get(unit_token)
            if literal is None:
                continue
            pattern = re.compile(rf"({NUMBER})\s*({re.escape(unit_token)})(?![A-Za-z])", re.IGNORECASE)
            for mt in pattern.finditer(sentence):
                out.append((kpi, mt.group(1), literal, mt.start(1), mt.end(1), mt.end()))
    return out


def _word_number_span(sentence):
    """At most one number-written-in-words value per sentence (mirrors
    intent_store.number_words_in_form, which itself requires exactly one
    such run across the whole input) -- returns (value_str, start, end) of
    the run's own span in `sentence`, or None if zero/more-than-one run, or
    the words don't parse as a number."""
    try:
        run, value = number_words_in_form(sentence)
    except ValueError:
        return None
    pattern = r"\b" + r"[\s-]+".join(re.escape(t) for t in run) + r"\b"
    mt = re.search(pattern, sentence, re.IGNORECASE)
    if mt is None:
        return None
    return str(value), mt.start(), mt.end()


def _word_mentions(sentence):
    """The sentence's word-number value (if any), paired with whichever
    accepted unit immediately follows it -- same window-fallback idea as
    derive_mentions_from_submission.py's find_digit_match, just discovering
    a value instead of confirming a known one. Yields (kpi, value_str,
    unit_literal, num_start, num_end, full_end) -- see _digit_mentions for
    why the number-only span is kept separate from the unit-inclusive one."""
    found = _word_number_span(sentence)
    if found is None:
        return []
    value_str, start, end = found
    tail = sentence[end:end + 30]
    out = []
    for kpi, units_key in UNITS_KEY_FOR_KPI.items():
        for unit_token in sorted(UNITS[units_key], key=len, reverse=True):
            literal = UNIT_LITERAL[kpi].get(unit_token)
            if literal is None:
                continue
            mt = re.search(rf"^\s*({re.escape(unit_token)})(?![A-Za-z])", tail, re.IGNORECASE)
            if mt:
                out.append((kpi, value_str, literal, start, end, end + mt.end()))
                break  # one unit per word-number value
    return out


def _candidate_ids(kpi):
    return SERVICE_IDS if EXPECTED_TARGET[kpi] == "service" else FLOW_IDS


def _id_hits(sentence, kpi):
    """Yields (start, end, target_id)."""
    ids = _candidate_ids(kpi)
    is_service = EXPECTED_TARGET[kpi] == "service"
    hits = []
    for mt in re.finditer(ID_ANY, sentence):
        token = mt.group(0)
        norm = (token[0].upper() + token[1:]) if is_service else (token[0].lower() + token[1:])
        if norm in ids:
            hits.append((mt.start(), mt.end(), norm))
    return hits


def _name_hits(sentence, kpi):
    """A service's official name can be a literal prefix of a flow's own
    name (NAMES["C4"]="AR Rendering" inside NAMES["f2"]="AR Rendering Flow")
    -- for a service target, a match immediately followed by " Flow" is the
    FLOW's name, not this component's, and must not count as a hit.
    Yields (start, end, target_id)."""
    is_service = EXPECTED_TARGET[kpi] == "service"
    suffix_guard = r"(?!\s+Flow\b)" if is_service else ""
    hits = []
    for tid in _candidate_ids(kpi):
        mt = re.search(re.escape(NAMES[tid]) + suffix_guard, sentence, re.IGNORECASE)
        if mt:
            hits.append((mt.start(), mt.end(), tid))
    return hits


def _cue_hits(sentence, kpi):
    """Yields (start, end, target_id)."""
    cues = FLOW_CUES if EXPECTED_TARGET[kpi] == "flow" else CUES
    return [(m.start(), m.end(), tid) for tid in _candidate_ids(kpi)
            for m in [re.search(cues[tid], sentence, re.IGNORECASE)] if m]


def _edge_distance(a_start, a_end, b_start, b_end):
    """Gap between two spans, using whichever pair of edges actually faces
    the other span -- NOT start-to-start. A long anchor phrase that ends
    right next to a mention must count as adjacent, even though its own
    start is far away; using start-to-start systematically (and wrongly)
    penalizes long anchors that precede their mention in favor of a shorter,
    unrelated anchor that merely happens to start closer."""
    if a_end <= b_start:
        return b_start - a_end
    if b_end <= a_start:
        return a_start - b_end
    return 0  # overlapping


MAX_ANCHOR_DISTANCE = 80  # chars -- a pairing farther than this is not trusted, left unresolved instead


def _greedy_match(mentions, mention_indices, anchors):
    """One tier of global greedy nearest-edge matching: every (mention,
    anchor) pair within MAX_ANCHOR_DISTANCE, tried shortest-distance-first,
    each side usable once. `mention_indices` restricts which mentions this
    tier may claim (a stronger, earlier tier's mentions are excluded before
    this is even called). Returns {mention_index: target_id}."""
    pairs = []
    for mi in mention_indices:
        m_start, m_end = mentions[mi][2], mentions[mi][3]
        for ai, (a_start, a_end, _tid) in enumerate(anchors):
            dist = _edge_distance(a_start, a_end, m_start, m_end)
            if dist <= MAX_ANCHOR_DISTANCE:
                pairs.append((dist, mi, ai))
    pairs.sort()

    assigned, used_anchors = {}, set()
    for _dist, mi, ai in pairs:
        if mi in assigned or ai in used_anchors:
            continue
        assigned[mi] = anchors[ai][2]
        used_anchors.add(ai)
    return assigned


def _assign_targets(mentions, kpi, sentence):
    """Pairs each of `mentions` (all sharing one target-type POOL -- cpu and
    ram mentions together, since both resolve against the SAME service
    id/name/cue anchors, EXPECTED_TARGET[kpi]=="service" for both; latency
    alone, since it's the only "flow" kpi -- `kpi` is just a representative
    of that pool, passed through to _id_hits/_name_hits/_cue_hits, which
    only use it to pick SERVICE_IDS vs FLOW_IDS and CUES vs FLOW_CUES; any
    kpi mapping to the same pool gives identical anchors) with a target_id,
    in two tiers rather than one flat competition -- an explicit id or
    official name is categorically more trustworthy than a lexical cue, and
    must never lose to a cue merely because the cue sits a little closer
    (e.g. "AR" inside the FLOW name "AR Rendering Flow" is also component
    C4's cue -- it must never outrank an actual "C2" id just for being a
    few characters nearer to the value).

    Resolving cpu and ram together (rather than independently per kpi) is
    what stops a service id that already has its OWN explicit value stated
    for one of the two kpis from also stealing the OTHER kpi's mention
    elsewhere in the clause just for being the only id/name anchor around:
    e.g. "2.5 GB of memory for C2 and 6.5 vCPUs for the scene-context step"
    -- resolved independently per kpi, C2 trivially "wins" the cpu mention
    by being the only id present at all for that kpi's own isolated search,
    even though it is textually farther from its OWN value (2.5 GB) than
    from the OTHER service's (6.5 vCPUs, meant for C3's cue). Resolved
    together, the two mentions compete for C2 on equal footing, leaving the
    farther one open for C3's cue to claim in tier 2 instead.

    Tier 1 runs _greedy_match over every mention using only id/name anchors.
    Tier 2 runs it again, cue anchors only, restricted to whichever mentions
    tier 1 left unassigned. Within EACH tier, matching is still global and
    competitive -- not independent per-mention resolution -- which is what
    fixes a clause carrying several mentions and several anchors at once
    (an enumerated list "A: v1, the B step v2, the C thing v3"; two flows
    named up front with their values stated later "respectively"): trying
    every pair shortest-edge-distance-first and committing greedily lets the
    genuinely nearest pairing claim its anchor before a merely-nearby one
    can, instead of one anchor silently "stealing" every mention it's ever
    within reach of.

    Returns {mention_index: target_id}; a mention with no anchor within
    MAX_ANCHOR_DISTANCE at either tier, or that loses every pairing to a
    closer rival, is left out -- unresolved, never guessed.
    """
    id_name_anchors = _id_hits(sentence, kpi) + _name_hits(sentence, kpi)
    tier1 = _greedy_match(mentions, range(len(mentions)), id_name_anchors)

    remaining = [mi for mi in range(len(mentions)) if mi not in tier1]
    cue_anchors = _cue_hits(sentence, kpi)
    tier2 = _greedy_match(mentions, remaining, cue_anchors)

    return {**tier1, **tier2}


# ----------------------------------------------------------------------
# Comparator: read from the text where the generation protocol guarantees
# it's actually there (PROMPT_GENERATION_INTENTS.md rule 3: "comparateur
# deductible ... le dire en clair ou par la tournure, mais ne jamais
# l'inverser"), falling back to EXPECTED_COMPARATOR[kpi] -- a true,
# empirically-verified 1:1 fact for this benchmark's three kpis, same
# status as EXPECTED_TARGET's cpu/ram->service mapping, not a text-reading
# shortcut -- only for the ~58% of mentions phrased "by the turn of
# phrase" rather than with one of these explicit markers. Generic English
# comparator vocabulary, not tuned to this corpus's own wording.
# ----------------------------------------------------------------------
_COMPARATOR_WINDOW_CHARS = 25  # chars -- a phrase farther than this from
# the mention's OWN number isn't trusted as describing it

_GTE_PHRASES = re.compile(
    r"\b(at least|no less than|no fewer than|not less than|a minimum of|minimum of|"
    r"or more|or above|or higher|floor of)\b", re.IGNORECASE)
_LTE_PHRASES = re.compile(
    r"\b(at most|no more than|not more than|a maximum of|maximum of|"
    r"or less|or fewer|or below|or lower|ceiling of|no longer than|within|tops)\b", re.IGNORECASE)


def _comparator_for(sentence, spans, index, kpi):
    """`spans` is the (num_start, full_end) of EVERY digit/word mention in
    this clause (any kpi), sorted by position -- the window searched for a
    comparator phrase is clipped at the MIDPOINT to the nearest neighboring
    mention on each side, never a fixed character count alone, so a
    phrase meant for an adjacent mention in an enumerated list ("...or
    more and keep f1 at 464 ms...") can never bleed into this one's own
    window just for being within _COMPARATOR_WINDOW_CHARS chars away."""
    num_start, full_end = spans[index]
    left_limit = (spans[index - 1][1] + num_start) // 2 if index > 0 else 0
    right_limit = (full_end + spans[index + 1][0]) // 2 if index < len(spans) - 1 else len(sentence)
    window = sentence[max(left_limit, num_start - _COMPARATOR_WINDOW_CHARS):
                       min(right_limit, full_end + _COMPARATOR_WINDOW_CHARS)]
    has_gte = _GTE_PHRASES.search(window) is not None
    has_lte = _LTE_PHRASES.search(window) is not None
    if has_gte and not has_lte:
        return "gte"
    if has_lte and not has_gte:
        return "lte"
    return EXPECTED_COMPARATOR[kpi]  # absent or ambiguous -- fall back to the true, deterministic fact


def _sentence_requirements(sentence):
    raw = sorted(_digit_mentions(sentence) + _word_mentions(sentence), key=lambda t: t[3])
    spans = [(num_start, full_end) for _kpi, _v, _u, num_start, _ne, full_end in raw]
    comparators = [_comparator_for(sentence, spans, i, kpi) for i, (kpi, *_rest) in enumerate(raw)]

    # Grouped by target-type POOL ("service": cpu+ram: "flow": latency
    # alone), not by kpi -- see _assign_targets's own docstring for why
    # cpu/ram mentions in the same clause must compete for their shared
    # anchors TOGETHER rather than in two independent per-kpi passes.
    by_pool = {}
    for (kpi, value_str, unit_literal, num_start, num_end, full_end), comparator in zip(raw, comparators):
        by_pool.setdefault(EXPECTED_TARGET[kpi], []).append(
            (kpi, value_str, unit_literal, num_start, num_end, full_end, comparator))

    by_target = {}  # (target_id, kpi) -> (value_str, unit_literal, num_start, num_end, full_end, comparator)
    for pool_entries in by_pool.values():
        mentions = [(v, u, ns, ne, fe) for _kpi, v, u, ns, ne, fe, _cmp in pool_entries]
        kpis = [kpi for kpi, *_ in pool_entries]  # kpis[i] is mentions[i]'s own kpi
        cmps = [cmp for *_rest, cmp in pool_entries]
        assignment = _assign_targets(mentions, kpis[0], sentence)
        # textual order, so a genuine same-target duplicate (baseline stated
        # alongside the new value) still prefers the later mention -- see
        # module docstring.
        for mi in sorted(assignment, key=lambda i: mentions[i][2]):
            by_target[(assignment[mi], kpis[mi])] = (*mentions[mi], cmps[mi])

    reqs = []
    for (target_id, kpi), (value_str, unit_literal, num_start, _num_end, full_end, comparator) in by_target.items():
        reqs.append(ExtractedRequirement(
            kpi_type=kpi,
            comparator=comparator,
            target_value=float(value_str),
            unit=unit_literal,
            target_type=EXPECTED_TARGET[kpi],
            target_id=target_id,
            source_span=sentence[num_start:full_end],
        ))
    return reqs


def extract_requirements(intent_text: str) -> list[ExtractedRequirement]:
    """The non-LLM baseline's equivalent of intent_grounding_node's LLM
    call -- same output shape as `result.requirements` there, meant to be
    passed straight into requirement_validation.validate_and_normalize,
    exactly as intent_grounding_node does with the LLM's own output."""
    reqs = []
    for start, end in _sentences(intent_text):
        reqs.extend(_sentence_requirements(intent_text[start:end]))
    return reqs
