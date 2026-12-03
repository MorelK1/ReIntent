"""Non-LLM, non-optimal decision-layer baseline -- a naive greedy repair
heuristic standing in for decision_engine_cp_sat_node, to test whether the
real Decision Engine's exact/optimal solving actually earns its complexity
over a cheap, deterministic repair strategy. Mirrors CP-SAT's own inputs
(services, nodes, links, flows, requirements) and reuses the SAME
solver-agnostic correctness checkers from utils/pipeline.py
(capacity_satisfied, latency_satisfied, check_candidate_placement,
explain_moved_services) -- only the SEARCH strategy is new code here, never
the constraint semantics.

Only ever invoked on scenarios that already reached decision_engine in the
real graph (graph.py routes there only after necessity_checker_node found
`status == "reconfiguration_required"`), so this never has to ask "is the
current placement already fine" -- only "find some other placement that
fixes it, or admit defeat".

Deliberately a MONOTONE repair heuristic: each accepted move must strictly
reduce the overage of the specific violation it targets, and must never
newly break a constraint that was satisfied before (_accept). This can
reject a valid sequence that needs a temporary detour (fixing a capacity
violation by first making a latency violation WORSE, then fixing that with
a second move) -- a conscious trade-off, not an oversight: a baseline meant
to contrast with CP-SAT's optimal search should not itself grow lookahead
or backtracking, or the contrast it's built to measure disappears.

Consequently this can return NOT_FOUND even when a feasible placement
exists -- NOT_FOUND is a heuristic failure, never a claim of infeasibility
(see GreedyResult's own docstring for why this must never be reported as
decision_engine_cp_sat's own "INFEASIBLE", which is a PROVEN claim CP-SAT's
exact search can make and this heuristic structurally cannot).
"""
import math
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from agent.model.schemas import Flow, Link, Node, Requirement, Service  # noqa: E402
from agent.utils.pipeline import (  # noqa: E402
    check_candidate_placement,
    effective_flow_latency_target,
    effective_service_capacity,
    explain_moved_services,
    flow_pairs,
    service_processing_delay_ms,
    shortest_path_delays_ms,
)


class GreedyResult(BaseModel):
    """status="FEASIBLE": new_configuration is a fully validated placement
    (checked against check_candidate_placement right before returning, not
    just this module's own bookkeeping). status="NOT_FOUND": the heuristic
    could not complete a repair within its budget -- new_configuration is
    deliberately None and decision={} rather than exposing whatever
    partially-repaired, still-invalid state the search happened to be in
    when it gave up, so a downstream consumer can never mistake a dead end
    for a usable placement. The abandoned state (if any) is only ever
    described in search_trace, as a human-readable record of what was tried."""
    status: Literal["FEASIBLE", "NOT_FOUND"]
    decision: dict[str, str]
    new_configuration: dict[str, str] | None
    resolution_trace: list[str]
    search_trace: list[str]
    iterations: int
    runtime_ms: float
    failure_reason: str | None = None


def _capacity_overage(node_id, resource, node_by_service, nodes, services, requirements):
    """Signed margin: positive means node_id is over `resource` capacity,
    using the SAME effective-footprint logic (active requirement overrides
    the static baseline) as pipeline.py:capacity_satisfied."""
    capacity = getattr(nodes[node_id], resource)
    hosted = [sid for sid in services if node_by_service.get(sid) == node_id]
    total = sum(effective_service_capacity(sid, resource, services, requirements) for sid in hosted)
    return total - capacity


def _latency_breakdown(flow, links, node_by_service, services, nodes):
    """Mirrors pipeline.py:flow_latency_ms's own computation exactly, but
    returns the per-service processing contribution and per-hop
    communication contribution SEPARATELY instead of summing them -- this
    baseline needs to know which single term dominates a violated flow's
    latency, not just the total. Raises ValueError exactly when
    flow_latency_ms would (two consecutive services on genuinely
    disconnected nodes)."""
    processing = {
        sid: service_processing_delay_ms(services[sid], nodes.get(node_by_service.get(sid, "")))
        for sid in flow.path if sid in services
    }
    communication = {}
    for upstream_id, downstream_id in flow_pairs(flow):
        node_a = node_by_service[upstream_id]
        node_b = node_by_service[downstream_id]
        if node_a == node_b:
            communication[(upstream_id, downstream_id)] = 0.0
            continue
        upstream_service = services.get(upstream_id)
        output_size = upstream_service.output_size if upstream_service is not None else None
        delays = shortest_path_delays_ms(node_a, output_size, links)
        if node_b not in delays:
            raise ValueError(
                f"No path between {node_a!r} and {node_b!r} "
                f"(consecutive services {upstream_id!r} -> {downstream_id!r})."
            )
        communication[(upstream_id, downstream_id)] = delays[node_b]
    return processing, communication


def _latency_overage(flow_id, flows, node_by_service, services, nodes, links, requirements):
    """None if flow_id has no effective latency target at all (never a
    violation); math.inf if the candidate disconnects it (maximally
    violated -- any finite placement is strictly better, but two
    disconnected candidates never look like progress relative to each
    other); otherwise actual - target, signed."""
    flow = flows[flow_id]
    target = effective_flow_latency_target(flow_id, flows, requirements)
    if target is None:
        return None
    try:
        processing, communication = _latency_breakdown(flow, links, node_by_service, services, nodes)
    except ValueError:
        return math.inf
    return sum(processing.values()) + sum(communication.values()) - target


def _violations(node_by_service, nodes, services, flows, links, requirements):
    """Every currently-violated constraint, deterministic order (capacity
    by (node_id, resource), then latency by flow_id) -- each kept in its
    OWN unit (vCPU, GB, ms), never combined into a cross-resource score."""
    found = []
    for node_id in sorted(nodes):
        for resource in ("cpu_cores", "ram_gb"):
            overage = _capacity_overage(node_id, resource, node_by_service, nodes, services, requirements)
            if overage > 0:
                found.append({"kind": "capacity", "key": ("capacity", node_id, resource), "overage": overage})
    for flow_id in sorted(flows):
        overage = _latency_overage(flow_id, flows, node_by_service, services, nodes, links, requirements)
        if overage is not None and overage > 0:
            found.append({"kind": "latency", "key": ("latency", flow_id), "overage": overage})
    return found


def _constraint_ok_map(node_by_service, nodes, services, flows, links, requirements):
    """{stable_key: bool} for EVERY constraint that could ever be checked
    (not just the currently-violated ones) -- _accept compares two of these
    maps key-by-key, never by list position, so a regression is caught even
    if the set/order of currently-violated constraints differs before and
    after a move."""
    ok = {}
    for node_id in sorted(nodes):
        for resource in ("cpu_cores", "ram_gb"):
            ok[("capacity", node_id, resource)] = (
                _capacity_overage(node_id, resource, node_by_service, nodes, services, requirements) <= 0
            )
    for flow_id in sorted(flows):
        overage = _latency_overage(flow_id, flows, node_by_service, services, nodes, links, requirements)
        ok[("latency", flow_id)] = overage is None or overage <= 0
    return ok


def _accept(overage_before, overage_after, ok_before, ok_after):
    """Monotone acceptance: the targeted violation must strictly shrink,
    AND no constraint that was satisfied before may become violated --
    checked key-by-key against ok_before/ok_after (see _constraint_ok_map),
    not against the global boolean check_candidate_placement returns, which
    would reject every partial repair as long as ANY other, unrelated
    violation remains (the bug in this module's first draft)."""
    if not (overage_after < overage_before):
        return False
    return all(ok_after.get(key, False) for key, was_ok in ok_before.items() if was_ok)


def _repair_capacity_candidates(node_id, resource, node_by_service, services, nodes, requirements):
    """Every non-fixed service hosted on node_id, ranked by its own
    contribution to `resource` (largest first) -- each tried against EVERY
    other node (fixed order) before moving on to the next-ranked service.
    Not a single fixed choice: the largest contributor can fail at every
    destination (its own footprint doesn't fit anywhere without causing a
    DIFFERENT regression) while a smaller contributor succeeds immediately
    -- observed concretely on ARVR-000251/ARVR-000359, where the largest
    contributor (7.0 vCPU) was rejected at all 8 destinations, but the
    second-largest (3.22 vCPU) -- CP-SAT's own chosen fix -- worked right
    away. Still a genuinely naive search: no lookahead, no combining two
    services' moves, just more than one candidate SERVICE tried in a fixed
    order instead of committing to only the first. Yields (candidate, note)."""
    hosted = sorted(
        (sid for sid in services if node_by_service.get(sid) == node_id and not services[sid].fixed_placement),
        key=lambda sid: effective_service_capacity(sid, resource, services, requirements),
        reverse=True,
    )
    for mover in hosted:
        for dest in sorted(nodes):
            if dest == node_id:
                continue
            candidate = dict(node_by_service)
            candidate[mover] = dest
            yield candidate, f"moved {mover} {node_id}->{dest} ({resource} contributor on {node_id})"


def _repair_latency_candidates(flow_id, node_by_service, flows, services, nodes, links):
    """Finds the SINGLE largest contributor to flow_id's latency (one
    service's own processing delay, or one hop's communication delay -- the
    hop's cost is already the full shortest-path total between the two
    services' nodes, never a single physical link, since _latency_breakdown
    reuses shortest_path_delays_ms exactly as flow_latency_ms does) and
    proposes fixes for THAT term only. A processing-dominated violation
    tries moving the service to each OTHER node, ranked by mips descending
    (most powerful first). A communication-dominated violation tries
    co-locating one side of the hop onto the other's node, each side tried
    in turn when not fixed_placement. Yields (candidate_placement, note)."""
    flow = flows[flow_id]
    try:
        processing, communication = _latency_breakdown(flow, links, node_by_service, services, nodes)
    except ValueError:
        return  # already disconnected -- no ranked term to repair from here
    # Filtered to ACTIONABLE terms before ranking, not after picking the
    # single largest one overall -- a dominant term whose only participant(s)
    # are fixed_placement must never make this give up outright while a
    # smaller, genuinely movable term is sitting right behind it unexamined
    # (observed: ARVR-000003's largest term was a fixed service's own
    # processing delay, but the next-largest term, a fully movable
    # communication hop, was exactly what CP-SAT's own one-move fix used).
    terms = [("processing", sid, v) for sid, v in processing.items() if not services[sid].fixed_placement]
    terms += [
        ("communication", pair, v) for pair, v in communication.items()
        if not (services[pair[0]].fixed_placement and services[pair[1]].fixed_placement)
    ]
    if not terms:
        return
    # Every actionable term, largest first -- not just the single biggest:
    # same reasoning as _repair_capacity_candidates (the dominant term can
    # fail at every destination while a smaller one succeeds immediately).
    for kind, target, _value in sorted(terms, key=lambda t: t[2], reverse=True):
        if kind == "processing":
            sid = target
            for dest in sorted(nodes, key=lambda n: nodes[n].mips or 0, reverse=True):
                if dest == node_by_service[sid]:
                    continue
                candidate = dict(node_by_service)
                candidate[sid] = dest
                yield candidate, f"moved {sid} to {dest} (highest mips; processing delay on {flow_id})"
        else:
            upstream_id, downstream_id = target
            for mover, anchor in ((upstream_id, downstream_id), (downstream_id, upstream_id)):
                if services[mover].fixed_placement:
                    continue
                dest = node_by_service[anchor]
                if dest == node_by_service[mover]:
                    continue
                candidate = dict(node_by_service)
                candidate[mover] = dest
                yield candidate, f"co-located {mover} with {anchor} on {dest} (communication hop on {flow_id})"


def solve_greedy(
    services: dict[str, Service],
    nodes: dict[str, Node],
    links: list[Link],
    flows: dict[str, Flow],
    requirements: list[Requirement],
    max_iterations: int | None = None,
) -> GreedyResult:
    """max_iterations default (4 * len(services)) is a heuristic budget
    chosen to be generously larger than the number of services that could
    plausibly need moving, NOT a bound that mathematically guarantees a
    feasible placement is found within it -- exhausting it ends in
    NOT_FOUND, exactly like any other repair dead end."""
    start = time.perf_counter()
    if max_iterations is None:
        max_iterations = 4 * len(services)

    p0 = {sid: s.current_node for sid, s in services.items()}
    current = dict(p0)
    visited = {frozenset(current.items())}
    search_trace: list[str] = []
    i = 0

    for i in range(max_iterations):
        violations = _violations(current, nodes, services, flows, links, requirements)
        if not violations:
            break

        advanced = False
        for v in violations:
            if v["kind"] == "capacity":
                _, node_id, resource = v["key"]
                candidates = _repair_capacity_candidates(node_id, resource, current, services, nodes, requirements)
            else:
                _, flow_id = v["key"]
                candidates = _repair_latency_candidates(flow_id, current, flows, services, nodes, links)

            ok_before = _constraint_ok_map(current, nodes, services, flows, links, requirements)
            for candidate, note in candidates:
                state_key = frozenset(candidate.items())
                if state_key in visited:
                    continue
                if v["kind"] == "capacity":
                    overage_after = _capacity_overage(node_id, resource, candidate, nodes, services, requirements)
                else:
                    overage_after = _latency_overage(flow_id, flows, candidate, services, nodes, links, requirements)
                    overage_after = overage_after if overage_after is not None else -1.0
                ok_after = _constraint_ok_map(candidate, nodes, services, flows, links, requirements)
                if _accept(v["overage"], overage_after, ok_before, ok_after):
                    current = candidate
                    visited.add(state_key)
                    search_trace.append(f"iter {i}: fixed {v['key']} -- {note}")
                    advanced = True
                    break
            if advanced:
                break

        if not advanced:
            return GreedyResult(
                status="NOT_FOUND", decision={}, new_configuration=None, resolution_trace=[],
                search_trace=search_trace, iterations=i + 1,
                runtime_ms=(time.perf_counter() - start) * 1000,
                failure_reason="no admissible repair left for any remaining violation",
            )
    else:
        # Budget exhausted on the `for`'s own terms -- but the move accepted
        # at the VERY LAST iteration (i == max_iterations - 1) is never
        # re-checked by the top-of-loop "if not violations: break", since
        # there is no further iteration left to run it in. Re-checking here
        # instead of assuming exhaustion means failure: a repair accepted on
        # the final allowed iteration that happens to resolve everything
        # must still be reported FEASIBLE, not a false NOT_FOUND.
        if _violations(current, nodes, services, flows, links, requirements):
            return GreedyResult(
                status="NOT_FOUND", decision={}, new_configuration=None, resolution_trace=[],
                search_trace=search_trace, iterations=max_iterations,
                runtime_ms=(time.perf_counter() - start) * 1000,
                failure_reason="iteration budget exhausted",
            )
        i = max_iterations - 1  # falls through to the shared success path below

    # _violations() found nothing -- cross-checked against the SAME trusted
    # checker everywhere else in the pipeline uses (check_candidate_placement)
    # before ever claiming FEASIBLE, rather than trusting this module's own
    # bookkeeping alone: the two are independent code paths over the same
    # facts, and should never be allowed to silently disagree.
    valid, checks = check_candidate_placement(current, services, nodes, links, requirements, flows)
    if not valid:
        raise RuntimeError(
            "internal inconsistency: _violations() found nothing but "
            f"check_candidate_placement disagrees: {checks}"
        )

    decision = {sid: n for sid, n in current.items() if n != p0[sid]}
    resolution_trace = [reason for _ok, reason in checks]
    resolution_trace += explain_moved_services(current, services, nodes, links, requirements, flows)

    return GreedyResult(
        status="FEASIBLE", decision=decision, new_configuration=current,
        resolution_trace=resolution_trace, search_trace=search_trace, iterations=i + 1,
        runtime_ms=(time.perf_counter() - start) * 1000,
    )
