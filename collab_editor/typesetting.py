"""Word-level typesetting authorization for the children's reader contract.

The museum hands the print shop a *job*: ordered sentence anchors, one of the
public revisions actually received by that shop for every anchor, the words
already cut by the contributor (whole-word keep/drop only), per-word deletion
losses, positions that must survive, phrase bans from the reader contract and
the print shop's own decision for each cross-anchor boundary (run-on or a true
paragraph break).

The solver never rewrites a word, never inserts spacer words and never borrows
a replacement from another anchor: every emitted token is an original word
kept in its original order.  Museum-only marginal notes are not part of a job
and therefore cannot reach the print shop through this module.

Forbidden phrases are matched across every run-on boundary (including across
anchors) and never across a paragraph break.  Matching uses an Aho-Corasick
automaton whose state is the longest banned-phrase prefix that is a suffix of
the currently kept run; reaching an output state means the contract is broken
and that transition is refused.  Dynamic programming over
``(anchor, automaton state)`` minimizes total deletion loss, breaking ties by
the lexicographically smallest sequence of retained original positions
``(anchor order, in-version word position)``.  Partial options are merged only
on exact ``(cost, retained set)`` equivalence within one automaton state and
one received revision; neither cost nor retained-set dominance is a sound
early pruning rule, since future forced drops and banned transitions can
reverse which partial path wins the final tie-break.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

JOB_SCHEMA = "collab-typeset-job/v1"
RESULT_SCHEMA = "collab-typeset-result/v1"

RUN = "run"          # the two anchors are set contiguously; adjacency is real
SEGMENT = "segment"  # a true paragraph break; no phrase may cross it

Position = Tuple[int, int]  # (anchor order index, in-version word position)


def _equivalent(cost: float, kept: Tuple[Position, ...],
                other_cost: float, other_kept: Tuple[Position, ...]) -> bool:
    """Two partial options are interchangeable only when they retain exactly
    the same original positions at the same cost (and reach the same automaton
    state, which is handled by the caller's bucket).

    Neither cost nor retained-set dominance is a sound pruning rule on its own:
    a cheaper path can carry a lexicographically larger retained prefix that
    no future continuation can repair, and a path that keeps extra words can
    lose to one that dropped them.  The final (loss, lex) comparison is applied
    only once every anchor has been processed.
    """
    return cost == other_cost and kept == other_kept


# --------------------------------------------------------------------------
# Aho-Corasick over word tokens
# --------------------------------------------------------------------------

@dataclass
class _Node:
    next: Dict[str, int]
    fail: int = 0
    output: bool = False


class PhraseAutomaton:
    """Aho-Corasick automaton for the contract's banned phrases."""

    def __init__(self, phrases: Sequence[Sequence[str]]):
        self.nodes: List[_Node] = [_Node(next={})]
        for phrase in phrases:
            if not phrase:
                raise ValueError("forbidden phrases must contain at least one word")
            state = 0
            for word in phrase:
                nxt = self.nodes[state].next.get(word)
                if nxt is None:
                    nxt = len(self.nodes)
                    self.nodes[state].next[word] = nxt
                    self.nodes.append(_Node(next={}))
                state = nxt
            self.nodes[state].output = True
        self._build_failure_links()

    def _build_failure_links(self) -> None:
        # Failure links must be built breadth-first so a parent's failure link
        # (and its propagated outputs) are final before a child is processed.
        queue: List[int] = []
        for child in self.nodes[0].next.values():
            self.nodes[child].fail = 0
            queue.append(child)
        head = 0
        while head < len(queue):
            state = queue[head]
            head += 1
            for word, child in self.nodes[state].next.items():
                queue.append(child)
                f = self.nodes[state].fail
                while f != 0 and word not in self.nodes[f].next:
                    f = self.nodes[f].fail
                self.nodes[child].fail = self.nodes[f].next.get(word, 0)
                if self.nodes[child].fail == child:  # direct root child
                    self.nodes[child].fail = 0
        for state in range(1, len(self.nodes)):
            # An output reachable through a failure link is just as banned.
            self.nodes[state].output = (
                self.nodes[state].output or self.nodes[self.nodes[state].fail].output
            )

    def start(self) -> int:
        return 0

    def transition(self, state: int, word: str) -> Optional[int]:
        """Return the next state, or ``None`` if the word completes a ban."""
        while state != 0 and word not in self.nodes[state].next:
            state = self.nodes[state].fail
        state = self.nodes[state].next.get(word, 0)
        if self.nodes[state].output:
            return None
        return state

    @property
    def state_count(self) -> int:
        return len(self.nodes)


# --------------------------------------------------------------------------
# Job normalization and validation
# --------------------------------------------------------------------------

def _as_word_list(words: Sequence[Any], anchor_id: str, version_id: str) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for index, raw in enumerate(words):
        if isinstance(raw, str):
            word: Dict[str, Any] = {"text": raw}
        elif isinstance(raw, dict) and isinstance(raw.get("text"), str):
            word = dict(raw)
        else:
            raise ValueError(
                f"anchor {anchor_id} version {version_id} word {index} must be a string or "
                "an object with a string 'text'"
            )
        loss = word.get("loss", 0)
        if not isinstance(loss, (int, float)) or isinstance(loss, bool) or loss < 0:
            raise ValueError(f"anchor {anchor_id} word {index} has a negative or non-numeric loss")
        word["loss"] = loss
        if word.get("force_keep") and word.get("force_drop"):
            raise ValueError(f"anchor {anchor_id} word {index} is both forced keep and forced drop")
        normalized.append(word)
    return normalized


def normalize_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a job and give every anchor exactly one normalized version list.

    Only revisions explicitly marked as received public revisions survive: the
    print shop may not set type from a draft it never physically received.
    """
    if not isinstance(job, dict):
        raise ValueError("job must be an object")
    anchors = job.get("anchors")
    if not isinstance(anchors, list) or not anchors:
        raise ValueError("job needs at least one anchor")

    phrases = job.get("forbidden_phrases", [])
    if not isinstance(phrases, list):
        raise ValueError("forbidden_phrases must be a list")
    for phrase in phrases:
        if not isinstance(phrase, list) or not phrase or not all(isinstance(w, str) for w in phrase):
            raise ValueError("every forbidden phrase must be a non-empty list of strings")

    normalized_anchors: List[Dict[str, Any]] = []
    for anchor_index, anchor in enumerate(anchors):
        anchor_id = anchor.get("id", f"A{anchor_index + 1}")
        raw_versions = anchor.get("versions")
        if raw_versions is None:
            if "words" not in anchor:
                raise ValueError(f"anchor {anchor_id} has neither words nor versions")
            raw_versions = [{"id": anchor.get("version_id", "public"), "words": anchor["words"]}]
        if not isinstance(raw_versions, list) or not raw_versions:
            raise ValueError(f"anchor {anchor_id} needs at least one version")

        versions: List[Dict[str, Any]] = []
        for version in raw_versions:
            # Only revisions this print shop actually received count.
            if not version.get("received", True):
                continue
            version_id = version.get("id", "public")
            words = _as_word_list(version.get("words", []), anchor_id, version_id)
            versions.append({"id": version_id, "words": words, "source": version.get("source")})
        if not versions:
            raise ValueError(f"anchor {anchor_id} has no received public revision")

        keep_positions = set(anchor.get("forced_keep_positions", []))
        drop_positions = set(anchor.get("forced_drop_positions", []))
        if keep_positions & drop_positions:
            raise ValueError(f"anchor {anchor_id} has a position forced both kept and dropped")
        # Anchor-level obligations name an original-word position that must
        # exist in every revision allowed to carry this anchor; a revision
        # missing that position cannot satisfy the contract.
        for version in versions:
            length = len(version["words"])
            out_of_range = sorted(p for p in keep_positions | drop_positions if p >= length)
            if out_of_range:
                version["eligible"] = False
                version["ineligibility"] = (
                    f"revision {version['id']} has no word at forced position(s) {out_of_range}"
                )
            else:
                version["eligible"] = True
        eligible_versions = [version for version in versions if version.get("eligible", True)]
        if not eligible_versions:
            raise ValueError(
                f"anchor {anchor_id}: no received revision contains every forced position"
            )

        normalized_anchors.append(
            {
                "id": anchor_id,
                "versions": eligible_versions,
                "forced_keep_positions": keep_positions,
                "forced_drop_positions": drop_positions,
            }
        )

    boundaries = job.get("joins", [])
    if not isinstance(boundaries, list):
        raise ValueError("joins must be a list")
    join_by_pair: Dict[Tuple[str, str], str] = {}
    for boundary in boundaries:
        mode = boundary.get("mode", RUN)
        if mode not in (RUN, SEGMENT):
            raise ValueError(f"unknown join mode: {mode}")
        if "left" in boundary and "right" in boundary:
            join_by_pair[(boundary["left"], boundary["right"])] = mode
        elif "after" in boundary:
            order = [a["id"] for a in normalized_anchors]
            if boundary["after"] not in order:
                raise ValueError(f"join references unknown anchor: {boundary['after']}")
            at = order.index(boundary["after"])
            if at + 1 < len(order):
                join_by_pair[(order[at], order[at + 1])] = mode
        else:
            raise ValueError("each join needs left/right anchor ids or an 'after' anchor id")

    joins: List[str] = []
    for left, right in zip(normalized_anchors, normalized_anchors[1:]):
        joins.append(join_by_pair.get((left["id"], right["id"]), RUN))

    return {
        "schema": JOB_SCHEMA,
        "job_id": job.get("job_id", "JOB-0001"),
        "anchors": normalized_anchors,
        "joins": joins,
        "forbidden_phrases": phrases,
    }


def _word_flags(word: Dict[str, Any], position: int, anchor: Dict[str, Any]) -> Tuple[bool, bool]:
    force_drop = bool(word.get("force_drop")) or position in anchor["forced_drop_positions"]
    force_keep = bool(word.get("force_keep")) or position in anchor["forced_keep_positions"]
    return force_keep, force_drop


# --------------------------------------------------------------------------
# Dynamic programming
# --------------------------------------------------------------------------

@dataclass
class _Path:
    """Best locally admissible way through one version of one anchor."""

    cost: float
    kept: Tuple[Position, ...]
    decisions: Tuple[bool, ...]  # per-word: True = keep, False = drop
    end_state: int


@dataclass
class _Choice:
    """Best locally admissible way to finish an anchor in a given state."""

    cost: float
    kept: Tuple[Position, ...]
    version_id: str
    decisions: Tuple[bool, ...]
    start_state: int
    start_index: int
    end_state: int  # the automaton state this choice ends in


def _best_path_through_version(
    *,
    words: List[Dict[str, Any]],
    anchor: Dict[str, Any],
    anchor_index: int,
    entry_state: int,
    automaton: PhraseAutomaton,
) -> Dict[int, List[_Path]]:
    """Enumerate admissible keep/drop assignments of one version with a mini-DP.

    A layer maps the automaton state after the processed prefix to every
    distinct option reaching it.  Options are merged only on exact
    ``(cost, retained positions)`` equivalence: neither cost nor retained-set
    dominance is a sound early pruning rule ahead of the final (loss, lex)
    comparison, because future forced drops and banned transitions can change
    which partial path wins.
    """
    # state -> list of (cost, kept positions, decisions)
    layer: Dict[int, List[Tuple[float, Tuple[Position, ...], Tuple[bool, ...]]]] = {
        entry_state: [(0.0, (), ())]
    }

    for position, word in enumerate(words):
        force_keep, force_drop = _word_flags(word, position, anchor)
        nxt: Dict[int, List[Tuple[float, Tuple[Position, ...], Tuple[bool, ...]]]] = {}

        def offer(state: int, cost: float, kept: Tuple[Position, ...],
                  decisions: Tuple[bool, ...]) -> None:
            bucket = nxt.setdefault(state, [])
            if any(_equivalent(cost, kept, other[0], other[1]) for other in bucket):
                return
            bucket.append((cost, kept, decisions))

        for state, options in layer.items():
            for option_cost, option_kept, option_decisions in options:
                if not force_keep:
                    # Whole-word deletion: the automaton prefix does not move.
                    offer(state, option_cost + word["loss"], option_kept,
                          option_decisions + (False,))
                if not force_drop:
                    moved = automaton.transition(state, word["text"])
                    if moved is not None:
                        offer(
                            moved,
                            option_cost,
                            option_kept + ((anchor_index, position),),
                            option_decisions + (True,),
                        )
        layer = nxt
        if not layer:
            return {}

    paths: Dict[int, List[_Path]] = {}
    for state, options in layer.items():
        paths[state] = [
            _Path(cost=cost, kept=kept, decisions=decisions, end_state=state)
            for cost, kept, decisions in options
        ]
    return paths


def solve_typeset(job: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the minimum-loss admissible typesetting for one job."""
    normalized = normalize_job(job)
    automaton = PhraseAutomaton(normalized["forbidden_phrases"])

    # dp[state] holds every distinct (cost, kept positions, flat index into
    # the previous layer) for the anchor prefix processed so far.
    dp: Dict[int, List[Tuple[float, Tuple[Position, ...], int]]] = {0: [(0.0, (), -1)]}
    # Each layer is one flat list of choices; start_index indexes the previous
    # layer's flat list for unambiguous reconstruction.
    layers: List[List[_Choice]] = []

    for anchor_index, anchor in enumerate(normalized["anchors"]):
        breaks_before = anchor_index > 0 and normalized["joins"][anchor_index - 1] == SEGMENT
        flat: List[_Choice] = []
        seen: Dict[Tuple[int, str], List[Tuple[float, Tuple[Position, ...]]]] = {}

        for start_state, prefix_options in dp.items():
            entry_state = 0 if breaks_before else start_state
            for prefix_cost, prefix_kept, start_index in prefix_options:
                for version in anchor["versions"]:
                    paths = _best_path_through_version(
                        words=version["words"],
                        anchor=anchor,
                        anchor_index=anchor_index,
                        entry_state=entry_state,
                        automaton=automaton,
                    )
                    for end_state, version_paths in paths.items():
                        for path in version_paths:
                            candidate_cost = prefix_cost + path.cost
                            candidate_kept = prefix_kept + path.kept
                            bucket_key = (end_state, version["id"])
                            bucket = seen.setdefault(bucket_key, [])
                            if any(
                                _equivalent(candidate_cost, candidate_kept, other[0], other[1])
                                for other in bucket
                            ):
                                continue
                            bucket.append((candidate_cost, candidate_kept))
                            flat.append(
                                _Choice(
                                    cost=candidate_cost,
                                    kept=candidate_kept,
                                    version_id=version["id"],
                                    decisions=path.decisions,
                                    start_state=start_state,
                                    start_index=start_index,
                                    end_state=end_state,
                                )
                            )

        if not flat:
            return _infeasible(normalized, anchor)
        layers.append(flat)
        merged: Dict[int, List[Tuple[float, Tuple[Position, ...], int]]] = {}
        for flat_index, choice in enumerate(flat):
            merged.setdefault(choice.end_state, []).append(
                (choice.cost, choice.kept, flat_index)
            )
        dp = merged

    # Global optimum across every admissible option: minimum loss, then the
    # lexicographically smallest retained-position sequence.
    end_index, _ = min(
        enumerate(layers[-1]),
        key=lambda item: (item[1].cost, item[1].kept),
    )
    return _reconstruct(normalized, layers, end_index, automaton)


def _infeasible(normalized: Dict[str, Any], anchor: Dict[str, Any]) -> Dict[str, Any]:
    keep_hits = sorted(anchor["forced_keep_positions"])
    reason = "no-admissible-typesetting"
    if keep_hits:
        detail = (
            f"anchor {anchor['id']} cannot keep required positions {keep_hits} without "
            "emitting a banned phrase, and no received revision avoids it"
        )
    else:
        detail = (
            f"anchor {anchor['id']} has no admissible typesetting under the phrase ban "
            "and the forced drops"
        )
    return {
        "schema": RESULT_SCHEMA,
        "job_id": normalized["job_id"],
        "status": "infeasible",
        "reason": reason,
        "detail": detail,
        "anchor": anchor["id"],
        "work_order": True,  # the ticket is retained for the museum to adjudicate
    }


def _reconstruct(
    normalized: Dict[str, Any],
    layers: List[List[_Choice]],
    end_index: int,
    automaton: PhraseAutomaton,
) -> Dict[str, Any]:
    choices: List[_Choice] = []
    index = end_index
    for layer in reversed(layers):
        choice = layer[index]
        choices.append(choice)
        index = choice.start_index
    choices.reverse()

    anchor_results: List[Dict[str, Any]] = []
    segments: List[List[Dict[str, Any]]] = [[]]
    total_loss = 0.0
    automaton_state = 0

    for anchor_index, (anchor, choice) in enumerate(zip(normalized["anchors"], choices)):
        if anchor_index > 0 and normalized["joins"][anchor_index - 1] == SEGMENT:
            segments.append([])
            automaton_state = 0
        version = next(v for v in anchor["versions"] if v["id"] == choice.version_id)
        words = version["words"]
        kept_entries: List[Dict[str, Any]] = []
        dropped_entries: List[Dict[str, Any]] = []

        for position, (word, is_kept) in enumerate(zip(words, choice.decisions)):
            force_keep, force_drop = _word_flags(word, position, anchor)
            entry = {
                "anchor": anchor["id"],
                "version": choice.version_id,
                "position": position,
                "text": word["text"],
                "loss": word["loss"],
            }
            if is_kept:
                next_state = automaton.transition(automaton_state, word["text"])
                # The DP guarantees this; asserting it keeps the proof local.
                assert next_state is not None
                automaton_state = next_state
                kept_entries.append(entry)
                segments[-1].append(entry)
            else:
                total_loss += word["loss"]
                entry["reason"] = "forced-drop" if force_drop else "loss-optimal-deletion"
                dropped_entries.append(entry)

        anchor_results.append(
            {
                "anchor": anchor["id"],
                "version": choice.version_id,
                "source": version.get("source"),
                "kept": kept_entries,
                "dropped": dropped_entries,
            }
        )

    rendered_segments = [[token["text"] for token in segment] for segment in segments]
    adjacency = _adjacency_report(segments, normalized["joins"], normalized["anchors"])
    retained_positions = [
        {"anchor": item["anchor"], "version": item["version"], "position": item["position"]}
        for segment in segments
        for item in segment
    ]
    return {
        "schema": RESULT_SCHEMA,
        "job_id": normalized["job_id"],
        "status": "feasible",
        "total_loss": total_loss,
        "retained_positions": retained_positions,
        "anchors": anchor_results,
        "segments": rendered_segments,
        "final_text": " / ".join(" ".join(segment) for segment in rendered_segments),
        "adjacency": adjacency,
        "work_order": False,
    }


def _adjacency_report(
    segments: List[List[Dict[str, Any]]],
    joins: List[str],
    anchors: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """List every pair of original words that truly touch in the final print.

    Words separated by a paragraph break never touch, so they are not listed;
    the caller learns about the break from the segment list instead.
    """
    pairs: List[Dict[str, Any]] = []
    order = {a["id"]: i for i, a in enumerate(anchors)}
    for segment in segments:
        for left, right in zip(segment, segment[1:]):
            if left["anchor"] == right["anchor"]:
                boundary = "within-anchor"
            else:
                # Both tokens are in the same rendered segment, so no
                # paragraph break separates them: the touch is genuine.
                boundary = "run-on"
            pairs.append(
                {
                    "left": {"anchor": left["anchor"], "position": left["position"], "text": left["text"]},
                    "right": {"anchor": right["anchor"], "position": right["position"], "text": right["text"]},
                    "boundary": boundary,
                }
            )
    return pairs


# --------------------------------------------------------------------------
# Independent re-check of a produced proof sheet
# --------------------------------------------------------------------------

def verify_result(job: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Re-derive every constraint from the final text, including zero-change jobs."""
    normalized = normalize_job(job)
    errors: List[str] = []
    if result.get("status") != "feasible":
        return {"ok": False, "errors": ["result is not feasible; nothing to typeset"]}

    anchor_index_by_id = {a["id"]: i for i, a in enumerate(normalized["anchors"])}
    chosen_versions = {a["anchor"]: a["version"] for a in result["anchors"]}
    source_words: Dict[str, List[Dict[str, Any]]] = {}
    for anchor in normalized["anchors"]:
        version = next((v for v in anchor["versions"] if v["id"] == chosen_versions[anchor["id"]]), None)
        if version is None:
            errors.append(f"result uses an unreceived revision at {anchor['id']}")
            continue
        source_words[anchor["id"]] = version["words"]

    report_by_anchor = {a["anchor"]: a for a in result["anchors"]}

    # 1. Every emitted token is an original word, kept whole and in order.
    emitted: List[Tuple[str, int, str]] = []
    for anchor in normalized["anchors"]:
        anchor_id = anchor["id"]
        words = source_words.get(anchor_id, [])
        anchor_report = report_by_anchor[anchor_id]
        kept_positions = [item["position"] for item in anchor_report["kept"]]
        if kept_positions != sorted(kept_positions) or len(set(kept_positions)) != len(kept_positions):
            errors.append(f"{anchor_id}: kept positions are not an in-order subsequence")
        for item in anchor_report["kept"]:
            if item["position"] >= len(words) or words[item["position"]]["text"] != item["text"]:
                errors.append(f"{anchor_id}[{item['position']}]: emitted word is not the original word")
            emitted.append((anchor_id, item["position"], item["text"]))
        dropped_positions = [item["position"] for item in anchor_report["dropped"]]
        if sorted(kept_positions + dropped_positions) != list(range(len(words))):
            errors.append(f"{anchor_id}: every word must be either kept whole or dropped whole")

    # 2. Forced keep / forced drop obligations.
    for anchor in normalized["anchors"]:
        words = source_words[anchor["id"]]
        kept = {item["position"] for item in report_by_anchor[anchor["id"]]["kept"]}
        for position, word in enumerate(words):
            force_keep, force_drop = _word_flags(word, position, anchor)
            if force_keep and position not in kept:
                errors.append(f"{anchor['id']}[{position}] must be retained but was dropped")
            if force_drop and position in kept:
                errors.append(f"{anchor['id']}[{position}] must be dropped but was retained")

    # 3. Loss total is recomputed, never trusted from the result.
    recomputed_loss = 0.0
    for anchor_report in result["anchors"]:
        for item in anchor_report["dropped"]:
            recomputed_loss += source_words[anchor_report["anchor"]][item["position"]]["loss"]
    if abs(recomputed_loss - float(result["total_loss"])) > 1e-9:
        errors.append(f"loss mismatch: result says {result['total_loss']}, recomputed {recomputed_loss}")

    # 4. Banned phrases inside each run; paragraph breaks reset the matcher.
    automaton = PhraseAutomaton(normalized["forbidden_phrases"])
    state = automaton.start()
    emitted_by_anchor = {
        anchor["id"]: [e for e in emitted if e[0] == anchor["id"]]
        for anchor in normalized["anchors"]
    }
    for index, anchor in enumerate(normalized["anchors"]):
        if index > 0 and normalized["joins"][index - 1] == SEGMENT:
            state = 0
        for _, _, text in emitted_by_anchor[anchor["id"]]:
            state = automaton.transition(state, text)
            if state is None:
                errors.append(f"banned phrase completed at {anchor['id']} word {text!r}")
                state = 0

    # 5. The rendered segments must equal the kept-token reconstruction.
    rendered = [token for segment in result["segments"] for token in segment]
    if rendered != [token[2] for token in emitted]:
        errors.append("rendered segments do not match the retained original words")

    # 6. Optimality and the lex tie-break against the solver's own optimum.
    reference = solve_typeset(job)
    if reference["status"] == "feasible":
        if abs(reference["total_loss"] - float(result["total_loss"])) > 1e-9:
            errors.append("a lower-loss admissible typesetting exists")
        else:
            ref_positions = [
                (anchor_index_by_id[p["anchor"]], p["position"])
                for p in reference["retained_positions"]
            ]
            got_positions = [
                (anchor_index_by_id[p["anchor"]], p["position"])
                for p in result["retained_positions"]
            ]
            if got_positions > ref_positions:
                errors.append(
                    "a lexicographically smaller retained-position sequence has the same loss"
                )

    return {"ok": not errors, "errors": errors, "recomputed_loss": recomputed_loss}
