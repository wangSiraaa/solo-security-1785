"""Executable proof sheets for the reader-contract word authorization puzzle.

Every scenario from the museum brief is rebuilt as a print-shop job and solved
offline; the produced proof sheet is then independently re-verified, including
the job where not a single word changes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .privacy import safe_json_dumps
from .typesetting import RUN, SEGMENT, solve_typeset, verify_result


def _word(text: str, *, loss: int = 1, force_keep: bool = False, force_drop: bool = False) -> Dict[str, Any]:
    word: Dict[str, Any] = {"text": text, "loss": loss}
    if force_keep:
        word["force_keep"] = True
    if force_drop:
        word["force_drop"] = True
    return word


def _job_one_anchor(job_id: str, words: List[Dict[str, Any]], *, keep=(0, 3),
                    banned=(("云", "山"),)) -> Dict[str, Any]:
    return {
        "job_id": job_id,
        "anchors": [
            {
                "id": "L1",
                "words": words,
                "forced_keep_positions": list(keep),
            }
        ],
        "forbidden_phrases": [list(phrase) for phrase in banned],
    }


def _story_jobs() -> List[Dict[str, Any]]:
    # Scenario 1: public draft 云/桥/山/灯; the issuer cuts 桥; the contract
    # bans 云 山 adjacency; 云 and 灯 must survive.  Dropping 山 as well gives
    # the minimum-loss book 云 灯.
    base_words = [
        _word("云", force_keep=True),
        _word("桥", force_drop=True),
        _word("山"),
        _word("灯", force_keep=True),
    ]
    job_drop_mountain = _job_one_anchor("STORY-1-drop-shan", base_words)

    # Scenario 2: the actually delivered revision replaces 山 with 舟.
    # All other licenses, losses and required positions stay unchanged, so the
    # shop can now set 云 舟 灯 without any further deletion.
    job_boat_revision = _job_one_anchor(
        "STORY-2-received-boat-revision",
        [
            _word("云", force_keep=True),
            _word("桥", force_drop=True),
            _word("舟"),
            _word("灯", force_keep=True),
        ],
    )

    # Scenario 3: same original draft, but the publisher now also marks 山 as
    # undeletable.  Keeping both 云 and 山 forces the banned adjacency, so the
    # press must stop and retain the work order.
    job_locked = _job_one_anchor(
        "STORY-3-shan-protected",
        [
            _word("云", force_keep=True),
            _word("桥", force_drop=True),
            _word("山", force_keep=True),
            _word("灯", force_keep=True),
        ],
    )

    return [job_drop_mountain, job_boat_revision, job_locked]


def _extra_jobs() -> List[Dict[str, Any]]:
    # A two-anchor book.  Inside an anchor deletion joins neighbors; across the
    # run-on boundary the two anchors are likewise contiguous, so the ban on
    # 展品甲 展品乙 applies when they end and start the two touching anchors.
    # A paragraph break would reset the matcher instead.
    cross_anchor = {
        "job_id": "EXTRA-1-run-on-and-segment",
        "anchors": [
            {"id": "P1", "words": [_word("序章", loss=1), _word("展品甲", loss=5)]},
            {"id": "P2", "words": [_word("展品乙", loss=5), _word("尾声", loss=1)]},
        ],
        "joins": [{"left": "P1", "right": "P2", "mode": RUN}],
        "forbidden_phrases": [["展品甲", "展品乙"]],
    }

    # Same content, but the print shop declares a true paragraph break: the
    # banned co-branding cannot span the break, so zero deletions are needed.
    broken = json.loads(json.dumps(cross_anchor))
    broken["job_id"] = "EXTRA-2-true-segment"
    broken["joins"] = [{"left": "P1", "right": "P2", "mode": SEGMENT}]

    # Only received public revisions are eligible.  The unreceived internal
    # draft must be invisible even though it would be cheaper to set.
    versions = {
        "job_id": "EXTRA-3-only-received-revision-counts",
        "anchors": [
            {
                "id": "V1",
                "forced_keep_positions": [0, 2],
                "versions": [
                    {
                        "id": "internal-draft",
                        "received": False,
                        "source": "museum-inbox/MX-draft",
                        "words": [_word("云", force_keep=True), _word("帆")],
                    },
                    {
                        "id": "public-r1",
                        "received": True,
                        "source": "exchange/public-r1.json",
                        "words": [
                            _word("云", force_keep=True),
                            _word("山"),
                            _word("灯", force_keep=True),
                        ],
                    },
                ],
            }
        ],
        "forbidden_phrases": [["云", "山"]],
    }

    # Lexicographic tie-break: two different single-word deletions have equal
    # loss; retaining the earlier original position must win.
    tie = {
        "job_id": "EXTRA-4-lexicographic-tie",
        "anchors": [
            {
                "id": "T1",
                "forced_keep_positions": [0, 3],
                "words": [
                    _word("甲", force_keep=True),
                    _word("乙"),
                    _word("丙"),
                    _word("丁", force_keep=True),
                ],
            }
        ],
        "forbidden_phrases": [["乙", "丙"]],
    }

    # A zero-change book: nothing is cut, yet the final text still has to pass
    # the full re-check (whole-word integrity, bans, losses, adjacency).
    untouched = {
        "job_id": "EXTRA-5-zero-change-still-verified",
        "anchors": [
            {"id": "Z1", "words": [_word("春"), _word("夏"), _word("秋"), _word("冬")]}
        ],
        "forbidden_phrases": [["春", "冬"]],
    }
    return [cross_anchor, broken, versions, tie, untouched]


def run_typeset_demo(root: Path) -> Dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = _story_jobs() + _extra_jobs()
    checks: List[Dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(name if detail is None else f"{name}: {detail}")

    results: List[Dict[str, Any]] = []
    for job in jobs:
        result = solve_typeset(job)
        if result["status"] == "feasible":
            verification = verify_result(job, result)
            check(
                f"{job['job_id']} proof sheet independently verifies",
                verification["ok"],
                verification["errors"],
            )
        else:
            # An infeasible ticket is retained, not typeset; it must at least
            # carry the work-order marker and identify the blocking anchor.
            check(
                f"{job['job_id']} retains a work order instead of guessing",
                result["work_order"] is True and bool(result.get("anchor")),
                result,
            )
        results.append(result)

    by_id = {r["job_id"]: r for r in results}

    first = by_id["STORY-1-drop-shan"]
    check("story 1 is feasible", first["status"] == "feasible")
    check("story 1 final text is 云 灯", first["segments"] == [["云", "灯"]], first["segments"])
    check("story 1 loss is two single-word deletions", first["total_loss"] == 2)
    check(
        "story 1 retained positions are 0 and 3",
        [(p["anchor"], p["position"]) for p in first["retained_positions"]] == [("L1", 0), ("L1", 3)],
    )
    check(
        "story 1 reports the real adjacency 云-灯",
        [(p["left"]["text"], p["right"]["text"]) for p in first["adjacency"]] == [("云", "灯")],
    )

    boat = by_id["STORY-2-received-boat-revision"]
    check("story 2 sets the received boat revision", boat["status"] == "feasible")
    check("story 2 final text is 云 舟 灯", boat["segments"] == [["云", "舟", "灯"]], boat["segments"])
    check("story 2 only pays the forced 桥 deletion", boat["total_loss"] == 1)

    locked = by_id["STORY-3-shan-protected"]
    check("story 3 is retained as an infeasible work order", locked["status"] == "infeasible")
    check("story 3 keeps the ticket rather than guessing", locked["work_order"] is True)

    run_on = by_id["EXTRA-1-run-on-and-segment"]
    check("run-on ban forces one exhibit name away", run_on["status"] == "feasible")
    flat = [w for segment in run_on["segments"] for w in segment]
    check("no banned co-branding survives the run-on boundary",
          ("展品甲", "展品乙") not in zip(flat, flat[1:]), flat)
    check("run-on minimum loss is one exhibit name (5)", run_on["total_loss"] == 5)

    broken = by_id["EXTRA-2-true-segment"]
    check("paragraph break needs no deletion", broken["total_loss"] == 0)
    check(
        "paragraph break keeps both segments intact",
        broken["segments"] == [["序章", "展品甲"], ["展品乙", "尾声"]],
        broken["segments"],
    )
    check(
        "no adjacency is reported across the break",
        all(pair["boundary"] != "across-break" for pair in broken["adjacency"]),
    )

    versions = by_id["EXTRA-3-only-received-revision-counts"]
    check("unreceived internal draft is never chosen", versions["status"] == "feasible")
    check(
        "solver uses the received public revision",
        versions["anchors"][0]["version"] == "public-r1",
    )
    check(
        "received revision still needs one deletion to break 云 山",
        versions["segments"] == [["云", "灯"]],
        versions["segments"],
    )
    check("result carries the packet source", versions["anchors"][0]["source"] == "exchange/public-r1.json")

    tie = by_id["EXTRA-4-lexicographic-tie"]
    check("tie-break book is feasible", tie["status"] == "feasible")
    check(
        "equal loss keeps the earlier original position (drop 丙, keep 乙)",
        tie["segments"] == [["甲", "乙", "丁"]],
        tie["segments"],
    )
    check("tie-break loss is one deletion", tie["total_loss"] == 1)

    untouched = by_id["EXTRA-5-zero-change-still-verified"]
    check("zero-change book passes verification untouched", untouched["total_loss"] == 0)
    check(
        "zero-change book renders all four original words",
        untouched["segments"] == [["春", "夏", "秋", "冬"]],
    )
    check(
        "zero-change book still lists every true adjacency",
        len(untouched["adjacency"]) == 3,
    )

    for job, result in zip(jobs, results):
        (root / f"{job['job_id']}.job.json").write_text(
            safe_json_dumps(job), encoding="utf-8"
        )
        (root / f"{job['job_id']}.proof.json").write_text(
            safe_json_dumps(result), encoding="utf-8"
        )

    report = {
        "ok": all(c["ok"] for c in checks),
        "check_count": len(checks),
        "checks": checks,
        "results": [
            {
                "job_id": r["job_id"],
                "status": r["status"],
                "total_loss": r.get("total_loss"),
                "final_text": r.get("final_text"),
            }
            for r in results
        ],
    }
    (root / "typeset-report.json").write_text(safe_json_dumps(report), encoding="utf-8")

    lines = ["# Typeset authorization demo report", ""]
    lines.append(f"All {len(checks)} checks passed." if report["ok"] else "Some checks failed.")
    lines.append("")
    for r in results:
        if r["status"] == "feasible":
            lines.append(
                f"- {r['job_id']}: loss={r['total_loss']} 成书=「{r['final_text']}」"
            )
        else:
            lines.append(f"- {r['job_id']}: 停印工单（{r['reason']}）— {r['detail']}")
    lines.append("")
    (root / "TYPESET-REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return report
