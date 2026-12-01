from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from collab_editor.cli import main as cli_main
from collab_editor.typesetting import (
    RUN,
    SEGMENT,
    PhraseAutomaton,
    normalize_job,
    solve_typeset,
    verify_result,
)


def word(text, *, loss=1, force_keep=False, force_drop=False):
    item = {"text": text, "loss": loss}
    if force_keep:
        item["force_keep"] = True
    if force_drop:
        item["force_drop"] = True
    return item


def story_job(words, job_id="JOB"):
    return {
        "job_id": job_id,
        "anchors": [{"id": "L1", "words": words}],
        "forbidden_phrases": [["云", "山"]],
    }


class TypesettingTests(unittest.TestCase):
    def test_story_bridge_and_mountain_are_cut(self):
        job = story_job(
            [
                word("云", force_keep=True),
                word("桥", force_drop=True),
                word("山"),
                word("灯", force_keep=True),
            ],
            "STORY-1",
        )
        result = solve_typeset(job)
        self.assertEqual(result["status"], "feasible")
        self.assertEqual(result["segments"], [["云", "灯"]])
        self.assertEqual(result["total_loss"], 2)
        self.assertEqual(
            [(p["anchor"], p["position"]) for p in result["retained_positions"]],
            [("L1", 0), ("L1", 3)],
        )
        self.assertEqual(
            [(p["left"]["text"], p["right"]["text"]) for p in result["adjacency"]],
            [("云", "灯")],
        )
        self.assertTrue(verify_result(job, result)["ok"])

    def test_received_revision_with_boat_needs_no_extra_cut(self):
        job = story_job(
            [
                word("云", force_keep=True),
                word("桥", force_drop=True),
                word("舟"),
                word("灯", force_keep=True),
            ],
            "STORY-2",
        )
        result = solve_typeset(job)
        self.assertEqual(result["segments"], [["云", "舟", "灯"]])
        self.assertEqual(result["total_loss"], 1)
        dropped = result["anchors"][0]["dropped"]
        self.assertEqual([d["text"] for d in dropped], ["桥"])
        self.assertEqual(dropped[0]["reason"], "forced-drop")
        self.assertTrue(verify_result(job, result)["ok"])

    def test_protected_mountain_stops_the_press_with_work_order(self):
        job = story_job(
            [
                word("云", force_keep=True),
                word("桥", force_drop=True),
                word("山", force_keep=True),
                word("灯", force_keep=True),
            ],
            "STORY-3",
        )
        result = solve_typeset(job)
        self.assertEqual(result["status"], "infeasible")
        self.assertTrue(result["work_order"])
        self.assertEqual(result["anchor"], "L1")

    def test_forced_keep_and_drop_on_same_position_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_job(
                {
                    "anchors": [
                        {
                            "id": "L1",
                            "forced_keep_positions": [1],
                            "forced_drop_positions": [1],
                            "words": ["甲", "乙"],
                        }
                    ]
                }
            )

    def test_run_on_ban_crosses_anchor_boundary(self):
        job = {
            "job_id": "RUN",
            "anchors": [
                {"id": "P1", "words": [word("序章", loss=1), word("展品甲", loss=5)]},
                {"id": "P2", "words": [word("展品乙", loss=5), word("尾声", loss=1)]},
            ],
            "joins": [{"left": "P1", "right": "P2", "mode": RUN}],
            "forbidden_phrases": [["展品甲", "展品乙"]],
        }
        result = solve_typeset(job)
        # The ban is across the run-on boundary; cutting either exhibit name
        # (loss 5) is cheaper than rebuilding either anchor's other words.
        flat = [w for segment in result["segments"] for w in segment]
        self.assertNotIn(("展品甲", "展品乙"), zip(flat, flat[1:]))
        self.assertEqual(result["total_loss"], 5)
        self.assertTrue(verify_result(job, result)["ok"])

    def test_paragraph_break_resets_phrase_matching(self):
        job = {
            "job_id": "SEG",
            "anchors": [
                {"id": "P1", "words": [word("展品甲"), word("序章")]},
                {"id": "P2", "words": [word("展品乙"), word("尾声")]},
            ],
            "joins": [{"left": "P1", "right": "P2", "mode": SEGMENT}],
            "forbidden_phrases": [["展品甲", "展品乙"]],
        }
        result = solve_typeset(job)
        self.assertEqual(result["total_loss"], 0)
        self.assertEqual(result["segments"], [["展品甲", "序章"], ["展品乙", "尾声"]])
        boundaries = {p["boundary"] for p in result["adjacency"]}
        self.assertNotIn("across-break", boundaries)
        self.assertTrue(verify_result(job, result)["ok"])

    def test_unreceived_revision_is_never_typeset(self):
        job = {
            "job_id": "RECV",
            "anchors": [
                {
                    "id": "V1",
                    "forced_keep_positions": [0, 2],
                    "versions": [
                        {
                            "id": "internal",
                            "received": False,
                            "source": "museum-inbox/private",
                            "words": [word("云", force_keep=True), word("帆", force_keep=True)],
                        },
                        {
                            "id": "public-r1",
                            "received": True,
                            "source": "exchange/r1.json",
                            "words": [
                                word("云", force_keep=True),
                                word("山"),
                                word("灯", force_keep=True),
                            ],
                        },
                    ],
                }
            ],
            "forbidden_phrases": [["云", "山"]],
        }
        result = solve_typeset(job)
        self.assertEqual(result["anchors"][0]["version"], "public-r1")
        self.assertEqual(result["segments"], [["云", "灯"]])
        self.assertEqual(result["anchors"][0]["source"], "exchange/r1.json")
        self.assertTrue(verify_result(job, result)["ok"])

    def test_lexicographic_tie_keeps_earlier_position(self):
        # Either dropping 乙 or dropping 丙 breaks the 乙丙 ban at the same loss.
        # The retained-position sequence (0,1,3) is lex smaller than (0,2,3).
        job = {
            "job_id": "TIE",
            "anchors": [
                {
                    "id": "T1",
                    "forced_keep_positions": [0, 3],
                    "words": [
                        word("甲", force_keep=True),
                        word("乙"),
                        word("丙"),
                        word("丁", force_keep=True),
                    ],
                }
            ],
            "forbidden_phrases": [["乙", "丙"]],
        }
        result = solve_typeset(job)
        self.assertEqual(result["segments"], [["甲", "乙", "丁"]])
        self.assertEqual(result["total_loss"], 1)
        self.assertTrue(verify_result(job, result)["ok"])

    def test_zero_change_book_is_still_verified(self):
        job = {
            "job_id": "ZERO",
            "anchors": [{"id": "Z1", "words": [word("春"), word("夏"), word("秋"), word("冬")]}],
            "forbidden_phrases": [["春", "冬"]],
        }
        result = solve_typeset(job)
        self.assertEqual(result["total_loss"], 0)
        self.assertEqual(result["segments"], [["春", "夏", "秋", "冬"]])
        verdict = verify_result(job, result)
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["recomputed_loss"], 0)
        self.assertEqual(len(result["adjacency"]), 3)

    def test_verifier_detects_tampered_proof_sheet(self):
        job = story_job(
            [
                word("云", force_keep=True),
                word("桥", force_drop=True),
                word("山"),
                word("灯", force_keep=True),
            ]
        )
        result = solve_typeset(job)
        # Tamper with the proof: claim the banned adjacency anyway.
        result["anchors"][0]["kept"].append(
            {"anchor": "L1", "version": "public", "position": 2, "text": "山", "loss": 1}
        )
        result["segments"] = [["云", "山", "灯"]]
        verdict = verify_result(job, result)
        self.assertFalse(verdict["ok"])
        self.assertTrue(verdict["errors"])

    def test_automaton_matches_overlapping_and_suffix_bans(self):
        auto = PhraseAutomaton([["甲", "乙"], ["乙", "丙"], ["x", "甲", "乙"]])
        state = 0
        state = auto.transition(state, "甲")
        self.assertIsNotNone(state)
        self.assertIsNone(auto.transition(state, "乙"))  # 甲乙 banned
        state = auto.transition(0, "乙")
        self.assertIsNone(auto.transition(state, "丙"))  # 乙丙 banned
        # A prefix survives unrelated words.
        state = auto.transition(0, "x")
        state = auto.transition(state, "丁")
        self.assertEqual(state, 0)

    def test_dp_matches_exhaustive_enumeration(self):
        # Property test: small random jobs, checked against brute force over
        # every version choice and every whole-word keep/drop assignment.
        import itertools
        import random

        rng = random.Random(7319)
        vocab = ["云", "桥", "山", "灯", "舟", "甲", "乙", "丙"]

        def brute(job):
            anchors = job["anchors"]
            joins = [j["mode"] for j in job.get("joins", [RUN] * (len(anchors) - 1))]
            bans = [tuple(p) for p in job["forbidden_phrases"]]
            options = []
            for anchor in anchors:
                if "versions" in anchor:
                    options.append([v for v in anchor["versions"] if v.get("received", True)])
                else:
                    options.append([{"id": "public", "words": anchor["words"]}])
            best = None
            for combo in itertools.product(*options):
                mask_sets = []
                for anchor, version in zip(anchors, combo):
                    keep = set(anchor.get("forced_keep_positions", []))
                    drop = set(anchor.get("forced_drop_positions", []))
                    masks = []
                    for mask in range(1 << len(version["words"])):
                        if any((not (mask >> i & 1)) for i in keep):
                            continue
                        if any((mask >> i & 1) for i in drop):
                            continue
                        if any(
                            w.get("force_keep") and not (mask >> i & 1)
                            or w.get("force_drop") and (mask >> i & 1)
                            for i, w in enumerate(version["words"])
                        ):
                            continue
                        masks.append(mask)
                    mask_sets.append(masks)
                for masks in itertools.product(*mask_sets):
                    cost = 0.0
                    segments = [[]]
                    for ai, (version, mask) in enumerate(zip(combo, masks)):
                        if ai > 0 and joins[ai - 1] == SEGMENT:
                            segments.append([])
                        for i, w in enumerate(version["words"]):
                            if mask >> i & 1:
                                segments[-1].append(w["text"])
                            else:
                                cost += w.get("loss", 0)
                    if any(
                        tuple(segment[i:i + len(ban)]) == ban
                        for segment in segments
                        for ban in bans
                        for i in range(len(segment) - len(ban) + 1)
                    ):
                        continue
                    kept = tuple(
                        (ai, i)
                        for ai, (version, mask) in enumerate(zip(combo, masks))
                        for i in range(len(version["words"]))
                        if mask >> i & 1
                    )
                    candidate = (cost, kept)
                    if best is None or candidate < best:
                        best = candidate
            return best

        for _ in range(120):
            n_anchors = rng.randint(1, 2)
            anchors = []
            for ai in range(n_anchors):
                words = [
                    {"text": rng.choice(vocab), "loss": rng.randint(0, 3)}
                    for _ in range(rng.randint(1, 4))
                ]
                anchor = {"id": f"A{ai}"}
                if rng.random() < 0.3:
                    anchor["versions"] = [
                        {"id": "v0", "received": True, "words": words},
                        {
                            "id": "v1",
                            "received": rng.random() < 0.7,
                            "words": [
                                {"text": rng.choice(vocab), "loss": rng.randint(0, 3)}
                                for _ in range(rng.randint(1, 3))
                            ],
                        },
                    ]
                else:
                    anchor["words"] = words
                if rng.random() < 0.4:
                    length = len(anchor.get("words") or anchor["versions"][0]["words"])
                    anchor["forced_keep_positions"] = rng.sample(
                        range(length), rng.randint(0, min(2, length))
                    )
                anchors.append(anchor)
            joins = [
                {"left": f"A{i}", "right": f"A{i + 1}", "mode": rng.choice([RUN, SEGMENT])}
                for i in range(n_anchors - 1)
            ]
            job = {
                "job_id": "PROP",
                "anchors": anchors,
                "joins": joins,
                "forbidden_phrases": [
                    [rng.choice(vocab) for _ in range(rng.randint(2, 3))]
                    for _ in range(rng.randint(0, 2))
                ],
            }
            expected = brute(job)
            got = solve_typeset(job)
            if expected is None:
                self.assertEqual(got["status"], "infeasible")
                continue
            self.assertEqual(got["status"], "feasible")
            got_positions = tuple(
                (int(p["anchor"][1:]), p["position"]) for p in got["retained_positions"]
            )
            self.assertAlmostEqual(got["total_loss"], expected[0])
            self.assertEqual(got_positions, expected[1])
            self.assertTrue(verify_result(job, got)["ok"])

    def test_cli_typeset_and_verify_subcommands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            job_path = tmp_path / "job.json"
            proof_path = tmp_path / "proof.json"
            job_path.write_text(
                json.dumps(
                    story_job(
                        [
                            word("云", force_keep=True),
                            word("桥", force_drop=True),
                            word("山"),
                            word("灯", force_keep=True),
                        ]
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                code = cli_main(["typeset", "--job", str(job_path), "--out", str(proof_path)])
            self.assertEqual(code, 0)
            proof = json.loads(proof_path.read_text(encoding="utf-8"))
            self.assertEqual(proof["segments"], [["云", "灯"]])
            with redirect_stdout(io.StringIO()) as buf:
                code = cli_main(
                    ["verify-typeset", "--job", str(job_path), "--proof", str(proof_path)]
                )
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
