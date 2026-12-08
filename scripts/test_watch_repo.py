#!/usr/bin/env python3
"""Unit tests for scripts/watch_repo.py (no network calls)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_repo  # noqa: E402


class TestWatchRepo(unittest.TestCase):
    def test_null_reaction_and_deleted_user(self):
        # Regression fixture from issue #21
        rx = {"nodes": [None, {"content": "THUMBS_UP", "user": {"login": "member"}}]}
        self.assertEqual(watch_repo.format_reactions(rx), "THUMBS_UP:1(member)")

        rx_ghost = {"nodes": [None, {"content": "THUMBS_DOWN", "user": None}]}
        self.assertEqual(watch_repo.format_reactions(rx_ghost), "THUMBS_DOWN:1(ghost)")

    def test_summarize_skips_null_nodes(self):
        snapshot = {
            "data": {
                "repository": {
                    "defaultBranchRef": {
                        "target": {
                            "oid": "abcdef1234567890",
                            "committedDate": "2026-12-08T10:00:00Z",
                            "messageHeadline": "Test commit",
                        }
                    },
                    "issues": {
                        "nodes": [
                            None,
                            {
                                "number": 1,
                                "title": "Test issue",
                                "author": None,
                                "createdAt": "2026-12-08T10:00:00Z",
                                "lastEditedAt": None,
                                "comments": {
                                    "totalCount": 1,
                                    "nodes": [
                                        None,
                                        {
                                            "author": {"login": "alice"},
                                            "createdAt": "2026-12-08T10:01:00Z",
                                            "body": "hello",
                                        },
                                    ],
                                },
                                "reactions": {
                                    "nodes": [
                                        None,
                                        {"content": "THUMBS_UP", "user": {"login": "member"}},
                                    ]
                                },
                            },
                        ]
                    },
                    "pullRequests": {
                        "nodes": [
                            None,
                            {
                                "number": 2,
                                "title": "Test PR",
                                "author": {"login": "bob"},
                                "createdAt": "2026-12-08T10:02:00Z",
                                "lastEditedAt": None,
                                "headRefOid": "1234567890abcdef",
                                "commits": {"nodes": [None]},
                                "comments": {"totalCount": 0, "nodes": [None]},
                                "reactions": {
                                    "nodes": [
                                        None,
                                        {"content": "THUMBS_UP", "user": {"login": "member"}},
                                    ]
                                },
                            },
                        ]
                    },
                }
            }
        }
        out = watch_repo.summarize(snapshot)
        self.assertIn("THUMBS_UP:1(member)", out)
        self.assertIn("[ghost] Test issue", out)
        self.assertIn("PR #2 [bob] Test PR", out)

    def test_watch_until_change_and_query_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            sf = Path(tmp) / "state.json"
            snaps = [{"v": "A"}, {"v": "A"}, {"v": "B"}]
            calls, sleeps = [], []

            def fetch():
                calls.append(len(calls))
                return snaps[len(calls) - 1]

            result = watch_repo.watch_until_change(fetch, sf, 10.0, sleep_fn=sleeps.append)
            self.assertEqual(result, {"v": "B"})
            self.assertEqual(len(calls), 3)
            self.assertEqual(sleeps, [10.0, 10.0])
            self.assertEqual(json.loads(sf.read_text()), {"v": "B"})

            def fail_fetch():
                raise SystemExit(1)

            with self.assertRaises(SystemExit) as ctx:
                watch_repo.watch_until_change(
                    fail_fetch, sf, 10.0,
                    sleep_fn=lambda _: self.fail("should not sleep on failure"),
                )
            self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
