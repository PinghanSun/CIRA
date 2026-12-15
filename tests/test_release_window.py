"""Import eligibility must survive failed audits, eviction and restarts."""

import json
from pathlib import Path
import tempfile
import unittest

from softcas.releases import release_window, available_releases, restore_releases
from softcas.state import State, Structure, FitSettings
from softcas.storage import BoundedStore, CheckpointStore
from softcas.verify_releases import check


def state(i, members=()):
    return State(
        Structure((1, 0, 0, 0, 0, 0), 1 / 8),
        FitSettings(0.001, 0.001),
        members,
        (),
        tuple((k, 0.0) for k in members),
        json.dumps({"version": i}),
    )


def acknowledged(incumbent, candidate):
    return dict(
        incumbent=incumbent.hash,
        locked=candidate.hash,
        deployed=candidate.hash,
        released=True,
        activation=dict(candidate=candidate.hash, receipt="receipt"),
    )


class TestReleases(unittest.TestCase):
    def test_all_equality_cases_and_dependency_masks(self):
        result = check()
        self.assertEqual(result["transitions"], 256)
        self.assertEqual(result["unacknowledged_rejected"], 128)

    def test_failed_activation_keeps_only_published_versions_on_resume(self):
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(BoundedStore(td, 1 << 20))
            initial, first = state(0), state(1)
            store.save(initial)
            history = release_window(
                [], acknowledged(initial, first), first, remote=True
            )
            store.pin("released", history)
            for i in range(2, 13):
                rejected = state(i)
                store.save(rejected)
                audit = dict(
                    incumbent=first.hash,
                    locked=rejected.hash,
                    deployed=first.hash,
                    released=False,
                    activation_error="refused",
                )
                history = release_window(history, audit, first, remote=True)
            self.assertEqual(len(store.index), 13)
            hashes = [s.hash for s in history]
            reopened = CheckpointStore(BoundedStore(Path(td), 1 << 20))
            self.assertEqual(restore_releases(reopened, hashes, first), [first])
            self.assertEqual(reopened.store.pins["released"], {store.index[first.hash]})
            with self.assertRaises(ValueError):
                restore_releases(reopened, hashes * 2, first)
            with self.assertRaises(ValueError):
                restore_releases(reopened, hashes, initial)
            reopened.store._path(store.index[first.hash]).write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                restore_releases(reopened, hashes, first)

    def test_newest_distinct_only_no_backfill_if_dependency_missing(self):
        window, active = [], state(0)
        for i in range(1, 11):
            new = state(i, ("a", "b") if i == 9 else ())
            window = release_window(window, acknowledged(active, new), new, remote=True)
            active = new
        self.assertEqual(len(window), 8)
        self.assertEqual(
            available_releases(window, {"a"}),
            [state(10)] + [state(i) for i in range(8, 2, -1)],
        )
        self.assertEqual(available_releases(window, {"a", "b"}), window)
        moved = release_window(
            window, acknowledged(active, state(5)), state(5), remote=True
        )
        self.assertEqual(
            [x.hash for x in moved],
            [state(5).hash] + [x.hash for x in window if x != state(5)],
        )

    def test_reject_mismatched_acknowledgement_and_invalid_bounds(self):
        a, b = state(0), state(1)
        for override in (
            {"activation": {}},
            {"activation": {"candidate": a.hash, "receipt": "wrong"}},
            {"locked": a.hash},
            {"deployed": a.hash},
            {"released": False},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                release_window([], {**acknowledged(a, b), **override}, b, remote=True)
        for bad in (0, -1, 9, True, 1.5):
            with self.assertRaises(ValueError):
                release_window([], acknowledged(a, b), b, limit=bad)
