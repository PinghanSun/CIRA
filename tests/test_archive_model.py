"""Finite-state checks for archive retention and rejected updates."""

from collections import deque
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import unittest

from softcas.cache import PackageCache
from softcas.controller import Archive, Scored


def scored(key, gain):
    return Scored(SimpleNamespace(hash=key, C=(key,)), 0.5 + gain, gain, "config")


class ArchiveModelTests(unittest.TestCase):
    def test_reachable_archives(self):
        entry = scored("c", 0)
        for capacity in (2, 3, 4):
            for gains in product((-0.25, 0, 0.25), repeat=3):
                states = {key: scored(key, gain) for key, gain in zip("abd", gains)}
                states["c"] = entry
                cache = PackageCache(1024, ())
                archive = Archive(entry.state, entry.ap, capacity, cache)
                initial = frozenset({"c"})
                pending = deque([(initial, archive)])
                visited = {initial}
                while pending:
                    seen, current = pending.popleft()
                    for key, candidate in states.items():
                        updated = deepcopy(current)
                        updated.insert(candidate)
                        history = seen | {key}
                        order = sorted(history, key=lambda k: (-states[k].utility, k))
                        wanted = ["c"] + [k for k in order if k != "c"][: capacity - 1]
                        self.assertEqual(set(updated.items), set(wanted))
                        self.assertEqual(updated.champion.state.hash, order[0])
                        self.assertEqual(updated.cache.pins["archive"], set(wanted))
                        if history not in visited:
                            visited.add(history)
                            pending.append((history, updated))
                self.assertEqual(len(visited), 8)

    def test_rejected_transition_restores_archive_and_pins(self):
        cache = PackageCache(1024, (), allowed_package=lambda k: k != "denied")
        entry = scored("entry", 0)
        archive = Archive(entry.state, entry.ap, 2, cache)
        archive.insert(scored("kept", 0.1))
        before = dict(archive.items)
        pins = cache.pins["archive"]
        rejected = scored("denied", 0.4)
        with self.assertRaises(ValueError):
            archive.insert(rejected)
        self.assertEqual(archive.items, before)
        self.assertEqual(cache.pins["archive"], pins)
        with self.assertRaises(ValueError):
            archive.merge([scored("intermediate", 0.2), rejected])
        self.assertEqual(archive.items, before)
        self.assertEqual(cache.pins["archive"], pins)
