"""Finite-state checks for the release-window transition and import filter."""

from dataclasses import dataclass
import json

from .releases import LIMIT, available_releases, release_window


@dataclass(frozen=True)
class Version:
    hash: str

    @property
    def C(self):
        # One independent bit per version represents "all dependencies available".
        return (self.hash,)


def check():
    transitions = filters = rejected = 0
    # The implementation only compares identities for equality. A new successful
    # candidate is either an older retained identity or a distinct identity.
    for limit in range(1, LIMIT + 1):
        for size in range(limit + 1):
            old = [Version(str(i)) for i in range(size)]
            active = old[0] if old else Version("initial")
            for candidate in [Version("new"), *old[1:]]:
                for passed in (False, True):
                    deployed = candidate if passed else active
                    event = dict(
                        incumbent=active.hash,
                        locked=candidate.hash,
                        deployed=deployed.hash,
                        released=passed,
                    )
                    if passed:
                        try:
                            release_window(
                                old, event, deployed, remote=True, limit=limit
                            )
                        except ValueError:
                            rejected += 1
                        else:
                            raise AssertionError("Unacknowledged remote release")
                        event["activation"] = dict(
                            candidate=candidate.hash, receipt="ok"
                        )
                    history = list(reversed(old))
                    if passed:
                        history.append(candidate)
                    expected = list(dict.fromkeys(reversed(history)))[:limit]
                    result = release_window(
                        old, event, deployed, remote=True, limit=limit
                    )
                    if result != expected:
                        raise AssertionError((limit, old, event, result, expected))
                    transitions += 1
                    for mask in range(1 << len(result)):
                        subset = [s for j, s in enumerate(expected) if mask & (1 << j)]
                        cache = {s.hash for s in subset} | {"unpublished", "evicted"}
                        if available_releases(result, cache) != subset:
                            raise AssertionError((result, subset))
                        filters += 1
    return {
        "max_versions": LIMIT,
        "transitions": transitions,
        "unacknowledged_rejected": rejected,
        "dependency_masks_checked": filters,
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
