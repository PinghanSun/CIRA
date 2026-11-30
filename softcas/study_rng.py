"""Random streams for the registered study matrix."""

import hashlib
import json
from functools import lru_cache

import numpy as np

from .paths import configuration_root


@lru_cache(maxsize=1)
def registered_seeds():
    return json.loads((configuration_root() / "study_random_seeds.json").read_bytes())


def study_rng(study, *key):
    name = "|".join(map(str, key))
    seed = registered_seeds()[study].get(name)
    if seed is None:
        token = f"{study}|{name}".encode()
        seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
    return np.random.default_rng(seed)
