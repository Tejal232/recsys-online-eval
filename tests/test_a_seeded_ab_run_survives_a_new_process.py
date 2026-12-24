"""The simulator must reproduce across processes, not just within one.

`simulator.py` sells itself on "reproducible A/B runs" and `run()` seeds with
`cfg.seed + hash(policy_id) % 1000`. CPython salts `str.__hash__` per interpreter
(PYTHONHASHSEED), so a fresh process re-drew the logs even for an identical seed.
`test_run_is_deterministic_with_seed` compares two runs inside one process, where
the salt is constant by construction, so it could never observe this.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.simulator import FeedbackSimulator, SimulatorConfig, _stream_offset
from stub_policies import make_stub_policy

REPO = Path(__file__).resolve().parents[1]

_PROBE = """
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(r"{repo}") / "src"))
sys.path.insert(0, str(Path(r"{repo}") / "tests"))
import numpy as np, pandas as pd
from recsys.simulator import FeedbackSimulator, SimulatorConfig
from stub_policies import make_stub_policy
cfg = SimulatorConfig(n_requests=200, seed=11)
empty = pd.DataFrame({{"user_id": [], "item_id": [], "timestamp": [], "rating": [], "kind": []}})
log = FeedbackSimulator(np.arange(10), np.arange(30), empty, cfg).run(make_stub_policy(30), "A")
print(hashlib.md5(log["clicked"].to_numpy().tobytes()).hexdigest())
"""


def _empty_sim() -> FeedbackSimulator:
    empty = pd.DataFrame({"user_id": [], "item_id": [], "timestamp": [], "rating": [], "kind": []})
    return FeedbackSimulator(np.arange(10), np.arange(30), empty, SimulatorConfig(n_requests=50, seed=11))


def test_stream_offset_is_a_known_answer():
    """Pinned against the digest itself, so a future refactor cannot quietly reseed."""
    assert _stream_offset("A") == int.from_bytes(hashlib.sha256(b"A").digest()[:4], "big") % 1000
    assert _stream_offset("") == int.from_bytes(hashlib.sha256(b"").digest()[:4], "big") % 1000
    assert 0 <= _stream_offset("anything") < 1000


def test_distinct_policies_still_get_distinct_streams():
    assert _stream_offset("A") != _stream_offset("B")


def test_run_reproduces_across_interpreters_with_different_hash_salts():
    """The claim under test: same seed, different process, same log."""
    script = _PROBE.format(repo=str(REPO))
    digests = set()
    for salt in ("0", "1", "4242"):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=300,
            env={**os.environ, "PYTHONHASHSEED": salt},
        )
        assert proc.returncode == 0, proc.stderr[-800:]
        digests.add(proc.stdout.strip().splitlines()[-1])
    assert len(digests) == 1, f"seed 11 produced {len(digests)} distinct logs: {digests}"


def test_same_process_replay_is_unchanged():
    log1 = _empty_sim().run(make_stub_policy(30), "X")
    log2 = _empty_sim().run(make_stub_policy(30), "X")
    pd.testing.assert_frame_equal(log1, log2)
