import sys
from pathlib import Path
from threading import Event

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from averaging_pilot import collect  # noqa: E402


def test_collect_sums_each_snapshot_into_its_windows_and_deletes_it(tmp_path: Path) -> None:
    for games in (1_000, 2_000, 3_000, 4_000):
        np.savez(tmp_path / f"games_{games}.npz", weights=np.full(3, games, dtype=np.float32))
    (tmp_path / "latest.npz").touch()
    (tmp_path / "games_5000.npz.tmp").touch()
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    finished = Event()
    finished.set()

    collect(tmp_path, {"broad": 1_000, "recent": 3_000}, sums, counts, finished)

    assert counts == {"broad": 3, "recent": 1}
    assert np.array_equal(sums["broad"] / counts["broad"], np.full(3, 3_000.0))
    assert np.array_equal(sums["recent"], np.full(3, 4_000.0))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["games_5000.npz.tmp", "latest.npz"]
