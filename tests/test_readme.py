"""The README's Python code runs as written, from top to bottom."""
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "README.md").is_file(), reason="README not available")
def test_readme_code_runs_in_order(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"),
                        flags=re.DOTALL)
    assert len(blocks) > 5
    namespace = {}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    plt.close("all")
    # The tutorial's fit: the disc is a ring, with a compact spot on the donor.
    dop, tomogram = namespace["dop"], namespace["tomogram"]
    assert dop.fit_diagnostics["weight_mode"] == 2
    vy, vx = np.unravel_index(np.nanargmax(tomogram), tomogram.shape)
    velocity = np.linspace(-dop.vell[-1], dop.vell[-1], tomogram.shape[0])
    assert abs(velocity[vx]) < 120 and 200 < velocity[vy] < 420


def test_packaged_sample_script_matches_the_repository_copy():
    packaged = ROOT / "pydoppler" / "test_data" / "sample_script.py"
    assert packaged.read_bytes() == (ROOT / "sample_script.py").read_bytes()
