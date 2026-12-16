import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core  # noqa: E402
import mimic  # noqa: E402


def test_mimic_main_mocked(tmp_path, monkeypatch):
    true_expr = str(core.true_delta_sympy(0.5, 0.5))
    fake_selected = {
        "pareto_index": 0,
        "complexity": 1,
        "raw_equation": true_expr,
        "train_mse": 0.0,
    }

    def fake_fit(seed, train):
        return [], fake_selected

    monkeypatch.setattr(mimic.real, "fit_and_select_seed", fake_fit)
    monkeypatch.setattr(mimic, "ARTIFACTS_DIR", tmp_path)
    assert mimic.main() == 0
    assert (tmp_path / "mimic.csv").exists()
    assert (tmp_path / "mimic_points.csv").exists()
