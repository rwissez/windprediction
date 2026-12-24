import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from src.multistep.visualize import read_csv_or_skip, save_figure


def test_missing_figure_input_prints_skip_message(tmp_path, capsys):
    assert read_csv_or_skip(tmp_path / "missing.csv") is None
    assert "skip" in capsys.readouterr().out.lower()


def test_saved_png_uses_300_dpi(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0,1],[0,1])
    path = tmp_path / "chart.png"
    save_figure(fig, path)
    with Image.open(path) as image:
        assert image.info["dpi"][0] == pytest.approx(300, abs=1)
