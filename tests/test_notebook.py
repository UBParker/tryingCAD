"""The committed notebook is executed, error-free, static and free of local paths.

Reads the .ipynb as JSON; it does not run the notebook.
"""

import json
import os
import re
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "octagon_columns.ipynb"
STATIC_MIME = {"text/plain", "image/png"}
ABSOLUTE_PATH = re.compile(
    r"/Users/|/home/|/private/|/tmp/|/var/folders/|/opt/|/usr/|[A-Za-z]:\\\\|file://"
)


@pytest.fixture(scope="module")
def text():
    return NOTEBOOK.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def nb(text):
    return json.loads(text)


def code_cells(nb):
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def test_valid_notebook_with_generic_kernel(nb):
    assert nb["nbformat"] == 4
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], (str, list))


def test_every_code_cell_executed_in_order(nb):
    counts = [c["execution_count"] for c in code_cells(nb)]
    assert counts == list(range(1, len(counts) + 1))


def test_no_errors_or_stderr(nb):
    for cell in code_cells(nb):
        for out in cell["outputs"]:
            assert out["output_type"] != "error"
            if out["output_type"] == "stream":
                assert out["name"] == "stdout"


def test_outputs_are_static_figures_and_text(nb):
    images = 0
    for cell in code_cells(nb):
        for out in cell["outputs"]:
            if out["output_type"] in ("display_data", "execute_result"):
                assert set(out["data"]) <= STATIC_MIME
                images += "image/png" in out["data"]
    assert images >= 7


def test_no_absolute_paths_or_home_directory(text):
    assert not ABSOLUTE_PATH.search(text)
    # The home directory as an absolute path only: its bare name can be an
    # ordinary word of the notebook.
    home = os.path.expanduser("~")
    assert home not in text


def test_home_directory_name_in_ordinary_text_is_not_a_path(text, monkeypatch):
    # A home directory whose name is an ordinary word of the notebook must not
    # trip the check; only absolute paths count.
    monkeypatch.setenv("HOME", "/Users/columns")
    assert "columns" in text
    test_no_absolute_paths_or_home_directory(text)
    with pytest.raises(AssertionError):
        test_no_absolute_paths_or_home_directory(text + " saved to /Users/columns/x.png")


def test_size_stays_small():
    assert NOTEBOOK.stat().st_size < 3 * 1024 * 1024
