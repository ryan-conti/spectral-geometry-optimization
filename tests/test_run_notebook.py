import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Thread

import pytest

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("nbclient")
pytest.importorskip("ipykernel")

RUNNER = Path(__file__).resolve().parents[1] / "run_notebook.py"


@pytest.fixture
def kernel_environment(tmp_path):
    kernel_dir = tmp_path / "kernels" / "test-kernel"
    kernel_dir.mkdir(parents=True)
    (kernel_dir / "kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Test kernel",
        "language": "python",
    }), encoding="utf-8")
    environment = os.environ.copy()
    environment["JUPYTER_PATH"] = str(tmp_path)
    return environment


def _notebook(path, *sources):
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(source) for source in sources],
        metadata={"kernelspec": {
            "name": "test-kernel", "display_name": "Test kernel", "language": "python",
        }},
    )
    nbformat.write(notebook, path)


def test_streams_live_cell_output_and_saves_results(tmp_path, kernel_environment):
    path = tmp_path / "sample.ipynb"
    _notebook(
        path,
        "import time\nprint('live progress', flush=True)\ntime.sleep(3)\nprint('finished')",
        "from IPython.display import display\ndisplay({'answer': 42})",
        "from IPython.display import display\n"
        "display({'text/plain': '<pandas.io.formats.style.Styler object>', "
        "'text/html': '<table><tr><th>score</th><th>value</th></tr>"
        "<tr><td>A</td><td>12.3</td></tr></table>'}, raw=True)",
    )
    process = subprocess.Popen(
        [sys.executable, "-u", str(RUNNER), str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=kernel_environment,
    )
    lines = []
    received = Queue()

    def read_output():
        for line in process.stdout:
            lines.append(line)
            received.put(line)

    reader = Thread(target=read_output, daemon=True)
    reader.start()
    try:
        while "live progress" not in received.get(timeout=30):
            pass
        assert process.poll() is None
        assert process.wait(timeout=30) == 0
        reader.join(timeout=5)
        stdout = "".join(lines)
        stderr = process.stderr.read()
        assert "Cell 1 [" in stdout
        assert "finished" in stdout
        assert "Cell 2 [" in stdout
        assert "'answer': 42" in stdout
        assert "score | value\nA | 12.3" in stdout
        assert "Executed notebook saved:" in stdout
        assert "Traceback" not in stderr
        saved = nbformat.read(path, as_version=4)
        assert "".join(output.text for output in saved.cells[0].outputs) == (
            "live progress\nfinished\n"
        )
        assert saved.cells[1].outputs[0].data["text/plain"] == "{'answer': 42}"
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def test_failure_logs_context_without_overwriting_notebook(tmp_path, kernel_environment):
    path = tmp_path / "failure.ipynb"
    _notebook(
        path,
        "import sys\nprint('before failure')\nprint('warning', file=sys.stderr)\n"
        "raise ValueError('bad result')",
        "print('must not run')",
    )
    original = path.read_bytes()
    result = subprocess.run(
        [sys.executable, "-u", str(RUNNER), str(path)],
        capture_output=True,
        text=True,
        env=kernel_environment,
        timeout=30,
    )

    assert result.returncode == 1
    assert "before failure" in result.stdout
    assert "must not run" not in result.stdout
    assert "Cell 1 [" in result.stderr
    assert "warning" in result.stderr
    assert "ValueError: bad result" in result.stderr
    assert "\x1b[" not in result.stderr
    assert "CellExecutionError" not in result.stderr
    assert path.read_bytes() == original
