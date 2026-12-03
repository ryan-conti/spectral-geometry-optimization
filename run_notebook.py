"""Execute a notebook while streaming readable cell output to job logs."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import sys

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class _TableText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None
        self.in_table = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.in_table = True
        elif self.in_table and tag == "tr":
            self.row = []
        elif self.row is not None and tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if self.cell is not None and tag in ("td", "th"):
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif self.row is not None and tag == "tr":
            self.rows.append(" | ".join(self.row))
            self.row = None
        elif tag == "table":
            self.in_table = False


def _display_text(data):
    text = data.get("text/plain")
    if text is not None and text.startswith("<pandas.io.formats.style.Styler"):
        table = _TableText()
        table.feed(data.get("text/html", ""))
        if table.rows:
            return "\n".join(table.rows)
    return text


def _cell_label(cell, index):
    first_line = next(
        (line.strip() for line in cell.source.splitlines() if line.strip()), ""
    )
    return f"Cell {index + 1} [{cell.get('id', 'no-id')}]: {first_line[:100]}"


def _write_text(stream, text):
    stream.write(_ANSI_ESCAPE.sub("", text))
    stream.flush()


class LoggingNotebookClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        message_type = msg["msg_type"]
        content = msg["content"]
        if message_type == "stream":
            stream = sys.stderr if content["name"] == "stderr" else sys.stdout
            if stream is sys.stderr:
                _write_text(stream, f"\n[{_cell_label(cell, cell_index)} stderr]\n")
            _write_text(stream, content["text"])
        elif message_type in ("display_data", "execute_result"):
            text = _display_text(content.get("data", {}))
            if text is not None:
                _write_text(sys.stdout, f"{text}\n")
            else:
                kinds = ", ".join(content.get("data", {}))
                _write_text(sys.stdout, f"[Rich output saved in notebook: {kinds}]\n")
        elif message_type == "error":
            _write_text(sys.stderr, f"\n[{_cell_label(cell, cell_index)} error]\n")
            _write_text(sys.stderr, "\n".join(content.get("traceback", [])) + "\n")
        return super().process_message(msg, cell, cell_index)


def _cell_started(cell, cell_index):
    if cell.cell_type == "code" and cell.source.strip():
        print(f"\n=== {_cell_label(cell, cell_index)} ===", flush=True)


def _cell_finished(cell, cell_index, execute_reply):
    status = execute_reply["content"]["status"]
    stream = sys.stderr if status == "error" else sys.stdout
    print(f"=== {_cell_label(cell, cell_index)}: {status} ===", file=stream, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    path = args.notebook.resolve()
    notebook = nbformat.read(path, as_version=4)
    client = LoggingNotebookClient(
        notebook,
        timeout=None,
        resources={"metadata": {"path": str(path.parent)}},
        on_cell_start=_cell_started,
        on_cell_executed=_cell_finished,
    )
    try:
        client.execute()
    except CellExecutionError as error:
        print(f"Notebook execution failed: {error.ename}: {error.evalue}", file=sys.stderr, flush=True)
        return 1
    nbformat.write(notebook, path)
    print(f"\nExecuted notebook saved: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
