"""Execute a notebook with nbclient, without importing nbconvert."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    notebook = nbformat.read(input_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=None,
        resources={"metadata": {"path": str(input_path.parent)}},
    )

    try:
        client.execute()
    finally:
        # Preserve partial outputs and the failing cell when execution raises.
        nbformat.write(notebook, output_path)


if __name__ == "__main__":
    main()
