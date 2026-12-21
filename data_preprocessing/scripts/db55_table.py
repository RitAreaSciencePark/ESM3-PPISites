#!/usr/bin/env python3
"""Extract the heterodimer cases of Docking Benchmark 5.5 from its Excel-exported HTML table.

A case is a heterodimer when its Multimer column is empty (no oligomer had to
be built for the receptor or the ligand).  Only those cases are written.
"""
import argparse
import csv
import re
from html.parser import HTMLParser
from pathlib import Path

from run_info import announce

COLUMNS = ["difficulty", "complex", "category", "pdb1", "protein1", "hetatm1",
           "pdb2", "protein2", "hetatm2", "irmsd", "dasa", "multimer"]
DIFFICULTY = re.compile(r"(Rigid-body|Medium Difficulty|Difficult)")


class RowParser(HTMLParser):
    """Collect the text of the cells of every table row."""

    def __init__(self) -> None:
        """Start with no rows and no open cell."""
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        """Open a row or a cell."""
        if tag == "tr":
            self._row = []
        elif tag == "td":
            self._cell = ""

    def handle_data(self, data: str) -> None:
        """Add text to the open cell."""
        if self._cell is not None:
            self._cell += data

    def handle_endtag(self, tag: str) -> None:
        """Close a cell or a row, with whitespace normalized."""
        if tag == "td" and self._cell is not None:
            self._row.append(" ".join(self._cell.split()))
            self._cell = None
        elif tag == "tr":
            self.rows.append(self._row)


def extract_cases(html_path: Path) -> list[list[str]]:
    """Return the benchmark cases as rows of COLUMNS, with the difficulty section added."""
    parser = RowParser()
    parser.feed(html_path.read_text(encoding="cp1252"))
    cases, difficulty = [], ""
    for row in parser.rows:
        if row[:1] == ["info"]:
            cases.append([difficulty] + row[1:12])
        elif len(row) > 1 and DIFFICULTY.match(row[1]):
            difficulty = DIFFICULTY.match(row[1]).group(1)
    return cases


def main() -> None:
    """Write the heterodimer cases to a TSV."""
    announce("db55_table.py")
    arg_parser = argparse.ArgumentParser(description=__doc__)
    arg_parser.add_argument("--input", type=Path, required=True, help="DB5.5 HTML table")
    arg_parser.add_argument("--output", type=Path, required=True, help="output TSV")
    args = arg_parser.parse_args()

    cases = extract_cases(args.input)
    heterodimers = [case for case in cases if not case[COLUMNS.index("multimer")]]
    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(COLUMNS)
        writer.writerows(heterodimers)
    print(f"{len(cases)} cases, {len(heterodimers)} heterodimers -> {args.output}")


if __name__ == "__main__":
    main()
