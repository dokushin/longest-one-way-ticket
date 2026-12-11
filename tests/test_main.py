from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import unittest

import main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FILE = PROJECT_ROOT / "tests" / "data" / "sample.txt"


class TestMainBasic(unittest.TestCase):
    """Step 1 最小構成の基本動作を確認するテスト。"""

    def test_sample_input_returns_longest_cycle(self) -> None:
        sample_text = SAMPLE_FILE.read_text(encoding="utf-8")
        edges = main.parse_edges(sample_text)
        graph = main.build_graph(edges)
        distance, path = main.find_longest_path(graph)

        self.assertTrue(math.isclose(distance, 17.05, rel_tol=1e-9, abs_tol=1e-12))
        self.assertEqual(path, [1, 2, 3, 4, 1])

    def test_format_output_uses_strict_crlf(self) -> None:
        formatted = main.format_output([1, 2, 3, 4, 1])
        self.assertEqual(formatted, b"1\r\n2\r\n3\r\n4\r\n1\r\n")

    def test_cli_sample_input_stdout_crlf(self) -> None:
        sample_bytes = SAMPLE_FILE.read_bytes()
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main.py")],
            input=sample_bytes,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        self.assertEqual(result.stdout, b"1\r\n2\r\n3\r\n4\r\n1\r\n")


if __name__ == "__main__":
    unittest.main()
