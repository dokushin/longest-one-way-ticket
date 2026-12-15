from __future__ import annotations

import math
from pathlib import Path
import random
import subprocess
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# `python tests/test_main.py` の直接実行でも main を読み込めるようにする
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main

SAMPLE_FILE = PROJECT_ROOT / "tests" / "data" / "sample.txt"
REL_TOL = 1e-9
ABS_TOL = 1e-12


def validate_path(edges: list[main.Edge], path: list[int]) -> float:
    """出力経路が問題ルールを満たすか検証し、経路の総距離を返す。"""
    if not edges:
        if path:
            raise AssertionError(f"Expected empty path for empty graph, got {path}")
        return 0.0

    if len(path) < 2:
        raise AssertionError(f"Path must contain at least 2 stations, got {path}")

    is_cycle = path[0] == path[-1]
    if is_cycle:
        if len(path) < 3:
            raise AssertionError(f"Cycle must traverse at least 2 edges, got {path}")
        visited_nodes = path[:-1]
    else:
        visited_nodes = path

    if len(set(visited_nodes)) != len(visited_nodes):
        raise AssertionError(f"Path visits the same station twice: {path}")

    # 出力に辺IDは含まれないため、無向ペアごとの未使用重みを昇順で保持し最大重みから消費する
    available_weights: dict[tuple[int, int], list[float]] = {}
    for start_id, end_id, distance in edges:
        pair = (start_id, end_id) if start_id < end_id else (end_id, start_id)
        available_weights.setdefault(pair, []).append(distance)
    for weights in available_weights.values():
        weights.sort()

    total_distance = 0.0
    for u, v in zip(path, path[1:]):
        pair = (u, v) if u < v else (v, u)
        weights = available_weights.get(pair)
        if not weights:
            raise AssertionError(f"Missing or already-used edge between {u} and {v} in {path}")
        # 同じ無向ペアを2回通るのは2駅往復の閉路のときだけなので、未使用の最大重みを選んでよい
        total_distance += weights.pop()

    return total_distance


def naive_find_longest_path(edges: list[main.Edge]) -> tuple[float, list[int]]:
    """最適化後の検証用基準として残す、素朴な再帰 DFS（Step 1〜2 のベースライン実装）。"""
    # 本番の build_graph に前処理や縮約が入っても影響を受けないよう、edges から自前で構築する
    graph: dict[int, list[tuple[int, float, int]]] = {}
    for edge_id, (start_id, end_id, distance) in enumerate(edges):
        graph.setdefault(start_id, []).append((end_id, distance, edge_id))
        graph.setdefault(end_id, []).append((start_id, distance, edge_id))

    if not graph:
        return 0.0, []

    best_distance = -1.0
    best_path: list[int] = []

    def update_best(candidate_distance: float, candidate_path: list[int]) -> None:
        nonlocal best_distance, best_path
        if best_distance >= 0.0 and math.isclose(
            candidate_distance, best_distance, rel_tol=REL_TOL, abs_tol=ABS_TOL
        ):
            return
        if candidate_distance > best_distance:
            best_distance = candidate_distance
            best_path = list(candidate_path)

    def dfs(
        start_node: int,
        current_node: int,
        current_distance: float,
        path: list[int],
        visited: set[int],
        used_edges: set[int],
    ) -> None:
        for next_node, weight, edge_id in graph[current_node]:
            if edge_id in used_edges:
                continue

            if next_node == start_node:
                update_best(current_distance + weight, path + [start_node])
                continue

            if next_node in visited:
                continue

            next_distance = current_distance + weight
            path.append(next_node)
            visited.add(next_node)
            used_edges.add(edge_id)

            update_best(next_distance, path)
            dfs(start_node, next_node, next_distance, path, visited, used_edges)

            used_edges.remove(edge_id)
            visited.remove(next_node)
            path.pop()

    for start_node in sorted(graph):
        dfs(start_node, start_node, 0.0, [start_node], {start_node}, set())

    return best_distance, best_path


def generate_random_edges(
    rng: random.Random,
    min_nodes: int = 2,
    max_nodes: int = 7,
) -> list[main.Edge]:
    """比較テスト用の小規模ランダムグラフを生成する（距離0・多重辺・非連結を含む）。"""
    node_count = rng.randint(min_nodes, max_nodes)
    nodes = sorted(rng.sample(range(1, 100), node_count))

    def random_weight() -> float:
        kind = rng.random()
        if kind < 0.15:
            return 0.0
        if kind < 0.50:
            return float(rng.randint(1, 5))
        return round(rng.uniform(0.1, 20.0), 2)

    # 約25%の確率で2つの非連結成分に分け、連結・非連結の両方を検証する
    if node_count >= 4 and rng.random() < 0.25:
        split_index = rng.randint(2, node_count - 2)
        groups = [nodes[:split_index], nodes[split_index:]]
    else:
        groups = [nodes]

    edges: list[main.Edge] = []
    for group in groups:
        for node in group:
            other = rng.choice([candidate for candidate in group if candidate != node])
            edges.append((node, other, random_weight()))

        # 素朴な DFS の実行時間を抑えつつ、疎〜密・多重辺を幅広く生成する
        max_extra_edges = min(10, max(1, (len(group) * (len(group) - 1)) // 2))
        for _ in range(rng.randint(0, max_extra_edges)):
            u, v = rng.sample(group, 2)
            edges.append((u, v, random_weight()))

    return edges


def run_cli(input_bytes: bytes, timeout: float = 5.0) -> subprocess.CompletedProcess[bytes]:
    """main.py を標準入出力経由で実行するテスト用ヘルパー。"""
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py")],
        input=input_bytes,
        capture_output=True,
        check=False,
        timeout=timeout,
    )


class TestParseEdges(unittest.TestCase):
    """入力パーサの正常系・空入力・異常系を検証するテスト。"""

    def test_whitespace_mixed_newlines_empty_lines_and_bom(self) -> None:
        raw = "\ufeff  1 ,  2 ,  8.5  \r\n\n   \r\n2,3, 4\n3, 3, 9.9\r\n100000, 999999, 1.25"
        edges = main.parse_edges(raw)
        self.assertEqual(
            edges,
            [
                (1, 2, 8.5),
                (2, 3, 4.0),
                (100000, 999999, 1.25),
            ],
        )

    def test_empty_and_self_loop_only_inputs(self) -> None:
        self.assertEqual(main.parse_edges(""), [])
        self.assertEqual(main.parse_edges("   \r\n\n  "), [])
        self.assertEqual(main.parse_edges("1, 1, 5.0\r\n2, 2, 3.0\r\n"), [])

    def test_invalid_inputs_raise_value_error(self) -> None:
        invalid_cases = [
            "1, 2",
            "a, 2, 1.0",
            "0, 2, 1.0",
            "1, -1, 1.0",
            "1, 2, -0.5",
            "1, 2, nan",
            "1, 2, inf",
        ]
        for raw in invalid_cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                main.parse_edges(raw)


class TestLongestPath(unittest.TestCase):
    """最長経路探索のコア仕様と代表的な境界ケースを検証するテスト。"""

    def assert_valid_longest_path(
        self,
        edges: list[main.Edge],
        expected_distance: float,
    ) -> list[int]:
        """最長経路がルールを満たし、総距離が期待値と一致することを検証する。"""
        distance, path = main.find_longest_path(main.build_graph(edges))
        validated_distance = validate_path(edges, path)
        self.assertTrue(
            math.isclose(distance, expected_distance, rel_tol=REL_TOL, abs_tol=ABS_TOL),
            f"reported distance {distance} != expected {expected_distance} (path={path})",
        )
        self.assertTrue(
            math.isclose(validated_distance, expected_distance, rel_tol=REL_TOL, abs_tol=ABS_TOL),
            f"validated distance {validated_distance} != expected {expected_distance} (path={path})",
        )
        return path

    def test_sample_input_returns_longest_cycle(self) -> None:
        sample_text = SAMPLE_FILE.read_text(encoding="utf-8")
        edges = main.parse_edges(sample_text)
        path = self.assert_valid_longest_path(edges, 17.05)
        self.assertEqual(path[0], path[-1])
        self.assertEqual(len(path), 5)

    def test_undirected_reverse_edge_traversal(self) -> None:
        # 入力向き (1->2, 3->2) では有向だと繋がらないが、無向なので 1-2-3 が成立する
        edges = [(1, 2, 5.0), (3, 2, 6.0)]
        self.assert_valid_longest_path(edges, 11.0)

    def test_single_edge_does_not_backtrack(self) -> None:
        edges = [(1, 2, 5.0)]
        path = self.assert_valid_longest_path(edges, 5.0)
        self.assertEqual(len(path), 2)

    def test_zero_distance_edge_is_selected(self) -> None:
        # 距離0の辺しかない場合でも空経路にしない（best_distance = -1.0 初期化の意図を守る）
        edges = [(1, 2, 0.0)]
        path = self.assert_valid_longest_path(edges, 0.0)
        self.assertEqual(len(path), 2)

    def test_parallel_edges_allow_two_station_cycle(self) -> None:
        # 同方向の多重辺3本から上位2本（5.0 + 4.0 = 9.0）を選んで2駅往復できることを確認する
        edges = [(1, 2, 1.0), (1, 2, 5.0), (1, 2, 4.0), (2, 3, 2.0)]
        path = self.assert_valid_longest_path(edges, 9.0)
        self.assertEqual(path[0], path[-1])
        self.assertEqual(len(path), 3)

    def test_open_path_beats_shorter_cycle(self) -> None:
        edges = [
            (1, 2, 1.0),
            (2, 3, 1.0),
            (3, 1, 1.0),
            (3, 4, 10.0),
        ]
        # 閉路 1-2-3-1 は距離 3.0 だが、1-2-3-4 は距離 12.0
        self.assert_valid_longest_path(edges, 12.0)

    def test_figure_eight_shared_cut_vertex(self) -> None:
        # 駅1を共有する2閉路。8の字全体は駅1の重複で不正、最長は 3-2-1-5-4（18.0）
        edges = [
            (1, 2, 4.0),
            (2, 3, 5.0),
            (3, 1, 3.0),
            (1, 4, 6.0),
            (4, 5, 2.0),
            (5, 1, 7.0),
        ]
        self.assert_valid_longest_path(edges, 18.0)

    def test_large_sparse_station_ids(self) -> None:
        # 配列添字や生ビットシフトに依存しないことを確認するため大きな飛び番 ID を使う
        edges = [
            (1, 10**9, 7.5),
            (10**9, 500_000_000, 4.5),
        ]
        self.assert_valid_longest_path(edges, 12.0)

    def test_disconnected_graph_picks_longest_component(self) -> None:
        edges = [
            (1, 2, 2.0),
            (2, 3, 2.0),
            (10, 20, 7.5),
            (20, 30, 8.5),
        ]
        self.assert_valid_longest_path(edges, 16.0)

    def test_empty_graph_returns_empty_path(self) -> None:
        distance, path = main.find_longest_path({})
        self.assertEqual(distance, 0.0)
        self.assertEqual(path, [])
        self.assertEqual(validate_path([], path), 0.0)

    def test_long_chain_does_not_hit_recursion_limit(self) -> None:
        # Python の再帰上限を超える1本道でも RecursionError にならず完走することを確認する
        node_count = sys.getrecursionlimit() + 200
        edges = [(station_id, station_id + 1, 1.0) for station_id in range(1, node_count)]
        path = self.assert_valid_longest_path(edges, float(node_count - 1))
        self.assertEqual(len(path), node_count)

    def test_random_small_graphs_match_naive_dfs(self) -> None:
        # 固定シードの小規模ランダムグラフで、本番実装と素朴な DFS の最長距離一致を検証する
        rng = random.Random(42)
        for case_index in range(40):
            edges = generate_random_edges(rng, min_nodes=2, max_nodes=7)
            with self.subTest(case_index=case_index, edges=edges):
                expected_distance, _ = naive_find_longest_path(edges)
                self.assert_valid_longest_path(edges, expected_distance)


class TestCLI(unittest.TestCase):
    """標準入出力 CLI の改行コード・空入力・異常終了を検証するテスト。"""

    def test_cli_sample_input_stdout_crlf(self) -> None:
        sample_bytes = SAMPLE_FILE.read_bytes()
        edges = main.parse_edges(sample_bytes.decode("utf-8-sig"))
        result = run_cli(sample_bytes)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        # Windows でも \r\r\n にならず、厳密な \r\n 区切りで終わることを確認する
        self.assertNotIn(b"\r\r\n", result.stdout)
        self.assertTrue(result.stdout.endswith(b"\r\n"))

        lines = result.stdout.split(b"\r\n")[:-1]
        path = [int(line) for line in lines]
        self.assertTrue(
            math.isclose(validate_path(edges, path), 17.05, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        )

    def test_cli_empty_input_produces_empty_stdout(self) -> None:
        result = run_cli(b"   \r\n")

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        self.assertEqual(result.stdout, b"")

    def test_cli_invalid_and_non_utf8_inputs_exit_with_code_1(self) -> None:
        error_inputs = [
            b"1, 2, nan\r\n",
            b"\x82\xa0\r\n",
        ]
        for input_bytes in error_inputs:
            with self.subTest(input_bytes=input_bytes):
                result = run_cli(input_bytes)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"Error:", result.stderr)
                self.assertNotIn(b"Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
