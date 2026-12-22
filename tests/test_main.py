from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import random
import subprocess
import sys
import time
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# `python tests/test_main.py` の直接実行でも main を読み込めるようにする
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main

SAMPLE_FILE = PROJECT_ROOT / "tests" / "data" / "sample.txt"


def validate_path(edges: list[main.Edge], path: list[int]) -> Decimal:
    """出力経路が問題ルールを満たすか検証し、経路の総距離を Decimal（標準精度）で返す。"""
    valid_edges = [(u, v, distance) for u, v, distance in edges if u != v]
    if not valid_edges:
        if path:
            raise AssertionError(f"Expected empty path for empty graph, got {path}")
        return Decimal(0)

    if len(path) < 2:
        raise AssertionError(f"Path must contain at least 2 stations, got {path}")

    is_cycle = path[0] == path[-1]
    if is_cycle:
        if len(path) < 4:
            raise AssertionError(f"Cycle must visit at least 3 stations, got {path}")
        visited_nodes = path[:-1]
    else:
        visited_nodes = path

    if len(set(visited_nodes)) != len(visited_nodes):
        raise AssertionError(f"Path visits the same station twice: {path}")

    # 3駅以上の閉路および非閉路では同じ無向ペアを最大1回しか通らないため、各ペアの最大重みで検証する
    max_edge_weight: dict[tuple[int, int], Decimal] = {}
    for start_id, end_id, distance in valid_edges:
        pair = (start_id, end_id) if start_id < end_id else (end_id, start_id)
        if pair not in max_edge_weight or distance > max_edge_weight[pair]:
            max_edge_weight[pair] = distance

    used_pairs: set[tuple[int, int]] = set()
    total_distance = Decimal(0)
    for u, v in zip(path, path[1:]):
        pair = (u, v) if u < v else (v, u)
        if pair not in max_edge_weight:
            raise AssertionError(f"Missing edge between {u} and {v} in {path}")
        if pair in used_pairs:
            raise AssertionError(f"Edge pair ({u}, {v}) used twice in {path}")
        used_pairs.add(pair)
        total_distance += max_edge_weight[pair]

    return total_distance


def naive_find_longest_path(edges: list[main.Edge]) -> tuple[Decimal, list[int]]:
    """最適化後の検証用基準として残す、Decimal（標準精度）で加算する素朴な再帰 DFS。"""
    graph: dict[int, list[tuple[int, Decimal, int]]] = {}
    for edge_id, (start_id, end_id, distance) in enumerate(edges):
        if start_id == end_id:
            continue
        graph.setdefault(start_id, []).append((end_id, distance, edge_id))
        graph.setdefault(end_id, []).append((start_id, distance, edge_id))

    if not graph:
        return Decimal(0), []

    best_distance = Decimal(-1)
    best_path: list[int] = []

    def update_best(candidate_distance: Decimal, candidate_path: list[int]) -> None:
        nonlocal best_distance, best_path
        if candidate_distance > best_distance:
            best_distance = candidate_distance
            best_path = list(candidate_path)

    def dfs(
        start_node: int,
        current_node: int,
        current_distance: Decimal,
        path: list[int],
        visited: set[int],
        used_edges: set[int],
    ) -> None:
        for next_node, weight, edge_id in graph[current_node]:
            if edge_id in used_edges:
                continue

            if next_node == start_node:
                if len(path) >= 3:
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
        dfs(start_node, start_node, Decimal(0), [start_node], {start_node}, set())

    return best_distance, best_path


def generate_random_edges(
    rng: random.Random,
    min_nodes: int = 3,
    max_nodes: int = 6,
) -> list[main.Edge]:
    """比較テスト用の小規模ランダムグラフを生成する（多重辺・木・非連結・自己ループ・小数重みを含む）。"""
    node_count = rng.randint(min_nodes, max_nodes)
    nodes = sorted(rng.sample(range(1, 100), node_count))

    def random_weight() -> Decimal:
        kind = rng.random()
        if kind < 0.15:
            return Decimal(0)
        if kind < 0.45:
            return Decimal(rng.randint(1, 5))
        return Decimal(rng.randint(1, 2000)) / Decimal(100)

    # 6駅以上なら3つ、4駅以上なら2つの非連結成分に、それぞれ約25%の確率で分ける（各成分は2駅以上）
    if node_count >= 6 and rng.random() < 0.25:
        groups = [nodes[:2], nodes[2:4], nodes[4:]]
    elif node_count >= 4 and rng.random() < 0.25:
        split_index = rng.randint(2, node_count - 2)
        groups = [nodes[:split_index], nodes[split_index:]]
    else:
        groups = [nodes]

    # 木構造・単純グラフ（多重辺なし）・多重辺ありグラフをバランスよく生成する
    structure = rng.choice(["tree", "simple", "parallel"])
    edges: list[main.Edge] = []

    for group in groups:
        # まず全域木で各成分を連結にする
        existing_pairs: set[tuple[int, int]] = set()
        for index in range(1, len(group)):
            parent = rng.choice(group[:index])
            child = group[index]
            edges.append((parent, child, random_weight()))
            pair = (parent, child) if parent < child else (child, parent)
            existing_pairs.add(pair)

        if structure == "tree":
            continue

        max_extra = min(6, max(1, (len(group) * (len(group) - 1)) // 2))
        if structure == "simple":
            candidate_pairs = [
                (u, v)
                for i, u in enumerate(group)
                for v in group[i + 1 :]
                if (u, v) not in existing_pairs
            ]
            rng.shuffle(candidate_pairs)
            for u, v in candidate_pairs[: rng.randint(0, min(max_extra, len(candidate_pairs)))]:
                edges.append((u, v, random_weight()))
        else:
            for _ in range(rng.randint(1, max_extra)):
                u, v = rng.sample(group, 2)
                edges.append((u, v, random_weight()))

    if rng.random() < 0.15:
        loop_station = rng.choice(nodes)
        edges.append((loop_station, loop_station, random_weight()))

    # 入力の辺の向きが駅ID昇順に偏らないよう、50%の確率で両端を入れ替える
    return [
        (v, u, distance) if rng.random() < 0.5 else (u, v, distance)
        for u, v, distance in edges
    ]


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
    """入力パーサの正常系・異常系を検証するテスト。"""

    def test_valid_formats(self) -> None:
        raw = (
            "\ufeff  +1 ,  1_0 ,  1e3  \r\n"
            "\n"
            "   \r\n"
            "2, 3, -0.0\n"
            "3, 3, 9.9\r\n"
            "100000, 999999, 0.1"
        )
        edges = main.parse_edges(raw)
        self.assertEqual(
            edges,
            [
                (1, 10, Decimal("1e3")),
                (2, 3, Decimal(0)),
                # 0.1 は float では正確に表せないため、float 経由の解析になっていないことも確認できる
                (100000, 999999, Decimal("0.1")),
            ],
        )
        # -0.0 が符号なしの Decimal(0) に正規化されていることも確認する
        self.assertFalse(edges[1][2].is_signed())

    def test_invalid_inputs_raise_value_error(self) -> None:
        invalid_cases = [
            "1, 2",
            "1, 2, 3.0, 4",
            "a, 2, 1.0",
            "1, 2, bad",
            "0, 2, 1.0",
            "1, -1, 1.0",
            "1, 2, -0.5",
            "1, 2, nan",
            "1, 2, inf",
            "1, 2, -inf",
            "0, 0, 5",
            "1, 1, -5",
        ]
        for raw in invalid_cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                main.parse_edges(raw)


class TestLongestPath(unittest.TestCase):
    """最長経路探索の仕様・厳密精度・性能・ランダム検証を行うテスト。"""

    def assert_valid_longest_path(
        self,
        edges: list[main.Edge],
        expected_distance: Decimal,
    ) -> list[int]:
        """最長経路がルールを満たし、総距離が期待値と完全一致することを検証する。"""
        distance, path = main.find_longest_path(edges)
        validated_distance = validate_path(edges, path)
        self.assertEqual(distance, expected_distance)
        self.assertEqual(validated_distance, expected_distance)
        return path

    def test_core_graph_cases(self) -> None:
        cases: list[tuple[str, list[main.Edge], Decimal, int, bool]] = [
            (
                "undirected_reverse",
                [(1, 2, Decimal("5")), (3, 2, Decimal("6"))],
                Decimal("11"),
                3,
                False,
            ),
            (
                "single_edge",
                [(1, 2, Decimal("5"))],
                Decimal("5"),
                2,
                False,
            ),
            (
                "zero_distance_edge",
                [(1, 2, Decimal("0"))],
                Decimal("0"),
                2,
                False,
            ),
            (
                "parallel_edges_no_two_station_cycle",
                [
                    (1, 2, Decimal("1")),
                    (1, 2, Decimal("5")),
                    (1, 2, Decimal("4")),
                    (2, 3, Decimal("2")),
                ],
                Decimal("7"),
                3,
                False,
            ),
            (
                "open_path_beats_cycle",
                [
                    (1, 2, Decimal("1")),
                    (2, 3, Decimal("1")),
                    (3, 1, Decimal("1")),
                    (3, 4, Decimal("10")),
                ],
                Decimal("12"),
                4,
                False,
            ),
            (
                "figure_eight_cut_vertex",
                [
                    (1, 2, Decimal("4")),
                    (2, 3, Decimal("5")),
                    (3, 1, Decimal("3")),
                    (1, 4, Decimal("6")),
                    (4, 5, Decimal("2")),
                    (5, 1, Decimal("7")),
                ],
                Decimal("18"),
                5,
                False,
            ),
            (
                "large_sparse_station_ids",
                [
                    (1, 10**9, Decimal("7.5")),
                    (10**9, 500_000_000, Decimal("4.5")),
                ],
                Decimal("12"),
                3,
                False,
            ),
            (
                "disconnected_graph",
                [
                    (1, 2, Decimal("2")),
                    (2, 3, Decimal("2")),
                    (10, 20, Decimal("7.5")),
                    (20, 30, Decimal("8.5")),
                ],
                Decimal("16"),
                3,
                False,
            ),
            # 始点へ戻る辺の分（closing_bound）が上界に無いと、閉路 9 が枝刈りされ非閉路 8 を返す
            (
                "cycle_beats_open_path",
                [
                    (1, 2, Decimal("3")),
                    (2, 3, Decimal("5")),
                    (4, 5, Decimal("2")),
                    (5, 6, Decimal("5")),
                    (4, 6, Decimal("2")),
                ],
                Decimal("9"),
                4,
                True,
            ),
        ]

        for name, edges, expected_distance, expected_len, expect_cycle in cases:
            with self.subTest(case=name):
                path = self.assert_valid_longest_path(edges, expected_distance)
                self.assertEqual(len(path), expected_len)
                self.assertEqual(path[0] == path[-1], expect_cycle)

    def test_exact_decimal_precision(self) -> None:
        cases = [
            (
                "large_plus_one",
                [(1, 2, Decimal("10000000000000000")), (2, 3, Decimal("1"))],
                Decimal("10000000000000001"),
                3,
            ),
            (
                "tiny_decimals_chain",
                [
                    (1, 2, Decimal("4e-13")),
                    (2, 3, Decimal("4e-13")),
                    (3, 4, Decimal("4e-13")),
                ],
                Decimal("1.2e-12"),
                4,
            ),
            # 2**53 と 2**53 + 1 は float では同じ値になり、長い方の路線を選べない
            (
                "indistinguishable_as_float",
                [
                    (1, 2, Decimal("9007199254740992")),
                    (3, 4, Decimal("9007199254740993")),
                ],
                Decimal("9007199254740993"),
                2,
            ),
        ]

        for name, edges, expected_distance, expected_len in cases:
            with self.subTest(case=name):
                path = self.assert_valid_longest_path(edges, expected_distance)
                self.assertEqual(len(path), expected_len)

    def test_deterministic_tie_breaking(self) -> None:
        one = Decimal("1")
        two = Decimal("2")
        cases = [
            # 全辺が同じ距離の三角形は6通りの閉路が同点になるため、入力順や辺の向きの影響が現れやすい
            ("triangle", [(2, 3, one), (3, 1, one), (1, 2, one)], [1, 2, 3, 1]),
            ("triangle_reordered", [(1, 2, one), (1, 3, one), (3, 2, one)], [1, 2, 3, 1]),
            ("triangle_reversed", [(3, 2, one), (3, 1, one), (2, 1, one)], [1, 2, 3, 1]),
            # 隣接駅は距離が優先：始点 1 からは、駅 2 より遠い駅 3 へ先に進む
            ("longer_neighbor_first", [(1, 2, one), (2, 3, one), (3, 1, two)], [1, 3, 2, 1]),
            # 一本道 3-4-1-5 では、両端のうち駅IDが小さい 3 が始点になる
            ("smaller_start_first", [(1, 4, one), (1, 5, one), (3, 4, one)], [3, 4, 1, 5]),
            # 閉路は最小IDの駅 4 が始点になる（closing_bound を 0 にする不等号が逆だと 6 が始点になる）
            (
                "cycle_from_smallest_station",
                [
                    (1, 2, Decimal("3")),
                    (2, 3, Decimal("5")),
                    (4, 5, Decimal("2")),
                    (5, 6, Decimal("5")),
                    (4, 6, Decimal("2")),
                ],
                [4, 5, 6, 4],
            ),
        ]
        for name, edges, expected_path in cases:
            with self.subTest(case=name):
                _, path = main.find_longest_path(edges)
                self.assertEqual(path, expected_path)

    def test_performance_bounds(self) -> None:
        # 完全グラフ K10（全辺距離 1、45 辺）で全駅を回る閉路を見つけ、2.0 秒以内に完走すること
        k10_edges = [
            (u, v, Decimal("1"))
            for u in range(1, 11)
            for v in range(u + 1, 11)
        ]
        start = time.perf_counter()
        k10_distance, k10_path = main.find_longest_path(k10_edges)
        k10_elapsed = time.perf_counter() - start
        self.assertEqual(k10_distance, Decimal("10"))
        self.assertEqual(validate_path(k10_edges, k10_path), Decimal("10"))
        self.assertEqual(k10_path[0], k10_path[-1])
        self.assertEqual(len(k10_path), 11)
        self.assertLess(k10_elapsed, 2.0)

        # 主目的は、1200 駅の直線でも再帰上限（RecursionError）に当たらず完走することの確認
        # 制限時間は、実行環境の差で不安定にならないよう余裕を持たせている
        chain_edges = [(station_id, station_id + 1, Decimal("1")) for station_id in range(1, 1200)]
        start = time.perf_counter()
        chain_distance, chain_path = main.find_longest_path(chain_edges)
        chain_elapsed = time.perf_counter() - start
        self.assertEqual(chain_distance, Decimal("1199"))
        self.assertEqual(validate_path(chain_edges, chain_path), Decimal("1199"))
        self.assertEqual(len(chain_path), 1200)
        self.assertLess(chain_elapsed, 2.0)

    def test_random_graphs_match_naive_dfs(self) -> None:
        rng = random.Random(42)
        for case_index in range(90):
            edges = generate_random_edges(rng)
            with self.subTest(case_index=case_index, edges=edges):
                expected_distance, _ = naive_find_longest_path(edges)
                self.assert_valid_longest_path(edges, expected_distance)


class TestCLI(unittest.TestCase):
    """標準入出力 CLI の出力形式・空入力・異常終了を検証するテスト。"""

    def test_cli_sample_exact_output(self) -> None:
        result = run_cli(SAMPLE_FILE.read_bytes())

        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, b"")
        self.assertEqual(result.stdout, b"1\r\n2\r\n3\r\n4\r\n1\r\n")

    def test_cli_empty_and_self_loop_only(self) -> None:
        empty_inputs = [
            ("empty", b""),
            ("whitespace_only", b"   \r\n"),
            ("self_loop_only", b"1, 1, 5.0\r\n2, 2, 3.0\r\n"),
        ]
        for name, input_bytes in empty_inputs:
            with self.subTest(case=name):
                result = run_cli(input_bytes)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(result.stderr, b"")
                self.assertEqual(result.stdout, b"")

    def test_cli_invalid_inputs_and_line_number(self) -> None:
        error_cases = [
            ("nan_distance", b"1, 2, nan\r\n", b"Error:"),
            ("non_utf8", b"\x82\xa0\r\n", b"Error:"),
            ("bom_and_empty_line_number", b"\xef\xbb\xbf1, 2, 1.0\r\n\r\n2, 3, bad\r\n", b"Error: Line 3:"),
        ]
        for name, input_bytes, expected_stderr in error_cases:
            with self.subTest(case=name):
                result = run_cli(input_bytes)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, b"")
                self.assertIn(expected_stderr, result.stderr)
                self.assertNotIn(b"Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
