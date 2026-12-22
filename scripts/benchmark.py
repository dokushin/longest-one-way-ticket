from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import platform
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main

SAMPLE_FILE = PROJECT_ROOT / "tests" / "data" / "sample.txt"


def _random_weight(rng: random.Random) -> Decimal:
    """既存の固定シード比較と一致するよう、小数第2位までの距離を Decimal で生成する。"""
    return Decimal(str(round(rng.uniform(1.0, 20.0), 2)))


def make_sparse_railway(node_count: int, extra_edges: int, seed: int) -> list[main.Edge]:
    """全域木にバイパス路線を追加し、鉄道路線網に近い疎グラフを生成する。"""
    rng = random.Random(seed)
    edges: list[main.Edge] = []
    for node in range(2, node_count + 1):
        parent = rng.randint(1, node - 1)
        edges.append((parent, node, _random_weight(rng)))
    for _ in range(extra_edges):
        u, v = rng.sample(range(1, node_count + 1), 2)
        edges.append((u, v, _random_weight(rng)))
    return edges


def make_grid(rows: int, cols: int, seed: int) -> list[main.Edge]:
    """都市部の格子状路線網を模した rows x cols の格子グラフを生成する。"""
    rng = random.Random(seed)
    edges: list[main.Edge] = []
    for row in range(rows):
        for col in range(cols):
            node = row * cols + col + 1
            if col + 1 < cols:
                edges.append((node, node + 1, _random_weight(rng)))
            if row + 1 < rows:
                edges.append((node, node + cols, _random_weight(rng)))
    return edges


def make_dense_graph(node_count: int, edge_prob: float, seed: int) -> list[main.Edge]:
    """駅数は少ないが接続密度が高いランダムグラフを生成する。"""
    rng = random.Random(seed)
    edges: list[main.Edge] = []
    for u in range(1, node_count + 1):
        for v in range(u + 1, node_count + 1):
            if rng.random() < edge_prob:
                edges.append((u, v, _random_weight(rng)))
    return edges


def make_parallel_heavy(node_count: int, copies: int, seed: int) -> list[main.Edge]:
    """同じ2駅間に複数の別路線（多重辺）が存在するグラフを生成する。"""
    rng = random.Random(seed)
    edges: list[main.Edge] = []
    for u in range(1, node_count + 1):
        v = (u % node_count) + 1
        for _ in range(copies):
            edges.append((u, v, _random_weight(rng)))
    for u in range(1, node_count // 2 + 1):
        for _ in range(copies):
            edges.append((u, u + node_count // 2, _random_weight(rng)))
    return edges


def make_subdivided_grid(rows: int, cols: int, intermediate_nodes: int, seed: int) -> list[main.Edge]:
    """格子グラフの各辺に次数2の途中駅を挿入し、一本道区間が多い路線網を生成する。"""
    base_edges = make_grid(rows, cols, seed)
    edges: list[main.Edge] = []
    next_station_id = rows * cols + 1
    for start_id, end_id, total_weight in base_edges:
        segment_weight = round(total_weight / Decimal(intermediate_nodes + 1), 2)
        prev_id = start_id
        for _ in range(intermediate_nodes):
            edges.append((prev_id, next_station_id, segment_weight))
            prev_id = next_station_id
            next_station_id += 1
        edges.append((prev_id, end_id, segment_weight))
    return edges


def build_benchmark_cases() -> list[tuple[str, list[main.Edge]]]:
    """最適化前後を同一条件で比較するため、固定シードのベンチマーク一覧を返す。"""
    sample_edges = main.parse_edges(SAMPLE_FILE.read_text(encoding="utf-8-sig"))
    return [
        ("sample", sample_edges),
        ("sparse_railway_30", make_sparse_railway(node_count=30, extra_edges=16, seed=2)),
        ("grid_4x5", make_grid(rows=4, cols=5, seed=1)),
        ("dense_10", make_dense_graph(node_count=10, edge_prob=0.75, seed=3)),
        ("parallel_8_x3", make_parallel_heavy(node_count=8, copies=3, seed=4)),
        ("subdivided_4x4_m2", make_subdivided_grid(rows=4, cols=4, intermediate_nodes=2, seed=5)),
        ("chain_1200", [(i, i + 1, Decimal("1")) for i in range(1, 1200)]),
    ]


def measure_case(edges: list[main.Edge]) -> tuple[int, int, float, str, str]:
    """build_graph から find_longest_path までの実行時間と結果を計測する。"""
    station_ids = {station_id for start_id, end_id, _ in edges for station_id in (start_id, end_id)}
    start_time = time.perf_counter()
    try:
        # 前処理の最適化も含めて公平に比較するため、グラフ構築から探索完了までを計測する
        graph = main.build_graph(edges)
        distance, path = main.find_longest_path(graph)
        elapsed = time.perf_counter() - start_time
        return len(station_ids), len(edges), elapsed, f"{distance:.2f}", str(len(path))
    except RecursionError:
        elapsed = time.perf_counter() - start_time
        return len(station_ids), len(edges), elapsed, "RecursionError", "-"


def main_cli() -> None:
    """全ベンチマークを実行し、Markdown 形式の表で結果を出力する。"""
    print(f"Python {platform.python_version()} / {platform.system()} {platform.release()}")
    print()
    print("| Case | Stations (V) | Edges (E) | Time (s) | Max Distance | Path Len |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, edges in build_benchmark_cases():
        node_count, edge_count, elapsed, distance_str, path_len_str = measure_case(edges)
        print(
            f"| {name} | {node_count} | {edge_count} | {elapsed:.4f} | {distance_str} | {path_len_str} |"
        )


if __name__ == "__main__":
    main_cli()
