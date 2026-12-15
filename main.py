from __future__ import annotations

import math
import sys
from collections.abc import Iterator

Edge = tuple[int, int, float]
# 各駅の隣接リスト要素: (接続先の駅ID, 距離, 辺ID)
Graph = dict[int, list[tuple[int, float, int]]]
# 単純グラフ化した隣接リスト要素: (接続先の駅ID, 最大距離)
SimpleGraph = dict[int, list[tuple[int, float]]]


def parse_edges(text: str) -> list[Edge]:
    """入力テキストを解析し、(始点ID, 終点ID, 距離) のリストを返す。"""
    edges: list[Edge] = []
    # UTF-8 BOM が含まれる入力でも先頭行を正しく読むため除去する
    cleaned_text = text.lstrip("\ufeff")

    for line_number, raw_line in enumerate(cleaned_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split(",")
        if len(parts) != 3:
            raise ValueError(f"Line {line_number}: expected 3 comma-separated values")

        try:
            start_id = int(parts[0].strip())
            end_id = int(parts[1].strip())
            distance = float(parts[2].strip())
        except ValueError as exc:
            raise ValueError(f"Line {line_number}: invalid number format") from exc

        if start_id <= 0 or end_id <= 0:
            raise ValueError(f"Line {line_number}: station IDs must be positive integers")

        # Python の float() は "nan" や "inf" も受理するため明示的に除外する
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError(
                f"Line {line_number}: distance must be a finite non-negative number"
            )

        # 自己ループは通常の路線網に想定しないため無視する
        if start_id == end_id:
            continue

        edges.append((start_id, end_id, distance))

    return edges


def build_graph(edges: list[Edge]) -> Graph:
    """辺リストから無向グラフの隣接リストを構築する。"""
    graph: Graph = {}

    for edge_id, (start_id, end_id, distance) in enumerate(edges):
        graph.setdefault(start_id, []).append((end_id, distance, edge_id))
        # 有向グラフへ切り替える場合は、この逆方向の追加行を削除する
        graph.setdefault(end_id, []).append((start_id, distance, edge_id))

    # 探索順序を固定し、同点時に毎回同じ経路を選ぶため駅ID・辺ID昇順に並べる
    for neighbors in graph.values():
        neighbors.sort(key=lambda neighbor: (neighbor[0], neighbor[2]))

    return graph


def _simplify_graph(graph: Graph) -> tuple[SimpleGraph, list[tuple[float, list[int]]]]:
    """多重辺を最大距離1本に整理した単純グラフと、2駅往復閉路の候補リストを返す。"""
    # 無向グラフでは各辺が双方向に登録されているため、node < neighbor の片側だけ集計する
    pair_top_two: dict[tuple[int, int], tuple[float, float]] = {}
    for node in sorted(graph):
        for neighbor, weight, _ in graph[node]:
            if node >= neighbor:
                continue
            pair = (node, neighbor)
            top1, top2 = pair_top_two.get(pair, (-1.0, -1.0))
            if weight >= top1:
                pair_top_two[pair] = (weight, top1)
            elif weight > top2:
                pair_top_two[pair] = (top1, weight)

    # 3駅以上の経路・非閉路では同じ2駅間を最大1回しか通らないため、最大重み1本だけ残す
    simple_graph: SimpleGraph = {}
    two_station_cycles: list[tuple[float, list[int]]] = []
    for (u, v), (top1, top2) in sorted(pair_top_two.items()):
        # 2駅往復の閉路（u -> v -> u）は多重辺の上位2本で決まるため、探索前に候補として集める
        if top2 >= 0.0:
            two_station_cycles.append((top1 + top2, [u, v, u]))
        simple_graph.setdefault(u, []).append((v, top1))
        simple_graph.setdefault(v, []).append((u, top1))

    # 長い辺から優先して試すことで序盤に大きな best_distance を見つけ、枝刈りを効きやすくする
    for neighbors in simple_graph.values():
        neighbors.sort(key=lambda neighbor: (-neighbor[1], neighbor[0]))

    return simple_graph, two_station_cycles


def _compute_component_bounds(
    simple_graph: SimpleGraph,
    half_top2: dict[int, float],
) -> tuple[dict[int, int], list[float]]:
    """連結成分ごとのID割り当てと、成分内の上界合計（half_top2 の総和）を求める。"""
    # 非連結グラフで無関係な成分の上界を含めないよう、連結成分ごとに集計する
    component_id: dict[int, int] = {}
    component_bound: list[float] = []
    for node in simple_graph:
        if node in component_id:
            continue
        component_index = len(component_bound)
        stack = [node]
        component_id[node] = component_index
        total_bound = 0.0
        while stack:
            current = stack.pop()
            total_bound += half_top2[current]
            for neighbor, _ in simple_graph[current]:
                if neighbor not in component_id:
                    component_id[neighbor] = component_index
                    stack.append(neighbor)
        component_bound.append(total_bound)
    return component_id, component_bound


def find_longest_path(graph: Graph) -> tuple[float, list[int]]:
    """単純グラフ化・O(1) 上界枝刈り付きの反復版深さ優先探索（DFS）で最長経路を求める。"""
    if not graph:
        return 0.0, []

    simple_graph, two_station_cycles = _simplify_graph(graph)
    if not simple_graph:
        return 0.0, []

    best_distance = -1.0
    best_path: list[int] = []

    def update_best(candidate_distance: float, candidate_path: list[int]) -> None:
        nonlocal best_distance, best_path
        # 加算順による微小な浮動小数点誤差を同点とみなし、最初に見つけた経路を維持する
        if best_distance >= 0.0 and math.isclose(
            candidate_distance, best_distance, rel_tol=1e-9, abs_tol=1e-12
        ):
            return
        if candidate_distance > best_distance:
            best_distance = candidate_distance
            best_path = list(candidate_path)

    for cycle_distance, cycle_path in two_station_cycles:
        update_best(cycle_distance, cycle_path)

    # 各辺は両端の2駅に1回ずつ接するため、各駅の残り使用可能重みの半分を合計すると残り距離の上界になる
    half_max_edge: dict[int, float] = {}
    half_top2: dict[int, float] = {}
    for node, neighbors in simple_graph.items():
        first_weight = neighbors[0][1]
        second_weight = neighbors[1][1] if len(neighbors) >= 2 else 0.0
        half_max_edge[node] = 0.5 * first_weight
        half_top2[node] = 0.5 * (first_weight + second_weight)

    component_id, component_bound = _compute_component_bounds(simple_graph, half_top2)

    for start_node in sorted(simple_graph):
        component_total_bound = component_bound[component_id[start_node]]
        if component_total_bound <= best_distance:
            continue

        start_half_max = half_max_edge[start_node]
        path = [start_node]
        visited = {start_node}
        # 再帰上限（約1000）を回避するため、探索状態を明示スタックで管理する
        # 各要素: (現在駅, 現在距離, 残り上界, 未試行の隣接駅イテレータ)
        dfs_stack: list[tuple[int, float, float, Iterator[tuple[int, float]]]] = [
            (
                start_node,
                0.0,
                component_total_bound - half_top2[start_node],
                iter(simple_graph[start_node]),
            )
        ]

        while dfs_stack:
            current_node, current_distance, remaining_bound, neighbor_iter = dfs_stack[-1]

            pushed = False
            for next_node, weight in neighbor_iter:
                if next_node == start_node:
                    # 単純グラフでは1辺進んだ直後の折り返し（len(path) == 2）だけ辺重複になる
                    if len(path) >= 3:
                        cycle_distance = current_distance + weight
                        if cycle_distance > best_distance:
                            update_best(cycle_distance, path + [start_node])
                    continue

                if next_node in visited:
                    continue

                next_distance = current_distance + weight
                next_remaining = remaining_bound - half_top2[next_node]

                if next_distance > best_distance:
                    update_best(next_distance, path + [next_node])

                # 現在地・始点は残り最大1本、各未訪問駅は残り最大2本しか使えないことから得られる上界で枝刈りする
                # （remaining_bound 減算の丸め誤差は update_best の rel_tol=1e-9 より十分小さいため実害なし）
                if (
                    next_distance
                    + half_max_edge[next_node]
                    + start_half_max
                    + next_remaining
                    <= best_distance
                ):
                    continue

                path.append(next_node)
                visited.add(next_node)
                dfs_stack.append(
                    (
                        next_node,
                        next_distance,
                        next_remaining,
                        iter(simple_graph[next_node]),
                    )
                )
                pushed = True
                break

            if not pushed:
                dfs_stack.pop()
                visited.remove(current_node)
                path.pop()

    return best_distance, best_path


def format_output(path: list[int]) -> bytes:
    """経路の駅ID列を CRLF(\\r\\n) 区切りのバイト列へ整形する。"""
    if not path:
        return b""
    return ("\r\n".join(str(station_id) for station_id in path) + "\r\n").encode("ascii")


def main() -> int:
    """標準入力から路線網を読み込み、最長経路を標準出力へ書き出す。"""
    try:
        raw_input = sys.stdin.buffer.read().decode("utf-8-sig")
        edges = parse_edges(raw_input)
    except (UnicodeDecodeError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    graph = build_graph(edges)
    _, best_path = find_longest_path(graph)
    # Windows の改行自動変換（\r\r\n）を避けるためバイト列で直接出力する
    sys.stdout.buffer.write(format_output(best_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
