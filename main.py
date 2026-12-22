from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
import sys

Edge = tuple[int, int, Decimal]
# 各駅の隣接リスト要素: (接続先の駅ID, 整数化した最大距離)
Graph = dict[int, list[tuple[int, int]]]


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
            distance = Decimal(parts[2].strip())
        except (ValueError, InvalidOperation) as exc:
            raise ValueError(f"Line {line_number}: invalid number format") from exc

        if start_id <= 0 or end_id <= 0:
            raise ValueError(f"Line {line_number}: station IDs must be positive integers")

        # Python の Decimal() は "nan" や "inf" も受理するため明示的に除外する
        if not distance.is_finite() or distance < 0:
            raise ValueError(
                f"Line {line_number}: distance must be a finite non-negative number"
            )

        if distance == 0:
            distance = Decimal(0)

        # 自己ループは通常の路線網に想定しないため無視する
        if start_id == end_id:
            continue

        edges.append((start_id, end_id, distance))

    return edges


def _build_graph(edges: list[Edge]) -> tuple[Graph, Decimal]:
    """距離を整数化し、多重辺を最大距離1本に統合した無向グラフと、整数化に使った倍率を返す。"""
    # 探索中の浮動小数点誤差をなくすため、最大小数桁数に合わせて全距離を共通倍率で整数化する
    max_decimals = 0
    for _, _, distance in edges:
        exponent = distance.as_tuple().exponent
        if isinstance(exponent, int) and exponent < 0:
            max_decimals = max(max_decimals, -exponent)
    scale = Decimal(10) ** max_decimals

    # 閉路は3駅以上のみ許可するため、同じ2駅間は最大距離の1本だけ残せばよい
    pair_max_weight: dict[tuple[int, int], int] = {}
    for start_id, end_id, distance in edges:
        if start_id == end_id:
            continue
        pair = (min(start_id, end_id), max(start_id, end_id))
        scaled_weight = int(distance * scale)
        pair_max_weight[pair] = max(pair_max_weight.get(pair, 0), scaled_weight)

    graph: Graph = {}
    for (u, v), max_weight in pair_max_weight.items():
        graph.setdefault(u, []).append((v, max_weight))
        graph.setdefault(v, []).append((u, max_weight))

    # 長い辺から優先して試すことで序盤に大きな best_distance を見つけ、枝刈りを効きやすくする
    for neighbors in graph.values():
        neighbors.sort(key=lambda neighbor: (-neighbor[1], neighbor[0]))

    return graph, scale


def _compute_component_bounds(
    graph: Graph,
    top2_sum: dict[int, int],
) -> tuple[dict[int, int], list[int]]:
    """連結成分ごとのID割り当てと、成分内の上界2倍合計（top2_sum の総和）を求める。"""
    # 非連結グラフで無関係な成分の上界を含めないよう、連結成分ごとに集計する
    component_id: dict[int, int] = {}
    component_bound_x2: list[int] = []
    for node in graph:
        if node in component_id:
            continue
        component_index = len(component_bound_x2)
        stack = [node]
        component_id[node] = component_index
        total_bound_x2 = 0
        while stack:
            current = stack.pop()
            total_bound_x2 += top2_sum[current]
            for neighbor, _ in graph[current]:
                if neighbor not in component_id:
                    component_id[neighbor] = component_index
                    stack.append(neighbor)
        component_bound_x2.append(total_bound_x2)
    return component_id, component_bound_x2


def find_longest_path(edges: list[Edge]) -> tuple[Decimal, list[int]]:
    """整数化・単純グラフ化・O(1) 上界枝刈り付きの反復版深さ優先探索（DFS）で最長経路を求める。"""
    graph, scale = _build_graph(edges)
    if not graph:
        return Decimal(0), []

    best_distance = -1
    best_path: list[int] = []

    # 各辺は両端の2駅に1回ずつ接する。0.5 の除算を省くため上界をすべて2倍の整数で保持する
    max_edge: dict[int, int] = {}
    top2_sum: dict[int, int] = {}
    for node, neighbors in graph.items():
        first_weight = neighbors[0][1]
        second_weight = neighbors[1][1] if len(neighbors) >= 2 else 0
        max_edge[node] = first_weight
        top2_sum[node] = first_weight + second_weight

    component_id, component_bound_x2 = _compute_component_bounds(graph, top2_sum)

    for start_node in sorted(graph):
        component_total_bound_x2 = component_bound_x2[component_id[start_node]]
        if component_total_bound_x2 <= 2 * best_distance:
            continue

        path = [start_node]
        visited = {start_node}
        # 再帰上限（約1000）を回避するため、探索状態を明示スタックで管理する
        # 各要素: (現在距離, 始点へ戻る辺の上界, 未訪問駅の上位2辺和の合計, 未試行の隣接駅イテレータ)
        dfs_stack: list[tuple[int, int, int, Iterator[tuple[int, int]]]] = [
            (
                0,
                max_edge[start_node],
                component_total_bound_x2 - top2_sum[start_node],
                iter(graph[start_node]),
            )
        ]

        while dfs_stack:
            current_distance, closing_bound, unvisited_top2_sum, neighbor_iter = dfs_stack[-1]

            pushed = False
            for next_node, weight in neighbor_iter:
                if next_node == start_node:
                    # 2駅間往復（1 -> 2 -> 1）は不可のため、3駅以上を経由した閉路のみ評価する
                    if len(path) >= 3:
                        cycle_distance = current_distance + weight
                        if cycle_distance > best_distance:
                            best_distance = cycle_distance
                            best_path = path + [start_node]
                    continue

                if next_node in visited:
                    continue

                next_distance = current_distance + weight
                # 始点は駅ID昇順に試すため、始点より小さい駅を含む閉路は検討済みで、戻る辺の分は 0 にできる
                next_closing_bound = closing_bound if next_node > start_node else 0
                next_unvisited_top2_sum = unvisited_top2_sum - top2_sum[next_node]

                if next_distance > best_distance:
                    best_distance = next_distance
                    best_path = path + [next_node]

                # 現在地・始点は残り最大1本、各未訪問駅は残り最大2本しか使えないことから得られる上界（両辺2倍の整数比較）
                if (
                    2 * next_distance
                    + max_edge[next_node]
                    + next_closing_bound
                    + next_unvisited_top2_sum
                    <= 2 * best_distance
                ):
                    continue

                path.append(next_node)
                visited.add(next_node)
                dfs_stack.append(
                    (
                        next_distance,
                        next_closing_bound,
                        next_unvisited_top2_sum,
                        iter(graph[next_node]),
                    )
                )
                pushed = True
                break

            if not pushed:
                dfs_stack.pop()
                visited.remove(path.pop())

    return Decimal(best_distance) / scale, best_path


def format_output(path: list[int]) -> bytes:
    """経路の駅ID列を CRLF(\\r\\n) 区切りのバイト列へ整形する。"""
    if not path:
        return b""
    return ("\r\n".join(str(station_id) for station_id in path) + "\r\n").encode("ascii")


def main() -> int:
    """標準入力から路線網を読み込み、最長経路を標準出力へ書き出す。"""
    try:
        raw_input = sys.stdin.buffer.read().decode("utf-8")
        edges = parse_edges(raw_input)
    except (UnicodeDecodeError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    _, best_path = find_longest_path(edges)
    # Windows の改行自動変換（\r\r\n）を避けるためバイト列で直接出力する
    sys.stdout.buffer.write(format_output(best_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
