from __future__ import annotations

import math
import sys

Edge = tuple[int, int, float]
# 各駅の隣接リスト要素: (接続先の駅ID, 距離, 辺ID)
Graph = dict[int, list[tuple[int, float, int]]]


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


def find_longest_path(graph: Graph) -> tuple[float, list[int]]:
    """多重辺を事前整理した単純グラフ上の深さ優先探索（DFS）で最長経路を求める。"""
    if not graph:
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

    if not pair_top_two:
        return 0.0, []

    # 3駅以上の経路・非閉路では同じ2駅間を最大1回しか通らないため、最大重み1本だけ残す
    simple_graph: dict[int, list[tuple[int, float]]] = {}
    for (u, v), (top1, top2) in sorted(pair_top_two.items()):
        # 2駅往復の閉路（u -> v -> u）は多重辺の上位2本で決まるため、探索前に評価する
        if top2 >= 0.0:
            update_best(top1 + top2, [u, v, u])
        simple_graph.setdefault(u, []).append((v, top1))
        simple_graph.setdefault(v, []).append((u, top1))

    def dfs(
        start_node: int,
        current_node: int,
        current_distance: float,
        path: list[int],
        visited: set[int],
    ) -> None:
        for next_node, weight in simple_graph[current_node]:
            if next_node == start_node:
                # 単純グラフでは1辺進んだ直後の折り返し（len(path) == 2）だけ辺重複になる
                if len(path) >= 3:
                    update_best(current_distance + weight, path + [start_node])
                continue

            if next_node in visited:
                continue

            next_distance = current_distance + weight
            path.append(next_node)
            visited.add(next_node)

            update_best(next_distance, path)
            dfs(start_node, next_node, next_distance, path, visited)

            visited.remove(next_node)
            path.pop()

    for start_node in sorted(simple_graph):
        dfs(start_node, start_node, 0.0, [start_node], {start_node})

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
