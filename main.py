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
    """素朴な深さ優先探索（DFS）で最長経路の総距離と駅ID列を求める。"""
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

    def dfs(
        start_node: int,
        current_node: int,
        current_distance: float,
        path: list[int],
        visited: set[int],
        used_edges: set[int],
    ) -> None:
        for next_node, weight, edge_id in graph[current_node]:
            # 同じ辺の再利用（2駅間の折り返し往復など）を防ぐ
            if edge_id in used_edges:
                continue

            if next_node == start_node:
                # 始点に戻る閉路はここで完結させ、同じ駅をさらに通過しないよう打ち切る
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
