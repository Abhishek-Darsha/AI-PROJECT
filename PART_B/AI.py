# Project 1 – Part B (Fall 2025)
# R2, R3, R4, R5 with CLI flags and correct benefit reporting.
# Author: Abhishek Darsha (Group 9, ID: 11852731)

from __future__ import annotations
import argparse
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Tuple, List, Iterable, Optional

import networkx as nx

try:
    import matplotlib.pyplot as plt  # optional; only used for R2 preview
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

# Defaults from the assignment
DEFAULT_N = 60
DEFAULT_P = 0.05
DEFAULT_L_RANGE = (5, 25)
DEFAULT_T = 100
SIM_DURATION = 36000  # 10 hours
DEFAULT_K = 3
DEFAULT_F = 0.6       # R3; R4 uses 0.8
DEFAULT_SEED = 42

@dataclass
class RunConfig:
    f: float = DEFAULT_F
    T: int = DEFAULT_T
    duration: int = SIM_DURATION
    k: int = DEFAULT_K
    p: float = DEFAULT_P
    N: int = DEFAULT_N
    L_range: Tuple[int, int] = DEFAULT_L_RANGE
    seed: Optional[int] = DEFAULT_SEED

# ------------------------------
# Graph + simulation helpers
# ------------------------------

def create_random_connected_graph(N: int, p: float, L_range: Tuple[int, int],
                                  seed: Optional[int] = None) -> nx.Graph:
    """Erdős–Rényi graph; increase p by 0.01 until connected. Edge weights in L_range."""
    rng = random.Random(seed)
    p_curr = p
    while True:
        G = nx.gnp_random_graph(N, p_curr, seed=seed, directed=False)
        if nx.is_connected(G):
            break
        p_curr = min(1.0, p_curr + 0.01)
    for u, v in G.edges():
        G[u][v]['length'] = rng.randint(L_range[0], L_range[1])
    return G

def spd(G: nx.Graph, a: int, b: int) -> float:
    """Weighted shortest path using edge attribute 'length'."""
    return nx.shortest_path_length(G, a, b, weight='length')

def edge_len(G: nx.Graph, a: int, b: int) -> float:
    return G[a][b]['length']

def run_traffic_simulation(G: nx.Graph, T: int, duration: int,
                           seed: Optional[int] = None) -> Dict[Tuple[int, int], int]:
    """Sample T ordered OD pairs per second for 'duration' seconds."""
    rng = random.Random(seed)
    nodes = list(G.nodes())
    od = defaultdict(int)
    for _ in range(duration):
        for _ in range(T):
            u = rng.choice(nodes)
            v = rng.choice(nodes)
            if u != v:
                od[(u, v)] += 1
    return od

# ------------------------------
# Benefit calculation
# ------------------------------

def benefit_of_candidate(G: nx.Graph,
                         trips: Dict[Tuple[int, int], int],
                         f: float,
                         X: int, Y: int,
                         include_neighbors: bool = True) -> float:
    """
    Benefit of adding non-edge (X,Y) with length f * spd(X,Y).
    Base term uses trips (X,Y) and (Y,X).
    If include_neighbors=True, add spillover via neighbors of X and Y.
    """
    if G.has_edge(X, Y):
        return 0.0

    base_dist = spd(G, X, Y)
    new_dist = f * base_dist
    total = max(base_dist - new_dist, 0) * (trips[(X, Y)] + trips[(Y, X)])

    if include_neighbors:
        for n in G.neighbors(Y):
            via = new_dist + edge_len(G, Y, n)
            save = max(spd(G, X, n) - via, 0)
            total += save * (trips[(X, n)] + trips[(n, X)])

        for n in G.neighbors(X):
            via = edge_len(G, n, X) + new_dist
            save = max(spd(G, n, Y) - via, 0)
            total += save * (trips[(n, Y)] + trips[(Y, n)])

    return total

def build_benefit_matrix(G: nx.Graph,
                         trips: Dict[Tuple[int, int], int],
                         f: float,
                         candidate_pairs: Optional[Iterable[Tuple[int, int]]] = None,
                         include_neighbors: bool = True) -> Dict[Tuple[int, int], float]:
    """Benefit for all non-edges or a provided subset (keys as (min,max))."""
    B: Dict[Tuple[int, int], float] = {}
    if candidate_pairs is None:
        nodes = list(G.nodes())
        for i, X in enumerate(nodes):
            for Y in nodes[i+1:]:
                if not G.has_edge(X, Y):
                    B[(X, Y)] = benefit_of_candidate(G, trips, f, X, Y, include_neighbors)
    else:
        for (X, Y) in candidate_pairs:
            u, v = (X, Y) if X < Y else (Y, X)
            B[(u, v)] = 0.0 if G.has_edge(u, v) else benefit_of_candidate(G, trips, f, u, v, include_neighbors)
    return B

def add_new_road_and_update(G: nx.Graph,
                            trips: Dict[Tuple[int, int], int],
                            f: float,
                            chosen: Tuple[int, int],
                            B: Dict[Tuple[int, int], float],
                            include_neighbors: bool = True,
                            restrict_to_candidates: Optional[Iterable[Tuple[int, int]]] = None) -> None:
    """Add chosen edge with length f*spd_before; refresh benefits for impacted pairs."""
    a, b = chosen
    before = spd(G, a, b)
    G.add_edge(a, b, length=f * before)

    endpoints = {a, b}
    neigh = set(G.neighbors(a)) | set(G.neighbors(b))

    def norm(u: int, v: int) -> Tuple[int, int]:
        return (u, v) if u < v else (v, u)

    def eligible(u: int, v: int) -> bool:
        return (u != v) and (not G.has_edge(u, v))

    if restrict_to_candidates is None:
        nodes = list(G.nodes())
        universe = [(u, v) for i, u in enumerate(nodes) for v in nodes[i+1:] if eligible(u, v)]
    else:
        universe = [norm(u, v) for (u, v) in restrict_to_candidates if eligible(*norm(u, v))]

    impacted = [(u, v) for (u, v) in universe
                if (u in endpoints) or (v in endpoints) or (u in neigh) or (v in neigh)]

    for (u, v) in impacted:
        B[(u, v)] = benefit_of_candidate(G, trips, f, u, v, include_neighbors)

    B.pop(norm(a, b), None)

def pick_k_roads_iterative(G: nx.Graph,
                           trips: Dict[Tuple[int, int], int],
                           k: int,
                           f: float,
                           include_neighbors: bool = True,
                           candidate_pairs: Optional[Iterable[Tuple[int, int]]] = None
                           ) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float], List[Tuple[Tuple[int, int], float]]]:
    """
    Greedy: pick best benefit, add road, update impacted benefits, repeat.
    Returns selected edges, final map, and (edge, benefit_at_pick) list.
    """
    B = build_benefit_matrix(G, trips, f, candidate_pairs, include_neighbors)
    selected: List[Tuple[int, int]] = []
    picked: List[Tuple[Tuple[int, int], float]] = []

    for _ in range(k):
        if not B:
            break
        (best_e, best_val) = max(B.items(), key=lambda kv: kv[1])
        if best_val <= 0:
            break
        selected.append(best_e)
        picked.append((best_e, best_val))
        add_new_road_and_update(G, trips, f, best_e, B,
                                include_neighbors=include_neighbors,
                                restrict_to_candidates=candidate_pairs)
    return selected, B, picked

# ------------------------------
# R2 (fixed toy graph)
# ------------------------------

def build_graph_R2_from_handout() -> nx.Graph:
    """5-node graph matching the handout figure (update if your section differs)."""
    G = nx.Graph()
    G.add_nodes_from([0, 1, 2, 3, 4])
    G.add_edge(0, 2, length=11)
    G.add_edge(0, 4, length=7)
    G.add_edge(2, 1, length=4)
    G.add_edge(2, 3, length=9)
    G.add_edge(3, 4, length=3)
    assert nx.is_connected(G)
    return G

def run_R2(k: int = 2, f: float = DEFAULT_F, include_neighbors: bool = True, plot: bool = True) -> None:
    G = build_graph_R2_from_handout()
    if plot and _HAS_MPL:
        plot_graph(G)

    trips = run_traffic_simulation(G, T=DEFAULT_T, duration=SIM_DURATION, seed=DEFAULT_SEED)
    candidates = [(0, 1), (0, 3), (1, 3), (1, 4), (2, 4)]

    print(f"\n[R2] Initial benefit values (f={f}):")
    B0 = build_benefit_matrix(G, trips, f, candidate_pairs=candidates, include_neighbors=include_neighbors)
    for e in candidates:
        u, v = e if e[0] < e[1] else (e[1], e[0])
        print(f"  {(u, v)}: {B0.get((u, v), 0.0):.3f}")

    print("\n[R2] Iterative selection (k=2):")
    _, _, picked = pick_k_roads_iterative(G, trips, k=k, f=f,
                                          include_neighbors=include_neighbors,
                                          candidate_pairs=candidates)
    for idx, (e, _) in enumerate(picked, 1):
        print(f"  Pick {idx}: {e}")

    if picked:
        (a, b) = picked[0][0]
        G2 = build_graph_R2_from_handout()
        sp_before = spd(G2, a, b)
        G2.add_edge(a, b, length=f * sp_before)
        B_re = build_benefit_matrix(G2, trips, f, candidate_pairs=candidates, include_neighbors=include_neighbors)

        print("\n[R2] Benefits after first selection (recomputed):")
        for e in candidates:
            if tuple(sorted(e)) != tuple(sorted((a, b))):
                u, v = e if e[0] < e[1] else (e[1], e[0])
                print(f"  {(u, v)}: {B_re.get((u, v), 0.0):.3f}")

# ------------------------------
# R3 / R4 / R5
# ------------------------------

def run_R3(config: RunConfig, include_neighbors: bool = True) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[int, int], float]]]:
    G = create_random_connected_graph(config.N, config.p, config.L_range, seed=config.seed)
    trips = run_traffic_simulation(G, T=config.T, duration=config.duration, seed=config.seed)

    _, _, picked = pick_k_roads_iterative(G, trips, k=config.k, f=config.f,
                                          include_neighbors=include_neighbors)
    print(f"\n[R3] Selected k={config.k} (f={config.f}, p≈{config.p}):")
    for (e, val) in picked:
        print(f"  {(min(e[0], e[1]), max(e[0], e[1]))}: {val:.3f}")
    return [e for (e, _) in picked], picked

def run_R4(config_R3: RunConfig, include_neighbors: bool = True) -> Tuple[List[Tuple[int, int]], List[Tuple[Tuple[int, int], float]]]:
    G = create_random_connected_graph(config_R3.N, config_R3.p, config_R3.L_range, seed=config_R3.seed)
    trips = run_traffic_simulation(G, T=config_R3.T, duration=config_R3.duration, seed=config_R3.seed)

    f_new = 0.8
    _, _, picked = pick_k_roads_iterative(G, trips, k=config_R3.k, f=f_new,
                                          include_neighbors=include_neighbors)
    print(f"\n[R4] Selected k={config_R3.k} (f={f_new}, same graph/OD as R3):")
    for (e, val) in picked:
        print(f"  {(min(e[0], e[1]), max(e[0], e[1]))}: {val:.3f}")
    return [e for (e, _) in picked], picked

def run_R5(config_R3: RunConfig, include_neighbors: bool = True) -> None:
    """
    Compare base benefits for R3's top-3 under original p and doubled p.
    Doubled world uses a different seed to avoid identical topology/OD.
    """
    # Original world (R3)
    G3 = create_random_connected_graph(config_R3.N, config_R3.p, config_R3.L_range, seed=config_R3.seed)
    trips3 = run_traffic_simulation(G3, T=config_R3.T, duration=config_R3.duration, seed=config_R3.seed)
    B3_base = build_benefit_matrix(G3, trips3, config_R3.f, include_neighbors=include_neighbors)
    _, _, picked3 = pick_k_roads_iterative(G3, trips3, k=config_R3.k, f=config_R3.f,
                                           include_neighbors=include_neighbors)

    # Doubled world
    p2 = min(1.0, config_R3.p * 2.0)
    seed2 = (config_R3.seed or 0) + 1
    G5 = create_random_connected_graph(config_R3.N, p2, config_R3.L_range, seed=seed2)
    trips5 = run_traffic_simulation(G5, T=config_R3.T, duration=config_R3.duration, seed=seed2)
    B5_base = build_benefit_matrix(G5, trips5, config_R3.f, include_neighbors=include_neighbors)
    _, _, picked5 = pick_k_roads_iterative(G5, trips5, k=config_R3.k, f=config_R3.f,
                                           include_neighbors=include_neighbors)

    print(f"\n[R5] p: {config_R3.p} → {p2} (seed {config_R3.seed} → {seed2})")
    print("[R5] R3 picks (benefit at pick time):")
    for (e, val) in picked3:
        print(f"  {(min(e[0], e[1]), max(e[0], e[1]))}: {val:.3f}")
    print("[R5] Doubled-p picks (benefit at pick time):")
    for (e, val) in picked5:
        print(f"  {(min(e[0], e[1]), max(e[0], e[1]))}: {val:.3f}")

    print("\n[R5] ΔBenefit for R3's top-3 (base doubled − base original):")
    for (e, _) in picked3:
        key = (min(e[0], e[1]), max(e[0], e[1]))
        b3 = B3_base.get(key, 0.0)
        b5 = B5_base.get(key, 0.0)
        print(f"  {key}: {b5 - b3:.3f}")

    print("\n[R5] Shortest-path lengths for R3's top-3 (original vs doubled):")
    for (e, _) in picked3:
        a, b = (e if e[0] < e[1] else (e[1], e[0]))
        print(f"  {(a, b)}: sp_orig={spd(G3, a, b)}, sp_doubled={spd(G5, a, b)}")

# ------------------------------
# Small R2 plot helper
# ------------------------------

def plot_graph(G: nx.Graph) -> None:
    if not _HAS_MPL:
        return
    pos = nx.spring_layout(G, seed=42)
    edge_labels = nx.get_edge_attributes(G, 'length')
    plt.figure(figsize=(5, 5))
    nx.draw(G, pos, with_labels=True, node_size=600)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    plt.title("R2 Graph (Preview)")
    plt.show()

# ------------------------------
# CLI
# ------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Project 1 – Part B (R2/R3/R4/R5)")
    ap.add_argument("--task", choices=["R2", "R3", "R4", "R5", "ALL"], default="ALL")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--neighbors", action="store_true")
    ap.add_argument("--no-plot", dest="no_plot", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    include_neighbors = bool(args.neighbors)

    # R2
    if args.task in ("R2", "ALL"):
        run_R2(k=2, f=DEFAULT_F, include_neighbors=include_neighbors, plot=(not args.no_plot))

    # R3 config
    cfg_r3 = RunConfig(
        f=0.6, T=DEFAULT_T, duration=SIM_DURATION,
        k=3, p=0.05, N=60, L_range=DEFAULT_L_RANGE, seed=args.seed
    )

    # R3
    r3_selected = r3_picked = None
    if args.task in ("R3", "ALL"):
        r3_selected, r3_picked = run_R3(cfg_r3, include_neighbors=include_neighbors)

    # R4
    r4_selected = r4_picked = None
    if args.task in ("R4", "ALL"):
        r4_selected, r4_picked = run_R4(cfg_r3, include_neighbors=include_neighbors)

    # R4(c): explicit changed/not-changed message (only if both ran)
    if r3_picked is not None and r4_picked is not None:
        r3_set = {tuple(sorted(e)) for (e, _) in r3_picked}
        r4_set = {tuple(sorted(e)) for (e, _) in r4_picked}
        if r3_set == r4_set:
            print("\n[R4c] Recommendations unchanged vs R3.")
        else:
            removed = sorted(r3_set - r4_set)
            added   = sorted(r4_set - r3_set)
            print("\n[R4c] Recommendations changed vs R3.")
            if removed:
                print(f"  Replaced (from R3): {removed}")
            if added:
                print(f"  New in R4:         {added}")
            print("  Reason (brief): With larger f, the new road is shorter, "
                  "which can shift where the biggest total saving occurs under the same OD.")

    # R5
    if args.task in ("R5", "ALL"):
        run_R5(cfg_r3, include_neighbors=include_neighbors)

if __name__ == "__main__":
    main()
