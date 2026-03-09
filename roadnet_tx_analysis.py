#!/usr/bin/env python3
"""Process the SNAP roadNet-TX dataset and export structural metrics/CSVs.

Usage:
    /usr/bin/python3 roadnet_tx_analysis.py \
        --input roadNet-TX.txt \
        --outdir outputs/roadnet_tx
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple


def parse_header(path: Path) -> Tuple[int, int]:
    nodes = -1
    edges = -1
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if "Nodes:" in line and "Edges:" in line:
                parts = line.replace("#", "").replace(":", " ").split()
                for i, token in enumerate(parts):
                    if token == "Nodes":
                        nodes = int(parts[i + 1])
                    if token == "Edges":
                        edges = int(parts[i + 1])
    return nodes, edges


def read_edges(path: Path) -> Iterable[Tuple[int, int]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            u = int(parts[0])
            v = int(parts[1])
            if u == v:
                continue
            yield u, v


def build_undirected_unique(edges: Iterable[Tuple[int, int]]) -> Tuple[Set[Tuple[int, int]], Counter]:
    unique_edges: Set[Tuple[int, int]] = set()
    degree = Counter()
    for u, v in edges:
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in unique_edges:
            continue
        unique_edges.add((a, b))
        degree[a] += 1
        degree[b] += 1
    return unique_edges, degree


def write_edges_csv(path: Path, edges: Set[Tuple[int, int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target"])
        for u, v in sorted(edges):
            writer.writerow([u, v])


def degree_distribution(degree: Counter) -> List[Tuple[int, int, float]]:
    hist = Counter(degree.values())
    n = len(degree)
    rows: List[Tuple[int, int, float]] = []
    for k in sorted(hist):
        count = hist[k]
        pk = count / n if n else 0.0
        rows.append((k, count, pk))
    return rows


def write_histogram_csv(path: Path, rows: List[Tuple[int, int, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "count", "p_k"])
        for k, count, pk in rows:
            writer.writerow([k, count, f"{pk:.12g}"])


def write_loglog_csv(path: Path, rows: List[Tuple[int, int, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "p_k", "log10_k", "log10_p_k"])
        for k, _count, pk in rows:
            if k <= 0 or pk <= 0:
                continue
            writer.writerow([k, f"{pk:.12g}", f"{math.log10(k):.12g}", f"{math.log10(pk):.12g}"])


def empirical_cdf(sorted_values: List[int]) -> List[float]:
    n = len(sorted_values)
    return [(i + 1) / n for i in range(n)]


def fitted_powerlaw_cdf(sorted_values: List[int], gamma: float, xmin: int) -> List[float]:
    # Continuous approximation, standard in exploratory analyses of heavy tails.
    cdf = []
    for x in sorted_values:
        if x < xmin:
            cdf.append(0.0)
            continue
        tail_prob = (x / (xmin - 0.5)) ** (1.0 - gamma)
        cdf.append(max(0.0, min(1.0, 1.0 - tail_prob)))
    return cdf


def ks_distance(empirical: List[float], fitted: List[float]) -> float:
    return max(abs(a - b) for a, b in zip(empirical, fitted)) if empirical else float("nan")


def power_law_fit_from_degrees(degree: Counter, max_xmin_candidates: int = 50) -> Dict[str, float]:
    values = sorted(k for k in degree.values() if k >= 2)
    if len(values) < 100:
        return {
            "gamma": float("nan"),
            "xmin": float("nan"),
            "ks": float("nan"),
            "n_tail": 0,
        }

    unique_k = sorted(set(values))
    if len(unique_k) > max_xmin_candidates:
        step = max(1, len(unique_k) // max_xmin_candidates)
        xmin_candidates = unique_k[::step]
    else:
        xmin_candidates = unique_k

    best = None
    for xmin in xmin_candidates:
        tail = [x for x in values if x >= xmin]
        n_tail = len(tail)
        if n_tail < 100:
            continue
        denom = sum(math.log(x / (xmin - 0.5)) for x in tail)
        if denom <= 0:
            continue
        gamma = 1.0 + (n_tail / denom)

        sorted_tail = sorted(tail)
        empirical = empirical_cdf(sorted_tail)
        fitted = fitted_powerlaw_cdf(sorted_tail, gamma, xmin)
        ks = ks_distance(empirical, fitted)

        candidate = {
            "gamma": gamma,
            "xmin": xmin,
            "ks": ks,
            "n_tail": n_tail,
        }
        if best is None or candidate["ks"] < best["ks"]:
            best = candidate

    if best is None:
        return {
            "gamma": float("nan"),
            "xmin": float("nan"),
            "ks": float("nan"),
            "n_tail": 0,
        }
    return best


def sample_average_clustering(
    edges_csv: Path,
    degree: Counter,
    sample_size: int,
    seed: int,
) -> Dict[str, float]:
    eligible = [node for node, d in degree.items() if d >= 2]
    if not eligible:
        return {
            "avg_clustering_estimate": float("nan"),
            "sample_size": 0,
            "sample_seed": seed,
        }

    random.seed(seed)
    if len(eligible) <= sample_size:
        sampled = set(eligible)
    else:
        sampled = set(random.sample(eligible, sample_size))

    neighbors: Dict[int, Set[int]] = {s: set() for s in sampled}
    membership: Dict[int, Set[int]] = defaultdict(set)

    with edges_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = int(row["source"])
            v = int(row["target"])
            if u in sampled:
                neighbors[u].add(v)
                membership[v].add(u)
            if v in sampled:
                neighbors[v].add(u)
                membership[u].add(v)

    triangles_around = Counter()
    with edges_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = int(row["source"])
            v = int(row["target"])
            su = membership.get(u)
            sv = membership.get(v)
            if not su or not sv:
                continue
            common_centers = su & sv
            for c in common_centers:
                triangles_around[c] += 1

    c_values = []
    for s in sampled:
        deg = len(neighbors[s])
        if deg < 2:
            continue
        possible = deg * (deg - 1) / 2
        closed = triangles_around[s]
        c_values.append(closed / possible)

    avg_c = (sum(c_values) / len(c_values)) if c_values else float("nan")
    return {
        "avg_clustering_estimate": avg_c,
        "sample_size": len(c_values),
        "sample_seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SNAP roadNet-TX")
    parser.add_argument("--input", required=True, type=Path, help="Path to roadNet-TX.txt")
    parser.add_argument("--outdir", required=True, type=Path, help="Output directory")
    parser.add_argument("--sample-size", type=int, default=1500, help="Sample size for clustering estimate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    nodes_header, edges_header = parse_header(args.input)
    unique_edges, degree = build_undirected_unique(read_edges(args.input))

    n = len(degree)
    m = len(unique_edges)
    density = (2 * m) / (n * (n - 1)) if n > 1 else float("nan")
    avg_degree = (2 * m) / n if n > 0 else float("nan")

    edges_csv = args.outdir / "roadnet_tx_edges_undirected.csv"
    write_edges_csv(edges_csv, unique_edges)

    dist_rows = degree_distribution(degree)
    write_histogram_csv(args.outdir / "roadnet_tx_degree_histogram.csv", dist_rows)
    write_loglog_csv(args.outdir / "roadnet_tx_degree_loglog.csv", dist_rows)

    plaw = power_law_fit_from_degrees(degree)
    clustering = sample_average_clustering(edges_csv, degree, args.sample_size, args.seed)

    summary = {
        "dataset": "roadNet-TX",
        "source": "https://snap.stanford.edu/data/roadNet-TX.html",
        "graph_type_modeled": "undirected, unweighted, static",
        "header_nodes": nodes_header,
        "header_edges_directed_lines": edges_header,
        "nodes_modeled": n,
        "edges_modeled_undirected": m,
        "density": density,
        "average_degree": avg_degree,
        "degree_max": max(degree.values()) if degree else 0,
        "degree_min": min(degree.values()) if degree else 0,
        "power_law_fit": plaw,
        "clustering": clustering,
        "notes": [
            "Undirected modeling done by canonicalizing each edge as (min(u,v), max(u,v)) and dropping duplicates.",
            "Clustering is estimated on a random sample due to graph size.",
            "Power-law fit is exploratory (MLE + KS, continuous approximation).",
        ],
    }

    with (args.outdir / "roadnet_tx_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (args.outdir / "roadnet_tx_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["dataset", "roadNet-TX"])
        writer.writerow(["graph_type_modeled", "undirected, unweighted, static"])
        writer.writerow(["nodes_modeled", n])
        writer.writerow(["edges_modeled_undirected", m])
        writer.writerow(["density", f"{density:.12g}"])
        writer.writerow(["average_degree", f"{avg_degree:.12g}"])
        writer.writerow(["avg_clustering_estimate", f"{clustering['avg_clustering_estimate']:.12g}"])
        writer.writerow(["power_law_gamma", f"{plaw['gamma']:.12g}"])
        writer.writerow(["power_law_xmin", plaw["xmin"]])
        writer.writerow(["power_law_ks", f"{plaw['ks']:.12g}"])
        writer.writerow(["power_law_n_tail", plaw["n_tail"]])

    print(f"[ok] Analysis complete. Outputs in: {args.outdir}")


if __name__ == "__main__":
    main()
