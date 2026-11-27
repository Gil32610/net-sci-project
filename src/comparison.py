"""Portrait divergence analyses.

  * across time:     the daily graphs of an account are merged per calendar month; every pair of
                     monthly networks of the same account is compared (lag = months apart)
  * across accounts: the whole-account networks (all days merged) of a dataset are compared pairwise

All graphs are the undirected simple view (parallel edges collapsed, self-loops dropped); nodes are
balance values, so the days of a month chain through shared balances. Graphs with fewer than
`min_nodes` nodes are skipped (their portrait carries no information).

A baseline is needed to read an NPD value: monthly_baseline compares networks of DIFFERENT accounts
in the SAME month.
"""
from __future__ import annotations

import pathlib
from itertools import combinations, groupby
from typing import NamedTuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.graphs import GRAPHS_DIR, iter_graph_files, read_network, to_simple_undirected
from src.portraits import Portrait, portrait, portrait_divergence
from src.quality import classify_eulerian


class Snapshot(NamedTuple):
    dataset: str
    account: str
    period: str          # 'YYYY-MM' for a monthly network, 'all' for a whole-account network
    n_nodes: int
    n_days: int
    consistent: bool     # every day of the snapshot is consistent
    portrait: Portrait


def build_snapshots(root: pathlib.Path = GRAPHS_DIR, datasets=None, min_nodes: int = 2):
    """One pass over the GraphML files -> (monthly snapshots, whole-account snapshots)."""
    months, accounts = [], []
    files = iter_graph_files(root, datasets)
    for (dataset, account), account_files in groupby(files, key=lambda g: (g.dataset, g.account)):
        whole, whole_flags = nx.Graph(), []
        for month, month_files in groupby(account_files, key=lambda g: g.date[:7]):
            graph, flags = nx.Graph(), []
            for gf in month_files:
                multi = read_network(gf.path)
                flags.append(classify_eulerian(multi).consistent)
                graph.update(to_simple_undirected(multi))
            whole.update(graph)
            whole_flags += flags
            if graph.number_of_nodes() >= min_nodes:
                months.append(Snapshot(dataset, account, month, graph.number_of_nodes(), len(flags),
                                       all(flags), portrait(graph)))
        if whole.number_of_nodes() >= min_nodes:
            accounts.append(Snapshot(dataset, account, "all", whole.number_of_nodes(), len(whole_flags),
                                     all(whole_flags), portrait(whole)))
    return months, accounts


def _month_index(period: str) -> int:
    year, month = period.split("-")
    return int(year) * 12 + int(month)


def pair_type(consistent_a: bool, consistent_b: bool) -> str:
    if consistent_a and consistent_b:
        return "consistent-consistent"
    if not consistent_a and not consistent_b:
        return "inconsistent-inconsistent"
    return "consistent-inconsistent"


def monthly_divergences(months: list[Snapshot]) -> pd.DataFrame:
    """NPD between every pair of monthly networks of the same account."""
    rows = []
    for (dataset, account), group in groupby(months, key=lambda s: (s.dataset, s.account)):
        for a, b in combinations(list(group), 2):
            rows.append({"dataset": dataset, "account": account, "month_a": a.period, "month_b": b.period,
                         "lag": _month_index(b.period) - _month_index(a.period),
                         "nodes_a": a.n_nodes, "nodes_b": b.n_nodes,
                         "npd": portrait_divergence(a.portrait, b.portrait),
                         "consistent_a": a.consistent, "consistent_b": b.consistent})
    return pd.DataFrame(rows, columns=["dataset", "account", "month_a", "month_b", "lag", "nodes_a", "nodes_b",
                                       "npd", "consistent_a", "consistent_b"])


def monthly_baseline(months: list[Snapshot], pairs: int = 2000, seed: int = 0) -> pd.DataFrame:
    """NPD between networks of two different accounts in the same month (random sample of pairs)."""
    rng = np.random.default_rng(seed)
    rows = []
    for dataset in sorted({s.dataset for s in months}):
        by_month: dict[str, list[Snapshot]] = {}
        for s in months:
            if s.dataset == dataset:
                by_month.setdefault(s.period, []).append(s)
        usable = {m: v for m, v in by_month.items() if len(v) >= 2}
        if not usable:
            continue
        names = list(usable)
        weights = np.array([len(usable[m]) * (len(usable[m]) - 1) / 2 for m in names])
        weights /= weights.sum()
        for _ in range(pairs):
            month = names[rng.choice(len(names), p=weights)]
            i, j = rng.choice(len(usable[month]), size=2, replace=False)
            a, b = usable[month][i], usable[month][j]
            rows.append({"dataset": dataset, "month": month, "account_a": a.account, "account_b": b.account,
                         "nodes_a": a.n_nodes, "nodes_b": b.n_nodes,
                         "npd": portrait_divergence(a.portrait, b.portrait),
                         "consistent_a": a.consistent, "consistent_b": b.consistent})
    return pd.DataFrame(rows, columns=["dataset", "month", "account_a", "account_b", "nodes_a", "nodes_b",
                                       "npd", "consistent_a", "consistent_b"])


def account_divergences(accounts: list[Snapshot]) -> pd.DataFrame:
    """NPD between every pair of whole-account networks of a dataset."""
    rows = []
    for dataset in sorted({s.dataset for s in accounts}):
        for a, b in combinations([s for s in accounts if s.dataset == dataset], 2):
            rows.append({"dataset": dataset, "account_a": a.account, "account_b": b.account,
                         "nodes_a": a.n_nodes, "nodes_b": b.n_nodes,
                         "npd": portrait_divergence(a.portrait, b.portrait),
                         "consistent_a": a.consistent, "consistent_b": b.consistent,
                         "log10_size_ratio": abs(float(np.log10(a.n_nodes / b.n_nodes)))})
    return pd.DataFrame(rows, columns=["dataset", "account_a", "account_b", "nodes_a", "nodes_b", "npd",
                                       "consistent_a", "consistent_b", "log10_size_ratio"])


def summarize_npd(monthly: pd.DataFrame, baseline: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """Median and quartiles of the NPD for each comparison, per dataset."""
    groups = []
    for dataset in sorted(set(monthly["dataset"]) | set(accounts["dataset"])):
        m, b, a = (t[t["dataset"] == dataset] for t in (monthly, baseline, accounts))
        groups += [(dataset, "same account, consecutive months", m[m["lag"] == 1]["npd"]),
                   (dataset, "same account, 2+ months apart", m[m["lag"] > 1]["npd"]),
                   (dataset, "different accounts, same month", b["npd"])]
        types = a.apply(lambda r: pair_type(r["consistent_a"], r["consistent_b"]), axis=1) if len(a) else []
        for name in ("consistent-consistent", "consistent-inconsistent", "inconsistent-inconsistent"):
            groups.append((dataset, f"accounts: {name}", a["npd"][np.asarray(types) == name] if len(a) else a["npd"]))
    rows = [{"dataset": d, "comparison": c, "n_pairs": len(v), "q25": v.quantile(.25), "median": v.median(),
             "q75": v.quantile(.75)} for d, c, v in groups]
    return pd.DataFrame(rows)


def size_correlation(accounts: pd.DataFrame) -> dict[str, float]:
    """Spearman correlation between the account NPD and the size difference of the two networks."""
    return {d: float(spearmanr(p["npd"], p["log10_size_ratio"])[0]) for d, p in accounts.groupby("dataset") if len(p) > 2}