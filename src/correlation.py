"""Association between consistency and the network metrics (univariate), per level and dataset.

For every metric the effect size is the AUC: the probability that a randomly chosen
INCONSISTENT graph has a larger value than a randomly chosen CONSISTENT one (ties count
half). 0.5 means no association, > 0.5 inconsistent graphs have larger values, < 0.5 smaller.
r_rb = 2 * AUC - 1 is the equivalent rank-biserial correlation in [-1, 1].

Two versions of the AUC are reported, both with 95% bootstrap intervals:
  auc      raw
  adj_auc  size-adjusted: AUC computed inside strata of N (quantile bins) and averaged with
           weights n_consistent * n_inconsistent, i.e. comparing graphs of similar size

Scopes: 'all' graphs, and 'connected' graphs only (components == 1). In the connected scope
the label can no longer be read off connectivity, so it asks whether the undirected structure
of a connected graph reveals asymmetry. Graphs with a single node are excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.metrics import METRIC_COLUMNS, STRUCTURE_COLUMNS

DERIVED_COLUMNS = ["edges_per_node", "cyclomatic_per_node", "d_path_ratio", "avg_d_path_ratio",
                   "multi_edge_ratio", "self_loop_ratio"]
LEAKAGE = {"components", "lcc_fraction"}   # tied to the label on daily graphs (consistent => connected)
STRATA = {"daily": 8, "account": 3}        # number of N quantile bins used for the size adjustment


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Size-normalized metrics computed from the columns of the metrics tables.
    edges_per_node       E / N
    cyclomatic_per_node  (E - N + components) / N, independent cycles per node
    d_path_ratio         d / (n_lcc - 1): 1 for a pure path
    avg_d_path_ratio     <d> / ((n_lcc + 1) / 3): 1 for a pure path
    multi_edge_ratio     directed transactions per undirected edge (1 = no repeated flow)
    self_loop_ratio      zero-value transactions (self-loops) / all transactions
    """
    out = df.copy()
    n_lcc = (out["lcc_fraction"] * out["N"]).round()
    out["edges_per_node"] = out["E"] / out["N"]
    out["cyclomatic_per_node"] = (out["E"] - out["N"] + out["components"]) / out["N"]
    out["d_path_ratio"] = out["d"] / (n_lcc - 1).where(n_lcc > 1)
    out["avg_d_path_ratio"] = out["avg_d"] / ((n_lcc + 1) / 3).where(n_lcc > 1)
    out["multi_edge_ratio"] = (out["n_multi_edges"] - out["n_self_loops"]) / out["E"].where(out["E"] > 0)
    out["self_loop_ratio"] = out["n_self_loops"] / out["n_multi_edges"].where(out["n_multi_edges"] > 0)
    return out


def _auc(consistent: np.ndarray, inconsistent: np.ndarray) -> float:
    n_c, n_i = len(consistent), len(inconsistent)
    if n_c == 0 or n_i == 0:
        return np.nan
    ranks = rankdata(np.concatenate([consistent, inconsistent]))
    return (ranks[n_c:].sum() - n_i * (n_i + 1) / 2) / (n_c * n_i)


def _stratified_auc(x: np.ndarray, bad: np.ndarray, strata: np.ndarray) -> float:
    num = den = 0.0
    for k in np.unique(strata):
        m = strata == k
        c, i = x[m & ~bad], x[m & bad]
        w = len(c) * len(i)
        if w:
            num += w * _auc(c, i)
            den += w
    return num / den if den else np.nan


def _row(x: np.ndarray, bad: np.ndarray, strata: np.ndarray, adjust: bool, boot: int, rng) -> dict:
    auc = _auc(x[~bad], x[bad])
    adj = _stratified_auc(x, bad, strata) if adjust else np.nan
    lo = hi = adj_lo = adj_hi = np.nan
    if boot:
        ic, ii = np.flatnonzero(~bad), np.flatnonzero(bad)
        raw, adjusted = [], []
        for _ in range(boot):
            sel = np.concatenate([rng.choice(ic, len(ic)), rng.choice(ii, len(ii))])
            xb, bb = x[sel], bad[sel]
            raw.append(_auc(xb[~bb], xb[bb]))
            if adjust:
                adjusted.append(_stratified_auc(xb, bb, strata[sel]))
        lo, hi = np.nanpercentile(raw, [2.5, 97.5])
        if adjust:
            adj_lo, adj_hi = np.nanpercentile(adjusted, [2.5, 97.5])
    return {"auc": auc, "auc_lo": lo, "auc_hi": hi, "r_rb": 2 * auc - 1,
            "adj_auc": adj, "adj_lo": adj_lo, "adj_hi": adj_hi}


def univariate_table(df: pd.DataFrame, level: str, dataset: str, scope: str, boot: int, seed: int) -> pd.DataFrame:
    bad_all = ~df["consistent"].to_numpy(bool)
    if bad_all.sum() == 0 or (~bad_all).sum() == 0:
        return pd.DataFrame()
    strata_all = pd.qcut(df["N"], q=STRATA[level], labels=False, duplicates="drop").to_numpy()
    rng = np.random.default_rng(seed)
    groups = [("base", METRIC_COLUMNS), ("structure", STRUCTURE_COLUMNS), ("derived", DERIVED_COLUMNS)]
    rows = []
    for family, columns in groups:
        for metric in columns:
            if metric not in df.columns:
                print(f"  {metric}: column not found (re-run the 'metrics' stage), skipped")
                continue
            if scope == "connected" and metric in LEAKAGE:
                continue
            x = df[metric].to_numpy(float)
            ok = np.isfinite(x)
            bad = bad_all[ok]
            if bad.sum() == 0 or (~bad).sum() == 0:
                continue
            row = _row(x[ok], bad, strata_all[ok], adjust=metric != "N", boot=boot, rng=rng)
            note = "tied to the label by construction" if (level == "daily" and scope == "all" and metric in LEAKAGE) else ""
            rows.append({"level": level, "dataset": dataset, "scope": scope, "metric": metric, "family": family,
                         "n_consistent": int((~bad).sum()), "n_inconsistent": int(bad.sum()), **row, "note": note})
    return pd.DataFrame(rows)


def spearman_matrix(df: pd.DataFrame, level: str, dataset: str) -> pd.DataFrame:
    """Spearman correlation between the metrics themselves (long format)."""
    cols = [c for c in METRIC_COLUMNS + STRUCTURE_COLUMNS if c in df.columns]
    corr = df[cols].corr(method="spearman").rename_axis(index="metric_a", columns="metric_b")
    long = corr.stack().rename("rho").reset_index()
    return long.assign(level=level, dataset=dataset)[["level", "dataset", "metric_a", "metric_b", "rho"]]


def run_correlation(daily: pd.DataFrame, accounts: pd.DataFrame, bootstrap: int = 1000, seed: int = 0):
    """-> (univariate table, metric-metric Spearman matrix)."""
    univariate, matrices = [], []
    for level, raw in (("daily", daily), ("account", accounts)):
        df = add_derived(raw.assign(consistent=raw["consistent"].astype(bool)))
        df = df[df["N"] >= 2]
        for dataset, part in df.groupby("dataset"):
            print(f"{level} / {dataset}: {int(part['consistent'].sum())} consistent, "
                  f"{int((~part['consistent']).sum())} inconsistent")
            matrices.append(spearman_matrix(part, level, dataset))
            for scope, sub in (("all", part), ("connected", part[part["components"] == 1])):
                univariate.append(univariate_table(sub, level, dataset, scope, bootstrap, seed))
    return pd.concat(univariate, ignore_index=True), pd.concat(matrices, ignore_index=True)