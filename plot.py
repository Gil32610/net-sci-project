"""Distribution plots of the network metrics. Reads results/daily_metrics.csv and
results/account_metrics.csv (written by `python -m src.run metrics`).

    python plot.py                      # metrics figures, one set per dataset
    python plot.py --pooled             # ... plus both datasets pooled
    python plot.py --dataset pcpe_03    # one dataset only
    python plot.py --keep-singletons    # keep graphs with a single node (d, <d> undefined)

    python plot.py --only values        # one family of figures (default: all that have inputs)

Figure families (inputs are the CSVs in results/, missing inputs are skipped):
  metrics     daily/account *_metrics_ecdf.png and *_metrics_hist.png   (daily_metrics.csv, account_metrics.csv)
  sequential  sequential-consistency bars, original vs processed         (sequential_consistency.csv)
  eulerian    Closed / Open / Not Eulerian percentage bars               (daily_metrics.csv)
  values      symlog ECDF of balances and values with KS vs Closed       (values.csv, ks_values.csv)
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from src.metrics import METRIC_COLUMNS, STRUCTURE_COLUMNS

LABELS = {
    "N": "N (nodes)", "E": "E (edges)", "d": "d (diameter)", "avg_d": "<d> (average distance)",
    "density": "density", "components": "components", "avg_degree": "<k> (average degree)",
    "lcc_fraction": "largest-component fraction",
}
LOG_METRICS = {"N", "E", "d", "avg_d", "density"}  # heavy-tailed: log x-axis
STYLE = {True: ("Consistent", "#1f77b4"), False: ("Inconsistent", "#d62728")}

def _grouped_bars(ax, labels: list[str], graph_pct: np.ndarray, tx_pct: np.ndarray,
                  width: float = 0.36, label_fontsize: float = 8.5, show_legend: bool = False) -> None:
    """Draw side-by-side percentage bars for Subgraphs vs Transactions."""
    x = np.arange(len(labels))
    bars_g = ax.bar(x - width / 2, graph_pct, color="#5b7083", width=width, edgecolor="none", label="Subgraphs")
    bars_t = ax.bar(x + width / 2, tx_pct, color="#dd8452", width=width, edgecolor="none", label="Transactions")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    for bars in (bars_g, bars_t):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=label_fontsize, weight="bold", color="#444444")
    if show_legend:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=9.5)


def _values(df: pd.DataFrame, metric: str, log: bool) -> np.ndarray:
    v = df[metric].to_numpy(float)
    v = v[np.isfinite(v)]
    return v[v > 0] if log else v


def _bins(arrays: list[np.ndarray], metric: str, log: bool) -> np.ndarray:
    pooled = np.concatenate(arrays)
    lo, hi = pooled.min(), pooled.max()
    if lo == hi:
        return np.array([lo - 0.5, hi + 0.5]) if not log else np.array([lo / 1.5, hi * 1.5])
    if metric == "components":
        return np.arange(lo, hi + 2) - 0.5
    return np.geomspace(lo, hi, 26) if log else np.linspace(lo, hi, 26)


def plot_level(df: pd.DataFrame, level: str, kind: str, title: str, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2))
    for ax, metric in zip(axes.flat, METRIC_COLUMNS):
        log = metric in LOG_METRICS
        groups = {flag: _values(df[df["consistent"]] if flag else df[~df["consistent"]], metric, log)
                  for flag in (True, False)}
        groups = {k: v for k, v in groups.items() if len(v)}
        if not groups:
            ax.set_visible(False)
            continue
        bins = _bins(list(groups.values()), metric, log) if kind == "hist" else None
        for flag, v in groups.items():
            name, color = STYLE[flag]
            label = f"{name} (n={len(v):,})"
            if kind == "ecdf":
                x = np.sort(v)
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=1.6, label=label)
            else:
                ax.hist(v, bins=bins, weights=np.full(len(v), 1 / len(v)), histtype="step",
                        color=color, lw=1.6, label=label)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(LABELS[metric])
        ax.set_ylabel("ECDF" if kind == "ecdf" else "Relative frequency")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=13, weight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------- paper figures (ported from the old scripts)
def _style() -> None:
    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif",
                         "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})


def _percentage_bars(percent: pd.Series, colors: list[str], title: str, xlabel: str, ylabel: str,
                     width: float, size: tuple[float, float], out: pathlib.Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=size)
    bars = ax.bar(percent.index, percent.to_numpy(), color=colors, width=width, edgecolor="none")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    for rect in bars:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 2.0, f"{rect.get_height():.1f}%",
                ha="center", va="bottom", fontsize=9.5, weight="bold", color="#333333")
    ax.set_title(title, fontsize=13, pad=18, weight="bold")
    ax.set_xlabel(xlabel, fontsize=11, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=11, labelpad=10)
    ax.yaxis.grid(True, ls="--", alpha=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("saved", out)


def plot_sequential_consistency(seq: pd.DataFrame, figures: pathlib.Path) -> None:
    """Percentage of consistent / inconsistent sequential pairs, per dataset and version."""
    for (dataset, version), df in seq.groupby(["dataset", "version"]):
        counts = pd.Series({"Consistent": df["consistent"].sum(), "Inconsistent": df["inconsistent"].sum()})
        total = counts.sum()
        percent = counts / total * 100 if total else counts * 0.0
        _percentage_bars(percent, ["#619dfd", "#ff6167"], f"{dataset} (N={int(total)})",
                         "Sequential State Transition Type", "Percentage of Sequences (%)", 0.4, (5.5, 3.6),
                         figures / dataset / f"{version}_{dataset}_sequential_consistency_histogram.png")


def plot_eulerian_histogram(daily: pd.DataFrame, figures: pathlib.Path) -> None:
    """Percentage of daily graphs and transactions that are Open trail, Closed trail or Not Eulerian,
    with an inset splitting Not Eulerian into asymmetric and disconnected."""
    from src.analysis import eulerian_group

    names = {"Open": "Open Trail", "Closed": "Closed Trail\n(Pseudosymmetric)", "Not_Eulerian": "Not Eulerian"}
    inset_names = {"Not_Eulerian_Asymmetric": "Asymmetric", "Not_Eulerian_Disconnected": "Disconnected"}
    style = {"font.size": 11, "font.family": "sans-serif", "axes.edgecolor": "#2b2b2b", "axes.linewidth": 1.4,
             "xtick.direction": "out", "ytick.direction": "out",
             "xtick.major.width": 1.4, "ytick.major.width": 1.4}

    for dataset, df in daily.groupby("dataset"):
        df = df.assign(group=df["status"].map(eulerian_group))
        graph_counts = df["group"].value_counts().reindex(list(names), fill_value=0)
        tx_counts = df.groupby("group")["n_multi_edges"].sum().reindex(list(names), fill_value=0)

        total_graphs = int(graph_counts.sum())
        total_tx = int(tx_counts.sum())
        graph_pct = (graph_counts / total_graphs * 100).to_numpy() if total_graphs else np.zeros(len(names))
        tx_pct = (tx_counts / total_tx * 100).to_numpy() if total_tx else np.zeros(len(names))

        with plt.rc_context(style):
            fig, ax = plt.subplots(figsize=(8.2, 4.5))
            _grouped_bars(ax, list(names.values()), graph_pct, tx_pct, width=0.36, label_fontsize=8.5, show_legend=True)
            ax.set_ylim(0, 110)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_title(f"{dataset} (N={total_graphs:,} subgraphs, {total_tx:,} transactions)",
                         fontsize=12.5, pad=28, weight="bold")
            ax.set_xlabel("Eulerian Characteristic", fontsize=11, labelpad=10)
            ax.set_ylabel("Percentage (%)", fontsize=11, labelpad=10)
            ax.yaxis.grid(True, ls="--", alpha=0.5, color="#cccccc")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

            # inset: composition of the Not Eulerian graphs and transactions
            inside_g = df["status"].value_counts().reindex(list(inset_names), fill_value=0)
            inside_tx = df.groupby("status")["n_multi_edges"].sum().reindex(list(inset_names), fill_value=0)
            if inside_g.sum() > 0:
                in_g_pct = (inside_g / inside_g.sum() * 100).to_numpy()
                in_tx_pct = (inside_tx / inside_tx.sum() * 100).to_numpy() if inside_tx.sum() > 0 else np.zeros(len(inset_names))
                inset = ax.inset_axes([0.55, 0.43, 0.42, 0.45])
                _grouped_bars(inset, list(inset_names.values()), in_g_pct, in_tx_pct, width=0.34, label_fontsize=7.5)
                inset.set_ylim(0, 118)
                inset.set_yticks([0, 20, 40, 60, 80, 100])
                inset.tick_params(labelsize=8.5)
                inset.set_title("Not Eulerian Distribution", fontsize=10, weight="bold", pad=8, color="#333333")
                inset.set_ylabel("% of Category", fontsize=9, labelpad=6)
                inset.yaxis.grid(True, ls=":", alpha=0.6, color="#cccccc")
                inset.set_axisbelow(True)
                for side in ("top", "right"):
                    inset.spines[side].set_visible(False)

            out = figures / dataset / "eulerian_trail_inset_histogram.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(out, bbox_inches="tight", dpi=300)
            plt.close(fig)
            print("saved", out)


def plot_value_cdfs(values: pd.DataFrame, ks: pd.DataFrame, figures: pathlib.Path) -> None:
    """Symmetric-log ECDF of node balances and edge values by Eulerian status; the legend
    carries the KS statistic against the Closed baseline (from ks_values.csv)."""
    from src.analysis import eulerian_group

    _style()
    config = {"Closed": ("Closed", "#4c72b0", "-"), "Open": ("Open", "#dd8452", "--"),
              "Not_Eulerian": ("Not Eulerian", "#55a868", "-.")}
    values = values.assign(group=values["status"].map(eulerian_group))
    for (dataset, kind), df in values.groupby(["dataset", "kind"]):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for group, (name, color, ls) in config.items():
            x = np.sort(df.loc[df["group"] == group, "value"].to_numpy(float))
            if not len(x):
                continue
            label = f"{name} (Baseline)" if group == "Closed" else name
            row = ks[(ks["dataset"] == dataset) & (ks["kind"] == kind) & (ks["group"] == group)]
            if group != "Closed" and len(row) and np.isfinite(row["D"].iloc[0]):
                p = row["p_value"].iloc[0]
                label += f" (KS D={row['D'].iloc[0]:.2f}, p={p:.3f})" if p >= 0.001 else f" (KS D={row['D'].iloc[0]:.2f}, p={p:.1e})"
            ax.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, label=label, color=color, ls=ls, lw=2.0)
        ax.set_xscale("symlog", linthresh=10.0)
        title = kind.title()
        ax.set_xlabel(f"Transaction {title} SymLog Scale", labelpad=10)
        ax.set_ylabel(f"Percentage of {'Nodes' if kind == 'balance' else 'Edges'} (%)", labelpad=10)
        ax.set_title(f"Symmetric Log CDF of the Transactions {title} - {dataset}", fontsize=12, pad=15, weight="bold")
        ax.set_ylim(-2, 102)
        ax.grid(True, which="both", ls="--", alpha=0.3, color="#cccccc")
        ax.legend(loc="upper left", frameon=True, fontsize=9.0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        out = figures / dataset / f"triple_cdf_{kind}_symlog.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight", dpi=300)
        plt.close(fig)
        print("saved", out)


# ---------------------------------------------------------------- association analysis
def plot_univariate(univ: pd.DataFrame, figures: pathlib.Path) -> None:
    """Forest plot: AUC (inconsistent graphs have the larger value) with 95% bootstrap intervals,
    raw (circles) and size-adjusted (diamonds). One figure per level and scope, one panel per dataset."""
    _style()
    for (level, scope), part in univ.groupby(["level", "scope"]):
        datasets = sorted(part["dataset"].unique())
        metrics = list(dict.fromkeys(part["metric"]))
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets) + 1.5, 0.34 * len(metrics) + 1.8),
                                 sharey=True, squeeze=False)
        for ax, dataset in zip(axes[0], datasets):
            d = part[part["dataset"] == dataset].set_index("metric").reindex(metrics)
            y = np.arange(len(metrics))
            for off, col, lo, hi, marker, color, name in (
                (-0.15, "auc", "auc_lo", "auc_hi", "o", "#4c72b0", "raw"),
                (0.15, "adj_auc", "adj_lo", "adj_hi", "D", "#dd8452", "size-adjusted"),
            ):
                ok = d[col].notna()
                ax.errorbar(d.loc[ok, col], y[ok.to_numpy()] + off,
                            xerr=[(d.loc[ok, col] - d.loc[ok, lo]).fillna(0), (d.loc[ok, hi] - d.loc[ok, col]).fillna(0)],
                            fmt=marker, ms=4.5, color=color, ecolor=color, elinewidth=1.1, capsize=2, label=name)
            ax.axvline(0.5, color="#888888", ls="--", lw=1)
            ax.set_xlim(0, 1)
            ax.set_yticks(y)
            ax.set_yticklabels(metrics)
            n_c, n_i = int(d["n_consistent"].max()), int(d["n_inconsistent"].max())
            ax.set_title(f"{dataset}  ({n_c:,} consistent, {n_i:,} inconsistent)", fontsize=10)
            ax.set_xlabel("AUC")
            ax.grid(True, axis="x", ls="--", alpha=0.4)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0][0].invert_yaxis()  # axes share y: invert once so the first metric is on top
        axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.suptitle(f"Consistency vs metrics - {level} networks, {scope} graphs", fontsize=12, weight="bold")
        fig.tight_layout()
        out = figures / f"univariate_auc_{level}_{scope}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)


def plot_correlation_matrix(matrix: pd.DataFrame, figures: pathlib.Path) -> None:
    """Spearman correlation between the metrics, one figure per level, one panel per dataset."""
    _style()
    for level, part in matrix.groupby("level"):
        datasets = sorted(part["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(7.2 * len(datasets), 6.8), squeeze=False)
        for ax, dataset in zip(axes[0], datasets):
            m = part[part["dataset"] == dataset].pivot(index="metric_a", columns="metric_b", values="rho")
            order = [c for c in METRIC_COLUMNS + STRUCTURE_COLUMNS if c in m.columns]
            m = m.loc[order, order]
            im = ax.imshow(m.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order, fontsize=8)
            for i in range(len(order)):
                for j in range(len(order)):
                    v = m.iloc[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                                color="white" if abs(v) > 0.6 else "#222222")
            ax.set_title(dataset, fontsize=11)
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, label="Spearman correlation")
        fig.suptitle(f"Correlation between metrics - {level} networks", fontsize=12, weight="bold")
        out = figures / f"metric_correlation_{level}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)


# ---------------------------------------------------------------- open trails, portrait divergence, samples
_DARK_STYLE = {"font.size": 11, "font.family": "sans-serif", "axes.edgecolor": "#2b2b2b", "axes.linewidth": 1.4,
               "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 1.4, "ytick.major.width": 1.4}


def _save(fig, out: pathlib.Path, dpi: int = 300) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print("saved", out)


def plot_open_trail_cycles(cycles: pd.DataFrame, figures: pathlib.Path) -> None:
    """Share of open Eulerian trails and transactions that are acyclic vs cyclic;
    the inset splits cyclic ones into zero-value self-loops vs revisited balances."""
    for dataset, df in cycles.groupby("dataset"):
        acyclic_mask = df["cycle_type"] == "acyclic"
        total_graphs = len(df)
        total_tx = int(df["n_transactions"].sum())

        acyclic_g = int(acyclic_mask.sum())
        acyclic_tx = int(df.loc[acyclic_mask, "n_transactions"].sum())

        parts_g = df["cycle_type"].value_counts().reindex(["self_loops_only", "cycles"], fill_value=0)
        parts_tx = df.groupby("cycle_type")["n_transactions"].sum().reindex(["self_loops_only", "cycles"], fill_value=0)

        graph_pct = np.array([acyclic_g, parts_g.sum()]) / total_graphs * 100 if total_graphs else np.zeros(2)
        tx_pct = np.array([acyclic_tx, parts_tx.sum()]) / total_tx * 100 if total_tx else np.zeros(2)

        with plt.rc_context(_DARK_STYLE):
            fig, ax = plt.subplots(figsize=(7.4, 4.4))
            _grouped_bars(ax, ["Acyclic\n(simple path)", "Cyclic"], graph_pct, tx_pct,
                          width=0.34, label_fontsize=8.5, show_legend=True)
            ax.set_ylim(0, 110)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_title(f"{dataset} — Open Trails (N={total_graphs:,} subgraphs, {total_tx:,} transactions)",
                         fontsize=12, pad=28, weight="bold")
            ax.set_ylabel("Percentage (%)", labelpad=10)
            ax.yaxis.grid(True, ls="--", alpha=0.5, color="#cccccc")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

            if parts_g.sum() > 0:
                in_g_pct = (parts_g / parts_g.sum() * 100).to_numpy()
                in_tx_pct = (parts_tx / parts_tx.sum() * 100).to_numpy() if parts_tx.sum() > 0 else np.zeros(2)
                inset = ax.inset_axes([0.56, 0.43, 0.40, 0.44])
                _grouped_bars(inset, ["Zero-value\nonly", "Balance\nrevisited"], in_g_pct, in_tx_pct,
                              width=0.34, label_fontsize=7.5)
                inset.set_ylim(0, 118)
                inset.set_yticks([0, 50, 100])
                inset.tick_params(labelsize=8)
                inset.set_title("Cyclic Distribution", fontsize=9.5, weight="bold", pad=6, color="#333333")
                inset.set_ylabel("% of Category", fontsize=8.5, labelpad=4)
                inset.yaxis.grid(True, ls=":", alpha=0.6, color="#cccccc")
                inset.set_axisbelow(True)
                for side in ("top", "right"):
                    inset.spines[side].set_visible(False)

            fig.tight_layout()
            _save(fig, figures / dataset / "open_trail_cycles.png")


def plot_npd_time(monthly: pd.DataFrame, baseline: pd.DataFrame, figures: pathlib.Path) -> None:
    """Portrait divergence of an account's monthly networks: (A) consecutive months vs a baseline of
    different accounts in the same month, (B) divergence as a function of the months between the two
    networks, (C) all month pairs of the account with the most months (anonymous)."""
    _style()
    for dataset, m in monthly.groupby("dataset"):
        base = baseline[baseline["dataset"] == dataset]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

        ax = axes[0]
        lag1 = m[m["lag"] == 1]
        clean = lag1["consistent_a"].astype(bool) & lag1["consistent_b"].astype(bool)
        for data, label, color in ((lag1[clean], "same account, consecutive months (all days consistent)", "#1f77b4"),
                                   (lag1[~clean], "same account, consecutive months (some day inconsistent)", "#d62728"),
                                   (base, "different accounts, same month", "#7f7f7f")):
            if len(data):
                x = np.sort(data["npd"].to_numpy())
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=1.6, label=f"{label} (n={len(x):,})")
        ax.set_xlabel("Portrait divergence (NPD)")
        ax.set_ylabel("ECDF")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        ax.set_title("Consecutive months vs different accounts", fontsize=10.5)

        ax = axes[1]
        grouped = m.groupby("lag")["npd"]
        sizes = grouped.size()
        keep = sizes[sizes >= 10].index
        if len(keep):
            q = grouped.quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(keep, q.loc[keep, 0.25], q.loc[keep, 0.75], color="#1f77b4", alpha=0.25, label="interquartile range")
            ax.plot(keep, q.loc[keep, 0.5], marker="o", ms=4, color="#1f77b4", label="median, same account")
        if len(base):
            ax.axhline(base["npd"].median(), color="#7f7f7f", ls="--", label="median, different accounts")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel("Months between the two networks")
        ax.set_ylabel("Portrait divergence (NPD)")
        ax.set_ylim(0, 1)
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=8, frameon=False)
        ax.set_title("Divergence vs time lag", fontsize=10.5)

        ax = axes[2]
        pairs = m.groupby("account").size()
        if len(pairs):
            example = m[m["account"] == pairs.idxmax()]
            periods = sorted(set(example["month_a"]) | set(example["month_b"]))
            idx = {p: i for i, p in enumerate(periods)}
            matrix = np.zeros((len(periods), len(periods)))
            for a, b, v in zip(example["month_a"], example["month_b"], example["npd"]):
                matrix[idx[a], idx[b]] = matrix[idx[b], idx[a]] = v
            im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=max(matrix.max(), 1e-9))
            step = max(1, len(periods) // 12)
            ax.set_xticks(range(0, len(periods), step))
            ax.set_xticklabels(periods[::step], rotation=90, fontsize=7)
            ax.set_yticks(range(0, len(periods), step))
            ax.set_yticklabels(periods[::step], fontsize=7)
            fig.colorbar(im, ax=ax, fraction=0.046, label="NPD")
            ax.set_title(f"Example account ({len(periods)} months)", fontsize=10.5)
        fig.suptitle(f"Portrait divergence across time - {dataset}", fontsize=12, weight="bold")
        fig.tight_layout()
        _save(fig, figures / dataset / "npd_time.png", dpi=200)


def plot_npd_accounts(accounts: pd.DataFrame, figures: pathlib.Path) -> None:
    """Portrait divergence between whole-account networks: clustered heatmap (side strip = consistent or
    inconsistent account) and the divergence by type of account pair."""
    from matplotlib.colors import ListedColormap
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    from src.comparison import pair_type

    _style()
    for dataset, df in accounts.groupby("dataset"):
        names = sorted(set(df["account_a"]) | set(df["account_b"]))
        if len(names) < 3:
            continue
        idx = {a: i for i, a in enumerate(names)}
        matrix = np.zeros((len(names), len(names)))
        flag = {}
        for a, b, v, ca, cb in zip(df["account_a"], df["account_b"], df["npd"], df["consistent_a"], df["consistent_b"]):
            matrix[idx[a], idx[b]] = matrix[idx[b], idx[a]] = v
            flag[a], flag[b] = bool(ca), bool(cb)
        order = leaves_list(linkage(squareform(matrix, checks=False), "average"))
        matrix = matrix[np.ix_(order, order)]
        strip = np.array([flag[names[i]] for i in order], dtype=int)[:, None]

        fig = plt.figure(figsize=(13, 5.8))
        grid = fig.add_gridspec(1, 4, width_ratios=[0.04, 1, 0.42, 0.85], wspace=0.05)
        ax_strip, ax_heat, ax_box = fig.add_subplot(grid[0]), fig.add_subplot(grid[1]), fig.add_subplot(grid[3])
        ax_strip.imshow(strip, aspect="auto", cmap=ListedColormap(["#d62728", "#1f77b4"]), vmin=0, vmax=1)
        ax_strip.set_xticks([])
        ax_strip.set_yticks([])
        im = ax_heat.imshow(matrix, cmap="viridis", vmin=0, vmax=max(matrix.max(), 1e-9), aspect="auto")
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])
        fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.02, label="Portrait divergence (NPD)")
        ax_heat.set_title(f"{len(names)} accounts, hierarchical clustering (strip: blue consistent, red inconsistent)", fontsize=9.5)

        kinds = ["consistent-consistent", "consistent-inconsistent", "inconsistent-inconsistent"]
        types = df.apply(lambda r: pair_type(bool(r["consistent_a"]), bool(r["consistent_b"])), axis=1)
        groups = [df.loc[types == k, "npd"].to_numpy() for k in kinds]
        shown = [(k, g) for k, g in zip(kinds, groups) if len(g)]
        ax_box.boxplot([g for _, g in shown], showfliers=False)
        ax_box.set_xticklabels([f"{k.replace('-', chr(10) + 'vs' + chr(10))}\n(n={len(g):,})" for k, g in shown], fontsize=8)
        ax_box.set_ylabel("Portrait divergence (NPD)")
        ax_box.set_ylim(0, 1)
        ax_box.grid(True, axis="y", ls="--", alpha=0.4)
        ax_box.set_title("By type of account pair", fontsize=10)
        fig.suptitle(f"Portrait divergence across accounts - {dataset}", fontsize=12, weight="bold")
        _save(fig, figures / dataset / "npd_accounts.png", dpi=200)


def plot_portrait_samples(daily: pd.DataFrame, graphs_dir: pathlib.Path, figures: pathlib.Path, target: int = 8) -> None:
    """One example daily network per Eulerian status (size closest to `target` nodes) with its portrait."""
    import networkx as nx

    from src.graphs import read_network, to_simple_undirected
    from src.portraits import portrait, portrait_matrix

    titles = {"Open": "Open trail", "Closed": "Closed trail", "Not_Eulerian_Asymmetric": "Asymmetric",
              "Not_Eulerian_Disconnected": "Disconnected"}
    _style()
    for dataset, df in daily.groupby("dataset"):
        picks = []
        for status in titles:
            part = df[df["status"] == status]
            part = part[part["N"] >= 5] if (part["N"] >= 5).any() else part
            if len(part):
                picks.append((status, part.iloc[(part["N"] - target).abs().argsort(kind="stable")].iloc[0]))
        picks = [(s, r) for s, r in picks if (graphs_dir / r["dataset"] / r["account"] / f"{r['date']}.graphml").exists()]
        if not picks:
            print(f"skipping samples for {dataset}: GraphML files not found in {graphs_dir}")
            continue
        fig, axes = plt.subplots(2, len(picks), figsize=(3.7 * len(picks), 7.4), squeeze=False)
        for col, (status, row) in enumerate(picks):
            multi = read_network(graphs_dir / row["dataset"] / row["account"] / f"{row['date']}.graphml")
            simple = to_simple_undirected(multi)
            digraph = nx.DiGraph(multi)
            pos = nx.spring_layout(simple, seed=1)
            ax = axes[0][col]
            nx.draw_networkx_nodes(digraph, pos, ax=ax, node_size=170, node_color="#5b7083")
            nx.draw_networkx_edges(digraph, pos, ax=ax, arrows=True, arrowsize=11, width=1.2, edge_color="#555555",
                                   node_size=170, connectionstyle="arc3,rad=0.1")
            ax.set_title(f"{titles[status]}\nN={simple.number_of_nodes()}, E={simple.number_of_edges()}", fontsize=10.5)
            ax.axis("off")

            matrix = portrait_matrix(portrait(simple))[:, 1:]  # column k = 0 is always empty
            ax = axes[1][col]
            ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0, vmax=max(matrix.max(), 1))
            for (i, j), v in np.ndenumerate(matrix):
                if v:
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=8, color="white" if v > matrix.max() * 0.6 else "#222222")
            ax.set_xticks(range(matrix.shape[1]))
            ax.set_xticklabels(range(1, matrix.shape[1] + 1), fontsize=8)
            ax.set_yticks(range(matrix.shape[0]))
            ax.set_yticklabels(range(matrix.shape[0]), fontsize=8)
            ax.set_xlabel("k (nodes at distance l)", fontsize=9)
            ax.set_ylabel("l (distance)", fontsize=9)
            ax.set_title("Portrait B(l, k)", fontsize=10)
        fig.suptitle(f"Example networks and their portraits - {dataset}", fontsize=12, weight="bold")
        fig.tight_layout()
        _save(fig, figures / dataset / "portrait_samples.png", dpi=200)


def _read(path: pathlib.Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"skipping: {path} not found")
        return None
    return pd.read_csv(path)


def plot_metrics(args) -> None:
    daily, accounts = _read(args.results / "daily_metrics.csv"), _read(args.results / "account_metrics.csv")
    if daily is None or accounts is None:
        return
    # the datasets are disjoint cases: one set of figures per dataset (pooled only on request)
    datasets = [args.dataset] if args.dataset else sorted(daily["dataset"].unique())
    targets = [(ds, f"_{ds}") for ds in datasets] + ([(None, "")] if args.pooled and not args.dataset else [])
    for dataset, suffix in targets:
        for level, df in {"daily": daily, "account": accounts}.items():
            df = df.assign(consistent=df["consistent"].astype(bool))
            if dataset:
                df = df[df["dataset"] == dataset]
            if not args.keep_singletons:
                single = df["N"] < 2
                print(f"{dataset or 'pooled'} {level}: excluding {single.sum()} single-node graphs "
                      f"({(single & df['consistent']).sum()} consistent, {(single & ~df['consistent']).sum()} inconsistent)")
                df = df[~single]
            for kind in ("ecdf", "hist"):
                title = f"{level.capitalize()} networks - {dataset or 'both datasets pooled'}"
                plot_level(df, level, kind, title, args.figures / f"{level}{suffix}_metrics_{kind}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--figures", type=pathlib.Path, default=pathlib.Path("figures"))
    parser.add_argument("--dataset", help="restrict the metrics figures to one dataset")
    parser.add_argument("--pooled", action="store_true", help="also draw the metrics figures with both datasets pooled")
    parser.add_argument("--keep-singletons", action="store_true")
    parser.add_argument("--graphs-dir", type=pathlib.Path, default=pathlib.Path("transaction_networks"), help="GraphML folder (samples figure)")
    parser.add_argument("--only", choices=["metrics", "sequential", "eulerian", "values", "correlation", "cycles", "npd", "samples"])
    args = parser.parse_args()
    run = lambda name: args.only in (None, name)  # noqa: E731

    if run("metrics"):
        plot_metrics(args)
    if run("sequential") and (seq := _read(args.results / "sequential_consistency.csv")) is not None:
        plot_sequential_consistency(seq, args.figures)
    if run("eulerian") and (daily := _read(args.results / "daily_metrics.csv")) is not None:
        plot_eulerian_histogram(daily, args.figures)
    if run("values"):
        values, ks = _read(args.results / "values.csv"), _read(args.results / "ks_values.csv")
        if values is not None and ks is not None:
            plot_value_cdfs(values, ks, args.figures)
    if run("correlation"):
        univ, matrix = _read(args.results / "correlation_univariate.csv"), _read(args.results / "correlation_matrix.csv")
        if univ is not None and matrix is not None:
            plot_univariate(univ, args.figures)
            plot_correlation_matrix(matrix, args.figures)
    if run("cycles") and (cycles := _read(args.results / "open_trail_cycles.csv")) is not None:
        plot_open_trail_cycles(cycles, args.figures)
    if run("npd"):
        monthly, baseline = _read(args.results / "npd_monthly.csv"), _read(args.results / "npd_monthly_baseline.csv")
        between = _read(args.results / "npd_accounts.csv")
        if monthly is not None and baseline is not None:
            plot_npd_time(monthly, baseline, args.figures)
        if between is not None:
            plot_npd_accounts(between, args.figures)
    if run("samples") and (daily := _read(args.results / "daily_metrics.csv")) is not None:
        plot_portrait_samples(daily, args.graphs_dir, args.figures)


if __name__ == "__main__":
    main()