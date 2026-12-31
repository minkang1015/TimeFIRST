"""Regenerate the Sparkov cohort profiles and calendar fidelity plots from the current run."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, wasserstein_distance
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as p

OUTPUT = Path("results/figures")


def aggregate():
    c = pd.read_csv("results/diagnostics/cohort_summary.csv", skiprows=3, header=None)
    assert c[8].eq(3).all()
    c = c[c[5] != "N"]
    rho = c.groupby([2, 1, 5])[6].mean().unstack()[["hour", "dow", "dom"]]
    a = pd.read_csv("data/sparkov/raw/account.csv")
    l, h = a.age.quantile([1 / 3, 2 / 3])
    ids = [
        a.account_id[a.age < l],
        a.account_id[a.age.between(l, h)],
        a.account_id[a.age > h],
    ]

    def collect(p):
        d = pd.read_csv(p).rename(columns={"account_id": "entity"})

        def group(i):
            t = d[d.entity.isin(i)]
            counts = t.groupby("entity").size().to_numpy(float)
            hrs = np.floor(t.t_offset.to_numpy() % 1 * 24 + 1e-9).astype(int) % 24
            return counts, np.bincount(hrs, minlength=24) / len(t)

        return [group(i) for i in ids]

    r = collect("data/sparkov/raw/trans.csv")
    x = np.linspace(0, np.percentile(np.concatenate([i[0] for i in r]), 99.5), 180)

    def curves(g):
        return [
            np.array([gaussian_kde(p[0], bw_method=0.45)(x) for p in g]),
            np.array([p[1] for p in g]),
            np.mean([wasserstein_distance(p[0], q[0]) for p, q in zip(g, r)]),
            np.mean([abs(p[1] - q[1]).sum() / 2 for p, q in zip(g, r)]),
        ]

    res = [curves(r)]
    for arm in ["base", "timefirst"]:
        gs = [
            curves(
                collect(f"results/generated/sparkov/clavaddpm/{arm}/seed_{i}/child.csv")
            )
            for i in (1, 2, 3)
        ]
        res.append([np.mean(i, axis=0) for i in zip(*gs)])
    return dict(
        x=x,
        age=[l, h],
        curves=res,
        rho=rho.loc["base"].T.to_dict("list"),
        tf=rho.loc["timefirst"].mean().tolist(),
    )


def draw(d):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    low, high = d["age"]
    purple = "#744194"
    p.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bcbcbc",
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
        }
    )

    def save(f, n):
        f.savefig(OUTPUT / (n + ".pdf"), bbox_inches="tight", pad_inches=0.025)
        f.savefig(OUTPUT / (n + ".png"), dpi=150, bbox_inches="tight", pad_inches=0.025)

    f, ax = p.subplots(3, 2, figsize=(3.55, 4.05), sharex="col", sharey="col")
    f.subplots_adjust(
        left=0.19, right=0.98, bottom=0.105, top=0.855, wspace=0.34, hspace=0.18
    )
    for i in range(3):
        c = d["curves"][i]
        for j in range(2):
            a = ax[i, j]
            a.grid(color="#e6e6e6", lw=0.45)
            a.set_axisbelow(True)
            for l, (color, ls, label) in enumerate(
                zip(
                    ["#1664a5", "#08785c", purple],
                    ["-", "-.", "--"],
                    [
                        f"Age < {low:.0f}",
                        f"Age {low:.0f}–{high:.0f}",
                        f"Age > {high:.0f}",
                    ],
                )
            ):
                a.plot(
                    d["x"] if not j else range(24),
                    np.array(c[j][l]) * (100 if j else 1),
                    color=color,
                    ls=ls,
                    lw=1.2,
                    label=label,
                )
            a.set_ylim(
                0, max(np.max(v[j]) for v in d["curves"]) * (100 if j else 1) * 1.32
            )
            a.set_xlim(0, 23 if j else d["x"][-1])
            a.set_xticks([0, 6, 12, 18, 23] if j else [0, 100, 200, 300, 400])
            if i:
                a.text(
                    0.5,
                    0.96,
                    (
                        "$\\overline{W}_1$ = %.2f" % c[2]
                        if not j
                        else "$\\overline{\\mathrm{TV}}$ = %.3f" % c[3]
                    ),
                    ha="center",
                    va="top",
                    transform=a.transAxes,
                    color="#222222",
                    fontsize=7.5,
                )
        ax[i, 0].set_ylabel(
            ["Real", "ClavaDDPM", "ClavaDDPM\n+TimeFIRST"][i], labelpad=4, fontsize=8
        )
    ax[0, 0].set_title("Event count density")
    ax[0, 1].set_title("Share of events (%)")
    ax[2, 0].set_xlabel("Events per account")
    ax[2, 1].set_xlabel("Hour of day")
    f.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        columnspacing=1,
        handlelength=2,
    )
    save(f, "tf_cohort_v4")
    f, a = p.subplots(figsize=(3.55, 2.05))
    f.subplots_adjust(left=0.14, right=0.98, top=0.77, bottom=0.14)
    a.grid(axis="y", color="#ddd", lw=0.5)
    a.axhline(0, color="#999", lw=0.5)
    for m, n, c in zip(
        ["tabularargn", "clavaddpm", "rtf", "rctgan", "rdbdiff", "reldiff", "rgcld"],
        [
            "TabularARGN",
            "ClavaDDPM",
            "REaLTabFormer",
            "RCTGAN",
            "RDBDiff",
            "RelDiff",
            "RGCLD",
        ],
        ["#2668ac", "#eb8633", "#008269", "#855899", "#5db0c6", "#80513a", "#888888"],
    ):
        a.plot(range(3), d["rho"][m], color=c, label=n, lw=0.9, marker="o", ms=2.6)
    a.plot(
        range(3),
        d["tf"],
        color="#226235",
        label="+TimeFIRST",
        lw=1.55,
        marker="o",
        ms=4,
    )
    for i, v in enumerate(d["tf"]):
        a.text(i, v + 0.055, "%.3f" % v, color="#222222", ha="center", fontsize=7.5)
    a.set(
        xticks=range(3),
        xticklabels=["Hour of day", "Day of week", "Day of month"],
        ylim=(-0.19, 1.16),
        xlim=(-0.22, 2.22),
        ylabel=r"Cohort fidelity $\rho$",
    )
    a.tick_params(axis="x", labelsize=8)
    f.legend(
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=6.6,
        handlelength=1.2,
        columnspacing=0.85,
        handletextpad=0.3,
    )
    save(f, "tf_rho_v4")


if __name__ == "__main__":
    draw(aggregate())
