"""Create exploratory figures from the training snapshots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from matplotlib.ticker import PercentFormatter

from src.generate_data import ROOT
from src.preprocess import PROCESSED, TARGET

FIGURES = ROOT / "reports/figures"
BEHAVIOR_LABELS = {
    "tenure_months": "Tenure (months)",
    "monthly_spend": "Monthly spend (USD)",
    "monthly_usage": "Monthly usage (units)",
    "support_contacts": "Support contacts in 30 days",
}


def save_figure(figure, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output


def churn_groups(train: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "Plan": train["plan"],
        "Tenure (months)": pd.cut(train["tenure_months"], [0, 6, 24, 60, float("inf")],
                                   right=False, labels=["0–5", "6–23", "24–59", "60+"]),
        "Monthly usage": pd.cut(train["monthly_usage"], [0, 20, 60, float("inf")],
                                right=False, labels=["0–19.99", "20–59.99", "60+"]),
        "Support contacts": pd.cut(train["support_contacts"], [0, 1, 3, float("inf")],
                                    right=False, labels=["0", "1–2", "3+"]),
    }


def exploratory_figures(train: pd.DataFrame, output: Path = FIGURES) -> list[Path]:
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    display = train.assign(outcome=train[TARGET].map({0: "Stayed", 1: "Churned"}))
    sns.countplot(data=display, x="outcome", order=["Stayed", "Churned"],
                  color="#27678b", ax=axes.flat[0])
    axes.flat[0].set(xlabel="30-day outcome", ylabel="Customers")
    for axis, (column, label) in zip(list(axes.flat)[1:], BEHAVIOR_LABELS.items()):
        sns.histplot(data=display, x=column, hue="outcome", multiple="stack",
                     discrete=column == "support_contacts", ax=axis)
        axis.set(xlabel=label, ylabel="Customers")
    axes.flat[-1].set_axis_off()
    figure.suptitle("Customer behavior and 30-day churn | Training customers")
    distributions = save_figure(figure, output / "customer_behavior.png")

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharey=True)
    highest_rate = 0.0
    for axis, (label, groups) in zip(axes.flat, churn_groups(train).items()):
        summary = (train.assign(group=groups).groupby("group", observed=True)[TARGET]
                   .agg(rate="mean", customers="size").reset_index())
        sns.barplot(data=summary, x="group", y="rate", color="#27678b", ax=axis)
        for bars in axis.containers:
            axis.bar_label(bars, labels=[f"n={count}" for count in summary["customers"]],
                           padding=3, fontsize=8)
        highest_rate = max(highest_rate, summary["rate"].max())
        axis.set(xlabel=label, ylabel="30-day churn rate")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    # Keep the same percentage scale across all panels.
    axes.flat[0].set_ylim(0, min(1.1, max(0.65, highest_rate + 0.15)))
    figure.suptitle("Observed churn rates by customer group | Training customers")
    comparisons = save_figure(figure, output / "churn_by_customer_group.png")
    return [distributions, comparisons]


def segmentation_figures(train_assignments, holdout_assignments, pipeline, output=FIGURES):
    """Plot behavior and a training-fitted PCA view of the segments."""
    sns.set_theme(style="whitegrid")
    assignments = pd.concat([train_assignments, holdout_assignments], ignore_index=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    palette = dict(zip(sorted(assignments["segment"].unique()), sns.color_palette("colorblind")))
    for axis, column in zip(axes, ["monthly_spend", "monthly_usage", "support_contacts"]):
        sns.boxplot(data=train_assignments, x="segment", y=column, hue="segment",
                    palette=palette, legend=False, ax=axis)
        axis.set(xlabel="Cluster", ylabel=BEHAVIOR_LABELS[column])
    figure.suptitle("Spend, usage and support by customer segment | Training customers")
    behavior = save_figure(figure, output / "segment_behavior.png")

    columns = list(BEHAVIOR_LABELS)
    preprocessor = pipeline["preprocess"]
    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(preprocessor.transform(train_assignments[columns]))
    coordinates = pca.transform(preprocessor.transform(assignments[columns]))
    projection = assignments.assign(pc1=coordinates[:, 0], pc2=coordinates[:, 1])
    figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    sns.scatterplot(
        data=projection, x="pc1", y="pc2", hue="segment", style="split",
        palette=palette, alpha=0.60, s=22, linewidth=0, ax=axis,
    )
    labels = assignments.drop_duplicates("segment").set_index("segment")["segment_label"].to_dict()
    handles, names = axis.get_legend_handles_labels()
    legend_names = [f"{name} · {labels[int(name)]}" if name.isdecimal() else name for name in names]
    axis.legend(handles, legend_names, loc="upper left", bbox_to_anchor=(1, 1))
    explained = pca.explained_variance_ratio_
    axis.set(
        xlabel=f"Principal component 1 ({explained[0]:.1%} of training variance)",
        ylabel=f"Principal component 2 ({explained[1]:.1%} of training variance)",
        title="Customer segments on training-fitted PCA axes",
    )
    scatter = save_figure(figure, output / "segment_pca.png")
    return [behavior, scatter]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROCESSED / "train_snapshots.csv")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    train = pd.read_csv(args.train)
    for path in exploratory_figures(train, args.output_dir):
        print(path)
    print(f"Training churn: {train[TARGET].mean():.1%} across {len(train):,} customers.")
    for label, groups in churn_groups(train).items():
        rates = train.assign(group=groups).groupby("group", observed=True)[TARGET].mean()
        print(label, {str(group): f"{rate:.1%}" for group, rate in rates.items()})


if __name__ == "__main__":
    main()
