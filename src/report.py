"""Build slide-ready figures from measured data only."""
import pandas as pd
from matplotlib import pyplot as plt
from .final_evaluation import OUT
from .distortion_detection import BAND, IRREGULAR


def build():
    decisions = pd.read_csv(OUT/"decisions.csv")
    real = decisions.query("case == 'real'").copy()
    real["selected"] = real.method + "_hybrid"
    bg = pd.read_csv(OUT/"background.csv")
    adaptive = real.merge(bg, left_on=["image","selected"], right_on=["image","method"],
                          validate="one_to_one", suffixes=("", "_bg"))
    adaptive.to_csv(OUT/"adaptive.csv", index=False)
    labelled = decisions.dropna(subset=["expected"]).copy()
    labelled["match"] = labelled.method == labelled.expected
    labelled.groupby(["split","case"]).match.agg(["sum","count"]).to_csv(OUT/"validation.csv")
    cells = pd.read_csv(OUT/"cells.csv")
    cells.groupby(["image","method"]).agg(
        n=("contrast","size"), median_pct=("retained_pct","median"),
        minimum_pct=("retained_pct","min"), losses=("loss_over_half","sum"),
        mean_zero_pct=("zero_pct","mean")).to_csv(OUT/"cell_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16,5), layout="constrained")
    cy = adaptive.query("channel == 'Cy3'").set_index("image")
    cy.index = cy.index.str[-4:]
    colors = cy.method.map({"global":"#126e82","row":"#e89d23","rolling":"#673f97"})
    for ax, metric, title, limit in zip(axes, ["B","I","reduction_pct"],
            ["Background variation","Irregularity (bands only)","Selected hybrid · SD reduction (%)"],
            [BAND,IRREGULAR,None]):
        data = cy if metric != "I" else cy[cy.B >= BAND]
        ax.bar(data.index, data[metric], color=colors.loc[data.index])
        if limit:
            ax.axhline(limit, color="black", ls="--", label=f"Threshold {limit:.4f}")
            ax.legend()
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Cy3   /   Global (teal)    ·    Row (gold)    ·    Rolling Ball (purple)")
    fig.savefig(OUT/"selection.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    build()
