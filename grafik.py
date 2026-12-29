"""Mohamed Rasoul Doudi (23040301138): EDA ve model grafiklerinin ortak stili."""
import matplotlib.pyplot as plt

from veri_hazirlama import FIGS

STAY, CHURN, INK, MUTED = "#00908C", "#E4572E", "#14213D", "#5C677D"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.edgecolor": "#C9CED6", "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": "#E8EBEF", "axes.axisbelow": True,
        "legend.frameon": False})


def savefig(name):
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGS / f"{name}.png")
