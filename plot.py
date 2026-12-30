"""Recreate the README figure from the two small result tables."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

daily = pd.read_csv("results/daily.csv", index_col="date", parse_dates=True)
seeds = pd.read_csv("results/seeds.csv", index_col="seed")
gap = seeds.filter_eur - seeds.matched_eur
ink, muted, grid = "#132E44", "#4C6173", "#D7E1E9"
teal, orange = "#00796C", "#BD4A26"
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=(1.9, 1))
fig.subplots_adjust(left=.077, right=.965, bottom=.20, top=.74, wspace=.28)
fig.set_facecolor("#F6F9FC")
for ax in (left, right):
    ax.set_facecolor("none")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=muted, labelsize=10)
    ax.set_axisbelow(True)

fig.text(.032, .9, "Cumulative net P&L  /  €", weight="bold", color=ink, size=15)
for col, label, color in [("Matched size", "Forecast ranking", ink),
                          ("3 AE filter", "Three autoencoders", teal)]:
    path = daily[col].cumsum()
    left.plot(path.index, path, color=color, lw=2, label=f"{label}   €{path.iloc[-1]:,.0f}")
left.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.1, 1.01),
            ncol=2, fontsize=10, labelcolor="linecolor")
left.xaxis.set_major_locator(mdates.MonthLocator())
left.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
left.set_xlim(daily.index.min(), daily.index.max())
left.set_yticks(range(0, 1201, 300), ["0", "300", "600", "900", "1,200"])
left.grid(axis="y", color=grid)

fig.text(.665, .9, "Selection effect by seed", weight="bold", color=ink, size=15)
fig.text(.665, .81, "Autoencoders minus ranking, €", color=muted, size=11)
right.barh(gap.index.astype(str), gap, height=.52, color=orange)
right.invert_yaxis()
right.axvline(0, color=ink, lw=1)
right.set_xlim(min(gap.min(), 0) - 125, max(gap.max(), 0) + 10)
right.set_xticks([])
for i, value in enumerate(gap):
    right.text(value - 12, i, f"{value:+.0f}".replace("-", "−"), color=ink,
               ha="right", va="center", size=11, weight="bold")
fig.text(.032, .035, "OMIE   /   Spain     •     Aug – Nov 2026     •     1 MW per trade     •     €0.50/MWh round trip     •     Left panel uses seed 42",
         color=muted, size=9.5)
fig.savefig("results/selection.png", dpi=180)
