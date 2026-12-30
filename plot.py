"""Rebuild both research exhibits from the committed results. No training required."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

INK, BLUE, RED = "#182634", "#164981", "#A33530"
GREY, GRID = "#4B5661", "#D7DCE0"
plt.rcParams.update({"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.axisbelow": True})


def sheet(title, period, note):
    fig = plt.figure(figsize=(11, 5.55), facecolor="white")
    fig.text(.028, .925, title, size=18, family="STIXGeneral", weight="bold")
    fig.text(.972, .928, period, ha="right", size=10.5, color=GREY)
    for y, lw in [(.900, 1.15), (.083, .55)]:
        fig.add_artist(Line2D([.028, .972], [y, y], transform=fig.transFigure, color=INK, lw=lw))
    fig.text(.028, .031, note, color=GREY, size=9.6)
    return fig


def performance():
    pnl = pd.read_csv("results/daily.csv", index_col="date", parse_dates=True).cumsum()
    fig = sheet("Cumulative net P&L at matched volume", "Spain    |    1 Aug – 30 Nov 2026",
                "Source: OMIE.   Simulation at clearing prices, €0.50/MWh round trip.   Seed 42, 604 MWh per strategy.")
    top = fig.add_axes([.092, .472, .79, .324])
    bottom = fig.add_axes([.092, .170, .79, .180], sharex=top)
    for ax in [top, bottom]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.grid(axis="y", color=GRID, lw=.5)
        ax.axhline(0, color=GREY, lw=.65)
        for date in pnl.index[pnl.index.is_month_start][1:]:
            ax.axvline(date, color=GRID, lw=.5, zorder=0)
    top.tick_params(labelbottom=False)
    top.set_yticks(range(0, 1201, 300), ["0", "300", "600", "900", "1,200"])
    top.set_ylim(-65, 1230)
    top.set_xlim(pnl.index.min(), pnl.index.max())
    ticks = pnl.index[pnl.index.day.isin([1, 15])]
    bottom.set_xticks([*ticks, pnl.index[-1]])
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    bottom.set_yticks([-200, -100, 0, 100, 200])
    bottom.set_ylim(-232, 224)
    top.set_title("Net P&L (EUR)", loc="left", size=11, weight="bold", pad=12)
    bottom.set_title("Cumulative difference, AE filter − Ridge (EUR)", loc="left", size=11, weight="bold", pad=9)

    def series(ax, path, color, label, offset):
        ax.plot(path, color=color, lw=1.35, label=label)
        end = path.iloc[-1]
        ax.annotate(f"{end:,.2f}".replace("-", "−"), (path.index[-1], end), xytext=(17, offset),
                    textcoords="offset points", color=color, va="center", size=10.5, weight="bold",
                    arrowprops=dict(arrowstyle="-", lw=.65, color=color, shrinkA=1, shrinkB=0))

    series(top, pnl["Matched size"], BLUE, "Ridge ranking", 8)
    series(top, pnl["3 AE filter"], RED, "Three-autoencoder filter", -8)
    top.legend(loc="lower right", bbox_to_anchor=(1, 1.055), frameon=False,
               borderaxespad=0, ncol=2, handlelength=2.2, handletextpad=.6, columnspacing=1.5)
    diff = pnl["3 AE filter"] - pnl["Matched size"]
    bottom.fill_between(diff.index, 0, diff, color="#E3E7EA")
    series(bottom, diff, INK, None, 0)
    low = diff.idxmin()
    bottom.plot(low, diff.min(), "o", ms=3.5, color=INK)
    bottom.annotate(f"{low:%d %b}   {diff.min():.2f}".replace("-", "−"),
                    (low, diff.min()), xytext=(-10, -1), ha="right", va="center",
                    textcoords="offset points", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=1))
    fig.savefig("results/selection.png", dpi=220)


def sensitivity():
    fig = sheet("Trade selection across training runs", "Spain    |    2026",
                "Source: OMIE.   Net P&L in EUR.   Within each row, all three rules take the same daily volume on each side.")
    ax = fig.add_axes([.593, .175, .375, .606])
    ax.set_xlim(-.84, 1.38)
    ax.set_ylim(10, -1)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([-.5, 0, .5, 1], ["−0.5", "0", "+0.5", "+1.0"])
    ax.tick_params(length=0, labelsize=10, pad=6)
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.axvline(0, color=INK, lw=.75)
    ax.set_title("Net P&L versus Ridge (EUR/MWh)", pad=19, size=11, weight="bold")
    xs = [.03, .17, .265, .36, .46, .562]
    labels = ["Delivery", "Seed", "MWh", "Ridge", "AE filter", "Adjusted"]
    colors = [INK, INK, INK, BLUE, RED, INK]
    fig.add_artist(Line2D([.028, .562], [.80, .80], transform=fig.transFigure, color=GRID, lw=.8))
    for i, label in enumerate(labels):
        fig.text(xs[i], .821, label, ha="right" if i else "left", color=colors[i], weight="bold")
    for j, (name, period) in enumerate([("seeds", "Aug–Nov"), ("december", "1–28 Dec")]):
        table = pd.read_csv(f"results/{name}.csv", index_col="seed")
        for i, row in enumerate(table.itertuples()):
            y = j * 5 + i
            height = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
            mwh = row.trades / 4
            values = [period if not i else "", str(row.Index), f"{mwh:,.2f}",
                      *[f"{v:,.2f}".replace("-", "−") for v in
                        [row.matched_eur, row.filter_eur, row.corrected_eur]]]
            for k, value in enumerate(values):
                fig.text(xs[k], height, value, va="center", ha="right" if k else "left",
                         color=colors[k], size=10.5)
            a = (row.filter_eur - row.matched_eur) / mwh
            b = (row.corrected_eur - row.matched_eur) / mwh
            dy = .153 if abs(a - b) < .055 else 0
            ax.plot([a, b], [y - dy, y + dy], color="#89939C", lw=.85)
            ax.plot(a, y - dy, "o", ms=5.8, mfc="white", mec=RED, mew=1.3)
            ax.plot(b, y + dy, "D", ms=4.2, color=INK)
    ax.legend([Line2D([], [], marker=m, mec=c, mfc=f, ls="none") for m,c,f in
               [("o", RED, "white"), ("D", INK, INK)]], ["AE filter", "Adjusted"], ncol=2,
              loc="upper center", bbox_to_anchor=(.5, 1.075), frameon=False, handletextpad=.1, fontsize=10)
    fig.add_artist(Line2D([.028, .972], [.478, .478], transform=fig.transFigure, color=GRID, lw=.8))
    fig.savefig("results/sensitivity.png", dpi=220)


if __name__ == "__main__":
    performance()
    sensitivity()
