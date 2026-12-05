"""Plot fuel-corrected pace with the fitted degradation lines overlaid.

The scatter is measured data; the line is the model. When they agree, the fit is real —
that is the whole argument this project makes, in one picture.
"""

from pathlib import Path

import numpy as np

from ai_race_engineer.analysis import DriverAnalysis
from ai_race_engineer.data.session import CleanLaps

COMPOUND_COLOURS = {
    "SOFT": "#e2483d",
    "MEDIUM": "#e8c33c",
    "HARD": "#e8e8e8",
    "INTERMEDIATE": "#3fae5a",
    "WET": "#2f6fd0",
}


def plot_degradation(
    clean: CleanLaps,
    analysis: DriverAnalysis,
    title: str,
    output_path: Path,
) -> Path:
    """Scatter of fuel-corrected lap times per stint, with fitted lines over the top."""
    import matplotlib

    matplotlib.use("Agg")  # headless — works on Kaggle and over SSH
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#15151e")
    ax.set_facecolor("#15151e")

    for stint in analysis.stints:
        from ai_race_engineer.data.session import Stint

        subset = clean.for_stint(
            Stint(
                driver=analysis.driver,
                stint_number=stint.stint_number,
                compound=stint.compound,
                start_lap=stint.start_lap,
                end_lap=stint.end_lap,
                n_laps=stint.n_laps,
            )
        )
        if len(subset) == 0:
            continue

        colour = COMPOUND_COLOURS.get(stint.compound, "#999999")
        label = f"{stint.compound} (L{stint.start_lap}-{stint.end_lap})"
        if not stint.trusted:
            label += " — weak fit"

        ax.scatter(
            subset.lap_numbers,
            subset.corrected_times_s,
            s=30,
            color=colour,
            edgecolor="#000000",
            linewidth=0.5,
            zorder=3,
            alpha=1.0 if stint.trusted else 0.45,
            label=label,
        )

        fit = stint.fit
        if fit is not None and len(subset) >= 2:
            ages = np.linspace(subset.tyre_ages.min(), subset.tyre_ages.max(), 50)
            laps = np.linspace(subset.lap_numbers.min(), subset.lap_numbers.max(), 50)
            ax.plot(
                laps,
                [fit.predicted_lap_time(a) for a in ages],
                color=colour,
                linewidth=2,
                linestyle="-" if stint.trusted else "--",
                alpha=0.9 if stint.trusted else 0.5,
                zorder=2,
            )
            if stint.trusted:
                ax.annotate(
                    f"{stint.deg_rate_s_per_lap:+.3f} ±{stint.deg_ci95_s_per_lap or 0:.3f} s/lap",
                    xy=(laps[-1], fit.predicted_lap_time(ages[-1])),
                    xytext=(6, 0),
                    textcoords="offset points",
                    color=colour,
                    fontsize=9,
                    va="center",
                )

    ax.set_xlabel("Lap", color="#dddddd")
    ax.set_ylabel("Fuel-corrected lap time (s)", color="#dddddd")
    ax.set_title(title, color="#ffffff", fontsize=13, pad=14)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_color("#333340")
    ax.grid(alpha=0.15, color="#666677")
    legend = ax.legend(frameon=False, labelcolor="#dddddd", fontsize=9)
    legend.set_zorder(4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
