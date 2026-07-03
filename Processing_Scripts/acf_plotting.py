import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STYLE = {
    "figure": {"width": 12, "panel_height": 3.2, "dpi": 300},
    "plot": {
        "line_width": 2,
        "line_color": "darkorange",
        "secondary_line_color": "steelblue",
        "scatter_color": "red",
        "secondary_scatter_color": "orange",
        "highlight_vline_color": "gray",
        "highlight_vline_style": ":",
        "zero_line_color": "gray",
        "zero_line_style": "--",
        "grid_alpha": 0.3,
        "ylim": (-1.05, 1.05),
    },
    "acf": {"plot_lag_start": 1, "default_max_lag": 60, "highlight_lags": [1, 5, 10]},
    "labels": {"xlabel": "Lag", "ylabel": "Autocorrelation"},
}


def autocorr(x, max_lag=None):
    """Normalized autocorrelation function from lag 0 up to max_lag."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.array([np.nan])

    x = x - x.mean()
    acf = np.correlate(x, x, mode="full")[len(x) - 1 :]
    acf = acf / acf[0]

    if max_lag is not None:
        acf = acf[: max_lag + 1]

    return acf


def plot_acf_panel(ax, panel, style):
    plot_style = style["plot"]
    labels = style["labels"]
    lags = np.asarray(panel["x"], dtype=float)
    highlight_lags = np.asarray(panel.get("highlight_lags", style["acf"]["highlight_lags"]), dtype=float)

    for series_index, series in enumerate(panel["series"]):
        acf = np.asarray(series["y"], dtype=float)
        line_color = series.get(
            "color",
            plot_style["line_color"] if series_index == 0 else plot_style["secondary_line_color"],
        )
        scatter_color = series.get(
            "scatter_color",
            plot_style["scatter_color"] if series_index == 0 else plot_style["secondary_scatter_color"],
        )
        label = series.get("label", f"Series {series_index + 1}")

        ax.plot(
            lags,
            acf,
            linewidth=plot_style["line_width"],
            color=line_color,
            label=label,
        )

        if highlight_lags.size:
            highlight_mask = np.isin(lags, highlight_lags)
            if np.any(highlight_mask):
                ax.scatter(
                    lags[highlight_mask],
                    acf[highlight_mask],
                    color=scatter_color,
                    s=36,
                    zorder=3,
                    label=f"Highlighted lags ({label})",
                )

    for lag in highlight_lags:
        ax.axvline(
            lag,
            linestyle=plot_style["highlight_vline_style"],
            color=plot_style["highlight_vline_color"],
            linewidth=1,
            zorder=0,
        )

    ax.axhline(
        0.0,
        linestyle=plot_style["zero_line_style"],
        color=plot_style["zero_line_color"],
        linewidth=1,
        zorder=0,
    )
    ax.set_title(panel["title"])
    ax.set_xlabel(labels["xlabel"])
    ax.set_ylabel(labels["ylabel"])
    ax.set_ylim(*plot_style["ylim"])
    ax.grid(alpha=plot_style["grid_alpha"])
    ax.legend(loc="upper right")


def finalize_figure(fig):
    fig.tight_layout()
    return fig


def figure_size(style, n_panels):
    return (style["figure"]["width"], style["figure"]["panel_height"] * n_panels)


def render_spec(spec, style=None):
    style = STYLE if style is None else style
    panels = spec["panels"]
    fig, axes = plt.subplots(len(panels), 1, figsize=figure_size(style, len(panels)), squeeze=False)

    for index, panel in enumerate(panels):
        plot_acf_panel(axes[index, 0], panel, style)
        if "xlim" in panel:
            axes[index, 0].set_xlim(*panel["xlim"])

    finalize_figure(fig)

    output_path = Path(spec["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=spec.get("dpi", style["figure"]["dpi"]), bbox_inches="tight")

    if spec.get("show", False):
        plt.show()

    return fig


def render_spec_file(spec_path, style=None):
    with open(spec_path, "r", encoding="utf-8") as handle:
        spec = json.load(handle)
    return render_spec(spec, style=style)


def main():
    parser = argparse.ArgumentParser(description="Render autocorrelation figures from a JSON spec.")
    parser.add_argument("--spec", required=True, help="Path to a JSON plotting spec.")
    args = parser.parse_args()

    render_spec_file(Path(args.spec))


if __name__ == "__main__":
    main()
