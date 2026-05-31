from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer

from rain_model import DEFAULT_WET_THRESHOLD, SeasonalHurdleRainModel, load_rain_csv


app = typer.Typer(help="Seasonal hurdle model for daily rainfall.")


def _parse_date_range(value: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    separators = ("..", ":", ",")
    for separator in separators:
        if separator in value:
            start_raw, end_raw = value.split(separator, maxsplit=1)
            start = pd.Timestamp(start_raw.strip())
            end = pd.Timestamp(end_raw.strip())
            if end < start:
                raise typer.BadParameter("end date must be greater than or equal to start date")
            return start, end
    raise typer.BadParameter("date range must use START:END, START..END, or START,END")


@app.command()
def fit(
    data: Path = typer.Option(..., "--data", "-d", help="CSV with date and rain columns."),
    out: Path = typer.Option(..., "--out", "-o", help="Path for saved model JSON."),
    wet_threshold: float = typer.Option(DEFAULT_WET_THRESHOLD, help="Minimum measurable wet-day rainfall."),
    harmonics: int = typer.Option(3, help="Number of Fourier harmonics."),
) -> None:
    df, load_summary = load_rain_csv(data, wet_threshold=wet_threshold)
    model = SeasonalHurdleRainModel().fit(df, wet_threshold=wet_threshold, harmonics=harmonics)
    model.save(out)
    typer.echo(f"Saved model to {out}")
    typer.echo(
        f"Rows: {load_summary.rows}; wet days: {load_summary.wet_days}; "
        f"trace days: {load_summary.trace_days}; gaps: {len(load_summary.gaps)}"
    )


@app.command()
def predict(
    model: Path = typer.Option(..., "--model", "-m", help="Saved model JSON."),
    date: str | None = typer.Option(None, "--date", help="Prediction date, e.g. 2026-07-15."),
    date_range: str | None = typer.Option(
        None,
        "--date-range",
        help="Inclusive date range, e.g. 2026-07-01:2026-07-31.",
    ),
    amount: float = typer.Option(..., "--amount", "-a", help="Rainfall amount in inches."),
) -> None:
    if (date is None) == (date_range is None):
        raise typer.BadParameter("provide exactly one of --date or --date-range")

    fitted = SeasonalHurdleRainModel.load(model)
    if date_range is not None:
        start, end = _parse_date_range(date_range)
        dates = pd.date_range(start, end, freq="D")
        daily_probabilities = fitted.survival_probability(dates, amount)
        probability = fitted.probability_at_least_one(dates, amount)
        typer.echo(f"start_date: {start.date().isoformat()}")
        typer.echo(f"end_date: {end.date().isoformat()}")
        typer.echo(f"days: {len(dates)}")
        typer.echo(f"amount: {amount:g}")
        typer.echo(f"probability_one_or_more_days_rain_at_least_{amount:g}: {probability:.6f}")
        typer.echo(f"daily_exceedance_probability_min: {daily_probabilities.min():.6f}")
        typer.echo(f"daily_exceedance_probability_mean: {daily_probabilities.mean():.6f}")
        typer.echo(f"daily_exceedance_probability_max: {daily_probabilities.max():.6f}")
        return

    assert date is not None
    date_value = pd.Timestamp(date)
    wet = fitted.wet_probability([date_value])[0]
    alpha = fitted.pareto_alpha([date_value])[0]
    survival = fitted.survival_probability([date_value], amount)[0]
    cdf = fitted.cdf([date_value], amount)[0]
    typer.echo(f"date: {date_value.date().isoformat()}")
    typer.echo(f"wet_probability: {wet:.6f}")
    typer.echo(f"pareto_alpha: {alpha:.6f}")
    typer.echo(f"probability_rain_at_least_{amount:g}: {survival:.6f}")
    typer.echo(f"probability_rain_below_{amount:g}: {cdf:.6f}")


@app.command("plot-seasonality")
def plot_seasonality(
    model: Path = typer.Option(..., "--model", "-m", help="Saved model JSON."),
    out: Path = typer.Option(..., "--out", "-o", help="Path for output PNG."),
) -> None:
    fitted = SeasonalHurdleRainModel.load(model)
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    wet = fitted.wet_probability(dates)
    alpha = fitted.pareto_alpha(dates)
    exceedance_amounts = [0.1, 0.25, 0.5, 1.0]

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(dates, wet, color="#1f77b4")
    axes[0].set_ylabel("P(wet)")
    axes[0].set_title("Seasonal Rainfall Hurdle Model")

    axes[1].plot(dates, alpha, color="#2ca02c")
    axes[1].set_ylabel("Pareto alpha")

    for amount in exceedance_amounts:
        axes[2].plot(dates, fitted.survival_probability(dates, amount), label=f">= {amount:g} in")
    axes[2].set_ylabel("P(exceedance)")
    axes[2].legend()

    for ax in axes:
        ax.grid(True, alpha=0.25)
    tick_positions = pd.date_range("2024-01-01", "2024-12-01", freq="MS")
    axes[2].set_xticks(tick_positions)
    axes[2].set_xticklabels([d.strftime("%b") for d in tick_positions])
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    typer.echo(f"Saved plot to {out}")


if __name__ == "__main__":
    app()
