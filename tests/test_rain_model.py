from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from main import app
from rain_model import DEFAULT_WET_THRESHOLD, SeasonalHurdleRainModel, fourier_features, load_rain_csv


def test_load_rain_csv_classifies_trace_and_reports_gaps(tmp_path: Path) -> None:
    csv_path = tmp_path / "rain.csv"
    csv_path.write_text(
        "date,rain\n"
        "2024-01-03,0.03937\n"
        "2024-01-01,0\n"
        "2024-01-04,0.00002\n"
        "2024-01-07,0.07874\n",
        encoding="utf-8",
    )

    df, summary = load_rain_csv(csv_path)

    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-01-03", "2024-01-04", "2024-01-07"]
    assert df["wet"].tolist() == [False, True, False, True]
    assert df["trace"].tolist() == [False, False, True, False]
    assert summary.wet_days == 2
    assert summary.trace_days == 1
    assert [gap.missing_days for gap in summary.gaps] == [1, 2]


def test_fourier_features_shape_and_cyclic_new_year_behavior() -> None:
    features = fourier_features(pd.to_datetime(["2024-01-01", "2025-01-01"]), harmonics=3)

    assert features.shape == (2, 7)
    np.testing.assert_allclose(features[0], features[1], atol=1e-12)


def test_constant_pareto_fit_on_synthetic_data_is_close() -> None:
    rng = np.random.default_rng(42)
    alpha = 2.5
    xm = DEFAULT_WET_THRESHOLD
    dates = pd.date_range("2020-01-01", periods=2000, freq="D")
    u = rng.random(len(dates))
    rain = xm / (1.0 - u) ** (1.0 / alpha)
    df = pd.DataFrame({"date": dates, "rain": rain})

    model = SeasonalHurdleRainModel().fit(df, harmonics=0)

    assert abs(model.pareto_alpha(["2026-07-15"])[0] - alpha) < 0.15
    assert model.wet_probability(["2026-07-15"])[0] > 0.99


def test_prediction_formulas_with_manual_coefficients() -> None:
    model = SeasonalHurdleRainModel(
        wet_threshold=0.1,
        harmonics=0,
        occurrence_coef=np.array([0.0]),
        pareto_coef=np.array([np.log(2.0)]),
    )
    date = ["2026-07-15"]

    assert model.wet_probability(date)[0] == 0.5
    assert model.survival_probability(date, 0.05)[0] == 0.5
    assert model.survival_probability(date, 0.2)[0] == 0.5 * (0.1 / 0.2) ** 2.0
    assert model.cdf(date, 0.2)[0] == 1.0 - model.survival_probability(date, 0.2)[0]
    assert model.probability_between(date, 0.1, 0.2)[0] == 0.5 - 0.5 * (0.1 / 0.2) ** 2.0


def test_range_exceedance_probability_assumes_independent_days() -> None:
    model = SeasonalHurdleRainModel(
        wet_threshold=0.1,
        harmonics=0,
        occurrence_coef=np.array([0.0]),
        pareto_coef=np.array([np.log(2.0)]),
    )
    daily_probability = 0.5 * (0.1 / 0.2) ** 2.0

    probability = model.range_exceedance_probability("2026-07-01", "2026-07-03", 0.2)

    assert probability == 1.0 - (1.0 - daily_probability) ** 3


def test_cli_fit_predict_and_plot_smoke(tmp_path: Path) -> None:
    data_path = tmp_path / "rain.csv"
    rows = ["date,rain"]
    for date in pd.date_range("2020-01-01", periods=730, freq="D"):
        if date.month in {7, 8} and date.day % 4 == 0:
            rain = "0.19685"
        elif date.month in {1, 2} and date.day % 8 == 0:
            rain = "0.07874"
        else:
            rain = "0"
        rows.append(f"{date.date().isoformat()},{rain}")
    data_path.write_text("\n".join(rows), encoding="utf-8")
    model_path = tmp_path / "model.json"
    plot_path = tmp_path / "plot.png"
    runner = CliRunner()

    fit_result = runner.invoke(app, ["fit", "--data", str(data_path), "--out", str(model_path)])
    assert fit_result.exit_code == 0, fit_result.output
    assert json.loads(model_path.read_text(encoding="utf-8"))["harmonics"] == 3

    predict_result = runner.invoke(app, ["predict", "--model", str(model_path), "--date", "2026-07-15", "--amount", "0.5"])
    assert predict_result.exit_code == 0, predict_result.output
    assert "wet_probability" in predict_result.output

    range_result = runner.invoke(
        app,
        [
            "predict",
            "--model",
            str(model_path),
            "--date-range",
            "2026-07-01:2026-07-31",
            "--amount",
            "0.5",
        ],
    )
    assert range_result.exit_code == 0, range_result.output
    assert "probability_one_or_more_days_rain_at_least_0.5" in range_result.output

    plot_result = runner.invoke(app, ["plot-seasonality", "--model", str(model_path), "--out", str(plot_path)])
    assert plot_result.exit_code == 0, plot_result.output
    assert plot_path.exists()
