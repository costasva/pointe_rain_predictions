from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit


DEFAULT_WET_THRESHOLD = 0.03937


@dataclass(frozen=True)
class DateGap:
    start: pd.Timestamp
    end: pd.Timestamp
    missing_days: int


@dataclass(frozen=True)
class FitSummary:
    rows: int
    wet_days: int
    trace_days: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    gaps: tuple[DateGap, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "wet_days": self.wet_days,
            "trace_days": self.trace_days,
            "date_min": self.date_min.date().isoformat(),
            "date_max": self.date_max.date().isoformat(),
            "gaps": [
                {
                    "start": gap.start.date().isoformat(),
                    "end": gap.end.date().isoformat(),
                    "missing_days": gap.missing_days,
                }
                for gap in self.gaps
            ],
        }


def load_rain_csv(path: str | Path, wet_threshold: float = DEFAULT_WET_THRESHOLD) -> tuple[pd.DataFrame, FitSummary]:
    """Load daily rainfall data and mark measurable wet days."""
    df = pd.read_csv(path)
    required = {"date", "rain"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    df = df.loc[:, ["date", "rain"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["rain"] = pd.to_numeric(df["rain"], errors="raise")
    if df["rain"].isna().any():
        raise ValueError("rain column contains missing values")
    if (df["rain"] < 0).any():
        raise ValueError("rain column contains negative values")
    if df["date"].duplicated().any():
        duplicated = df.loc[df["date"].duplicated(), "date"].dt.date.astype(str).tolist()
        raise ValueError(f"date column contains duplicate dates: {', '.join(duplicated[:5])}")

    df = df.sort_values("date").reset_index(drop=True)
    df["wet"] = df["rain"] >= wet_threshold
    df["trace"] = (df["rain"] > 0) & (df["rain"] < wet_threshold)

    gaps: list[DateGap] = []
    deltas = df["date"].diff().dt.days
    for idx, delta in deltas[deltas > 1].items():
        gaps.append(
            DateGap(
                start=df.loc[idx - 1, "date"],
                end=df.loc[idx, "date"],
                missing_days=int(delta - 1),
            )
        )

    summary = FitSummary(
        rows=len(df),
        wet_days=int(df["wet"].sum()),
        trace_days=int(df["trace"].sum()),
        date_min=df["date"].min(),
        date_max=df["date"].max(),
        gaps=tuple(gaps),
    )
    return df, summary


def _coerce_dates(dates: Any) -> pd.DatetimeIndex:
    values = pd.to_datetime(dates)
    if isinstance(values, pd.Timestamp):
        return pd.DatetimeIndex([values])
    return pd.DatetimeIndex(values)


def annual_fraction(dates: Any) -> np.ndarray:
    dt = _coerce_dates(dates)
    day_zero_based = dt.dayofyear.to_numpy(dtype=float) - 1.0
    days_in_year = np.where(dt.is_leap_year, 366.0, 365.0)
    return day_zero_based / days_in_year


def fourier_features(dates: Any, harmonics: int) -> np.ndarray:
    if harmonics < 0:
        raise ValueError("harmonics must be non-negative")
    t = annual_fraction(dates)
    columns = [np.ones_like(t)]
    for k in range(1, harmonics + 1):
        angle = 2.0 * np.pi * k * t
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))
    return np.column_stack(columns)


def _pareto_nll(beta: np.ndarray, x: np.ndarray, y: np.ndarray, xm: float) -> tuple[float, np.ndarray]:
    eta = x @ beta
    alpha = np.exp(eta)
    log_y = np.log(y)
    log_ratio = log_y - np.log(xm)
    nll = np.sum(-eta + alpha * log_ratio + log_y)
    grad = x.T @ (alpha * log_ratio - 1.0)
    return float(nll), grad


@dataclass
class SeasonalHurdleRainModel:
    wet_threshold: float = DEFAULT_WET_THRESHOLD
    harmonics: int = 3
    occurrence_coef: np.ndarray | None = None
    pareto_coef: np.ndarray | None = None
    summary: FitSummary | None = None

    def fit(
        self,
        dataframe: pd.DataFrame,
        wet_threshold: float = DEFAULT_WET_THRESHOLD,
        harmonics: int = 3,
    ) -> "SeasonalHurdleRainModel":
        if dataframe.empty:
            raise ValueError("cannot fit model with an empty dataframe")
        if wet_threshold <= 0:
            raise ValueError("wet_threshold must be positive")
        if harmonics < 0:
            raise ValueError("harmonics must be non-negative")

        df = dataframe.copy()
        if "date" not in df or "rain" not in df:
            raise ValueError("dataframe must contain date and rain columns")
        df["date"] = pd.to_datetime(df["date"], errors="raise")
        df["rain"] = pd.to_numeric(df["rain"], errors="raise")
        df = df.sort_values("date").reset_index(drop=True)
        df["wet"] = df["rain"] >= wet_threshold
        df["trace"] = (df["rain"] > 0) & (df["rain"] < wet_threshold)

        wet_total = int(df["wet"].sum())
        if wet_total == 0:
            raise ValueError("cannot fit storm-total model without measurable wet days")

        x_all = fourier_features(df["date"], harmonics)
        y_wet = df["wet"].astype(int).to_numpy()
        occurrence = sm.GLM(y_wet, x_all, family=sm.families.Binomial()).fit(maxiter=1000)

        wet_df = df[df["wet"]].copy()
        x_wet = fourier_features(wet_df["date"], harmonics)
        rain_wet = wet_df["rain"].to_numpy(dtype=float)
        constant_alpha = 1.0 / np.mean(np.log(rain_wet / wet_threshold))
        initial_beta = np.zeros(x_wet.shape[1])
        initial_beta[0] = np.log(max(constant_alpha, 1e-6))

        result = minimize(
            lambda beta: _pareto_nll(beta, x_wet, rain_wet, wet_threshold),
            initial_beta,
            method="BFGS",
            jac=True,
            options={"maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(f"Pareto fit failed: {result.message}")

        self.wet_threshold = float(wet_threshold)
        self.harmonics = int(harmonics)
        self.occurrence_coef = np.asarray(occurrence.params, dtype=float)
        self.pareto_coef = np.asarray(result.x, dtype=float)

        gaps: list[DateGap] = []
        deltas = df["date"].diff().dt.days
        for idx, delta in deltas[deltas > 1].items():
            gaps.append(
                DateGap(
                    start=df.loc[idx - 1, "date"],
                    end=df.loc[idx, "date"],
                    missing_days=int(delta - 1),
                )
            )
        self.summary = FitSummary(
            rows=len(df),
            wet_days=wet_total,
            trace_days=int(df["trace"].sum()),
            date_min=df["date"].min(),
            date_max=df["date"].max(),
            gaps=tuple(gaps),
        )
        return self

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        wet_threshold: float = DEFAULT_WET_THRESHOLD,
        harmonics: int = 3,
    ) -> "SeasonalHurdleRainModel":
        df, _summary = load_rain_csv(path, wet_threshold=wet_threshold)
        return cls().fit(df, wet_threshold=wet_threshold, harmonics=harmonics)

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray]:
        if self.occurrence_coef is None or self.pareto_coef is None:
            raise RuntimeError("model is not fitted")
        return self.occurrence_coef, self.pareto_coef

    def wet_probability(self, dates: Any) -> np.ndarray:
        occurrence_coef, _ = self._require_fitted()
        x = fourier_features(dates, self.harmonics)
        return expit(x @ occurrence_coef)

    def pareto_alpha(self, dates: Any) -> np.ndarray:
        _, pareto_coef = self._require_fitted()
        x = fourier_features(dates, self.harmonics)
        return np.exp(x @ pareto_coef)

    def survival_probability(self, dates: Any, amount: float | np.ndarray) -> np.ndarray:
        amount_array = np.asarray(amount, dtype=float)
        wet_prob = self.wet_probability(dates)
        alpha = self.pareto_alpha(dates)
        amount_broadcast = np.broadcast_to(amount_array, wet_prob.shape)
        survival = np.zeros_like(wet_prob, dtype=float)
        positive = amount_broadcast > 0
        below_threshold = positive & (amount_broadcast <= self.wet_threshold)
        above_threshold = amount_broadcast > self.wet_threshold
        survival[below_threshold] = wet_prob[below_threshold]
        survival[above_threshold] = wet_prob[above_threshold] * (
            self.wet_threshold / amount_broadcast[above_threshold]
        ) ** alpha[above_threshold]
        survival[~positive] = 1.0
        return survival

    def cdf(self, dates: Any, amount: float | np.ndarray) -> np.ndarray:
        return 1.0 - self.survival_probability(dates, amount)

    def probability_between(self, dates: Any, low: float, high: float) -> np.ndarray:
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        return self.survival_probability(dates, low) - self.survival_probability(dates, high)

    def probability_at_least_one(self, dates: Any, amount: float) -> float:
        daily_probabilities = np.clip(self.survival_probability(dates, amount), 0.0, 1.0)
        return float(1.0 - np.exp(np.sum(np.log1p(-daily_probabilities))))

    def range_exceedance_probability(self, start: Any, end: Any, amount: float) -> float:
        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)
        if end_date < start_date:
            raise ValueError("end date must be greater than or equal to start date")
        dates = pd.date_range(start_date, end_date, freq="D")
        return self.probability_at_least_one(dates, amount)

    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "wet_threshold": self.wet_threshold,
            "harmonics": self.harmonics,
            "occurrence_coef": self.occurrence_coef.tolist() if self.occurrence_coef is not None else None,
            "pareto_coef": self.pareto_coef.tolist() if self.pareto_coef is not None else None,
            "summary": self.summary.as_dict() if self.summary is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SeasonalHurdleRainModel":
        model = cls(
            wet_threshold=float(payload["wet_threshold"]),
            harmonics=int(payload["harmonics"]),
            occurrence_coef=np.asarray(payload["occurrence_coef"], dtype=float),
            pareto_coef=np.asarray(payload["pareto_coef"], dtype=float),
        )
        return model

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SeasonalHurdleRainModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
