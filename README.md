# HOA Rain Predictions

Seasonal hurdle model for daily rainfall in the Phoenix area.

The model has two smooth seasonal pieces:

- A wet-day occurrence model, fitted with logistic regression.
- A storm-total model, fitted as a Pareto Type I distribution conditional on measurable rain.

Both pieces use a Fourier basis over calendar day. The default wet threshold is `0.03937` inches, so smaller positive values are treated as trace rainfall.

## Theory

Daily rainfall is modeled with a hurdle model. The first part predicts whether a measurable storm occurs on a day, and the second part predicts the storm total given that measurable rain occurred. This matches the Phoenix-area assumption that most rainy days are caused by one short storm.

Let `x` be the daily rainfall amount and let `xm = 0.03937` inches be the measurable-rain threshold. Days with `0 < x < xm` are treated as trace rainfall and counted as dry for this model.

The occurrence model estimates the probability of a wet day:

```text
P(wet on day d) = logistic(F(d) * beta)
```

`F(d)` is a Fourier basis for the day of year. It contains an intercept plus seasonal sine and cosine terms:

```text
1, sin(2*pi*k*t), cos(2*pi*k*t), for k = 1..K
```

where `t` is the fraction of the way through the year and `K` defaults to `3`. This makes the wet-day probability vary smoothly through the year instead of estimating a separate probability for each calendar day.

For days with measurable rain, the storm total is modeled with a Pareto Type I distribution:

```text
P(x >= a | wet on day d) = (xm / a) ^ alpha(d), for a >= xm
```

The Pareto shape parameter also changes smoothly through the year:

```text
alpha(d) = exp(F(d) * gamma)
```

The exponential keeps `alpha(d)` positive. The occurrence parameters are fit with logistic regression, and the Pareto parameters are fit by maximum likelihood using only measurable wet days.

The unconditional probability of at least `a` inches on a single day combines both pieces:

```text
P(rain >= a on day d) = P(wet on day d) * P(x >= a | wet on day d)
```

For a date range, the CLI reports the probability that one or more days in the range reach the requested amount. This assumes daily exceedance events are independent after conditioning on the seasonal model:

```text
P(one or more days >= a) = 1 - product(1 - P(rain >= a on day d))
```

## Usage

```bash
uv run python main.py fit --data 68200_rain_cleaned.csv --out model.json
uv run python main.py predict --model model.json --date 2026-07-15 --amount 0.50
uv run python main.py predict --model model.json --date-range 2026-07-01:2026-07-31 --amount 0.50
uv run python main.py plot-seasonality --model model.json --out seasonal_diagnostics.png
uv run streamlit run streamlit_app.py
```

The Streamlit app assumes a model has already been fit and saved as JSON. By default it looks for `model.json`,
but the sidebar also accepts a different model path or an uploaded model file.
