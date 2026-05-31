# HOA Rain Predictions

Seasonal hurdle model for daily rainfall in the Phoenix area.

The model has two smooth seasonal pieces:

- A wet-day occurrence model, fitted with logistic regression.
- A storm-total model, fitted as a Pareto Type I distribution conditional on measurable rain.

Both pieces use a Fourier basis over calendar day. The default wet threshold is `0.03937` inches, so smaller positive values are treated as trace rainfall.

## Usage

```bash
uv run python main.py fit --data 68200_rain_cleaned.csv --out model.json
uv run python main.py predict --model model.json --date 2026-07-15 --amount 0.50
uv run python main.py predict --model model.json --date-range 2026-07-01:2026-07-31 --amount 0.50
uv run python main.py plot-seasonality --model model.json --out seasonal_diagnostics.png
```
