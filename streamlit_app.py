from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from datetime import date

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from rain_model import SeasonalHurdleRainModel


PLOT_YEAR = 2024
DEFAULT_MODEL_PATH = "model.json"


def parse_month_day(value: str, year: int = PLOT_YEAR) -> pd.Timestamp:
    """Parse a month/day value using a leap year so Feb. 29 can be represented."""
    cleaned = value.strip()
    try:
        parsed = pd.to_datetime(f"{year}/{cleaned}", errors="raise")
    except ValueError as exc:
        raise ValueError("Use month/day format, such as 7/15 or 12/31.") from exc
    if parsed.year != year:
        raise ValueError("Use month/day format, such as 7/15 or 12/31.")
    return pd.Timestamp(parsed)


def month_day_label(date: pd.Timestamp) -> str:
    return date.strftime("%b %-d")


def month_day_text(value: date) -> str:
    return f"{value.month}/{value.day}"


@st.cache_resource(show_spinner=False)
def load_model_from_path(path: str) -> SeasonalHurdleRainModel:
    return SeasonalHurdleRainModel.load(path)


def load_model_from_upload(uploaded_model) -> SeasonalHurdleRainModel:
    with NamedTemporaryFile("wb", suffix=".json", delete=False) as temp:
        temp.write(uploaded_model.getbuffer())
        temp_path = temp.name
    return SeasonalHurdleRainModel.load(temp_path)


def date_range_for_selection(mode: str, date_text: str, start_text: str, end_text: str) -> pd.DatetimeIndex:
    if mode == "Single date":
        return pd.DatetimeIndex([parse_month_day(date_text)])

    start = parse_month_day(start_text)
    end = parse_month_day(end_text)
    if end < start:
        dates = pd.date_range(start, pd.Timestamp(PLOT_YEAR, 12, 31), freq="D").append(
            pd.date_range(pd.Timestamp(PLOT_YEAR + 1, 1, 1), pd.Timestamp(PLOT_YEAR + 1, end.month, end.day), freq="D")
        )
        return dates
    return pd.date_range(start, end, freq="D")


def dates_for_plot(selected_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([parse_month_day(f"{date.month}/{date.day}") for date in selected_dates])


def display_prediction(model: SeasonalHurdleRainModel, dates: pd.DatetimeIndex, amount: float) -> None:
    if len(dates) == 1:
        wet_probability = model.wet_probability(dates)[0]
        exceedance_probability = model.survival_probability(dates, amount)[0]
        st.metric("Chance of a measurable wet day", f"{wet_probability:.1%}")
        st.metric(f"Chance of at least {amount:g} inches", f"{exceedance_probability:.1%}")
        st.caption(
            "This is the model's estimate for this calendar date. It combines the usual seasonal chance of rain "
            "with how large storms tend to be at this time of year."
        )
        return

    daily_probabilities = model.survival_probability(dates, amount)
    range_probability = model.probability_at_least_one(dates, amount)
    st.metric(f"Chance of at least one day with {amount:g}+ inches", f"{range_probability:.1%}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Lowest daily chance", f"{daily_probabilities.min():.1%}")
    col2.metric("Typical daily chance", f"{daily_probabilities.mean():.1%}")
    col3.metric("Highest daily chance", f"{daily_probabilities.max():.1%}")
    st.caption(
        "The range result asks a plain-language question: what is the chance that one or more days in this window "
        "reach the rain amount you entered?"
    )


def decorate_selection(ax: plt.Axes, selected_dates: pd.DatetimeIndex) -> None:
    plot_dates = dates_for_plot(selected_dates)
    if len(selected_dates) == 1:
        ax.axvline(plot_dates[0], color="#b3261e", linewidth=2, label="Date of interest")
        ax.legend(loc="upper right")
        return
    starts_in_december = selected_dates[0].year == PLOT_YEAR and selected_dates[-1].year == PLOT_YEAR + 1
    if starts_in_december:
        ax.axvspan(plot_dates[0], pd.Timestamp(PLOT_YEAR, 12, 31), color="#b3261e", alpha=0.16, label="Dates of interest")
        ax.axvspan(pd.Timestamp(PLOT_YEAR, 1, 1), plot_dates[-1], color="#b3261e", alpha=0.16)
    else:
        ax.axvspan(plot_dates.min(), plot_dates.max(), color="#b3261e", alpha=0.16, label="Dates of interest")
    ax.legend(loc="upper right")


def format_calendar_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp(PLOT_YEAR, 1, 1), pd.Timestamp(PLOT_YEAR, 12, 31))
    ax.grid(True, alpha=0.25)


def plot_wet_probability(model: SeasonalHurdleRainModel, selected_dates: pd.DatetimeIndex) -> plt.Figure:
    calendar = pd.date_range(f"{PLOT_YEAR}-01-01", f"{PLOT_YEAR}-12-31", freq="D")
    probabilities = model.wet_probability(calendar)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(calendar, probabilities, color="#1d5f99", linewidth=2)
    decorate_selection(ax, selected_dates)
    format_calendar_axis(ax)
    ax.set_title("Seasonal chance of a measurable wet day")
    ax.set_ylabel("Probability")
    ax.yaxis.set_major_formatter(lambda x, _pos: f"{x:.0%}")
    fig.tight_layout()
    return fig


def plot_exceedance_probability(
    model: SeasonalHurdleRainModel,
    selected_dates: pd.DatetimeIndex,
    amount: float,
) -> plt.Figure:
    calendar = pd.date_range(f"{PLOT_YEAR}-01-01", f"{PLOT_YEAR}-12-31", freq="D")
    probabilities = model.survival_probability(calendar, amount)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(calendar, probabilities, color="#2f6f4e", linewidth=2)
    decorate_selection(ax, selected_dates)
    format_calendar_axis(ax)
    ax.set_title(f"Seasonal chance of at least {amount:g} inches")
    ax.set_ylabel("Probability")
    ax.yaxis.set_major_formatter(lambda x, _pos: f"{x:.0%}")
    fig.tight_layout()
    return fig


def render_prediction_tab(model: SeasonalHurdleRainModel) -> None:
    st.subheader("Prediction")
    calendar_year = date.today().year
    amount = st.number_input("Limiting rain amount, in inches", min_value=0.0, value=0.5, step=0.05, format="%.2f")
    mode = st.segmented_control("Date choice", ["Single date", "Date range"], default="Date range")
    date_entry = st.radio("Date entry", ["Type month/day", "Pick from calendar"], horizontal=True)

    if mode == "Single date":
        start_text = "7/1"
        end_text = "7/31"
        if date_entry == "Type month/day":
            date_text = st.text_input("Date", value="7/15", help="Enter month/day only, for example 7/15.")
        else:
            picked_date = st.date_input(
                "Calendar date",
                value=date(calendar_year, 7, 15),
                help="Pick any date. The year is ignored; only the month and day are used.",
            )
            date_text = month_day_text(picked_date)
            st.caption(f"Using {date_text}. The calendar year is ignored.")
    else:
        date_text = "7/15"
        if date_entry == "Type month/day":
            col1, col2 = st.columns(2)
            start_text = col1.text_input("Start date", value="7/1", help="Enter month/day only.")
            end_text = col2.text_input("End date", value="7/31", help="Enter month/day only.")
        else:
            col1, col2 = st.columns(2)
            picked_start = col1.date_input(
                "Start date",
                value=date(calendar_year, 7, 1),
                help="Pick any date. The year is ignored; only the month and day are used.",
            )
            picked_end = col2.date_input(
                "End date",
                value=date(calendar_year, 7, 31),
                help="Pick any date. The year is ignored; only the month and day are used.",
            )
            start_text = month_day_text(picked_start)
            end_text = month_day_text(picked_end)
            st.caption(f"Using {start_text} through {end_text}. The calendar years are ignored.")

    try:
        selected_dates = date_range_for_selection(mode, date_text, start_text, end_text)
    except ValueError as exc:
        st.error(str(exc))
        return

    display_prediction(model, selected_dates, amount)

    st.subheader("Seasonal Context")
    wet_plot = plot_wet_probability(model, selected_dates)
    st.pyplot(wet_plot)
    st.write(
        "This line shows the model's estimate of how often a day is measurably wet at each point in the year. "
        "It is about the chance of getting real rain at all, not about how heavy that rain is. In Phoenix-area "
        "rainfall, that seasonal pattern matters because winter storms and summer monsoon storms arrive for "
        "different reasons and at different times."
    )

    exceedance_plot = plot_exceedance_probability(model, selected_dates, amount)
    st.pyplot(exceedance_plot)
    st.write(
        "This line shows the chance that a single day reaches or exceeds the amount you entered. It combines two "
        "ideas: first, whether that calendar day is likely to be wet, and second, if it is wet, whether the storm "
        "is likely to be large enough. The highlighted date or window lets you compare your choice with the rest "
        "of the year."
    )


def render_background_tab(model: SeasonalHurdleRainModel) -> None:
    st.subheader("Background")
    st.markdown(
        """
        This tool looks at rainfall as a seasonal pattern, not as a forecast for a specific storm. It asks questions
        like: On this part of the calendar, how often does measurable rain happen, and when it does happen, how large
        are those storms usually?

        The model separates those two questions. First it estimates the chance that a day is wet at all. Then, for
        days that are wet, it estimates the chance that the rain total reaches the amount you care about. This matters
        in the Phoenix area because rain is not spread evenly through the year. Winter systems and summer monsoon
        storms create different seasonal patterns.

        The date fields use month and day because the model is about the seasonal cycle. July 15 is treated as
        "mid-July" no matter what year appears in a calendar picker. For a range, the app reports the chance that at
        least one day in that window reaches the chosen amount.
        """
    )

    st.subheader("For geeks")
    st.markdown(
        f"""
        Daily rainfall is modeled with a seasonal hurdle model. Let `x` be daily rainfall and let `xm` be the
        measurable-rain threshold. This model uses `xm = {model.wet_threshold:g}` inches. Values between zero and
        `xm` are treated as trace rainfall and counted as dry.

        The first hurdle is wet-day occurrence:

        ```text
        P(wet on day d) = logistic(F(d) * beta)
        ```

        `F(d)` is a Fourier basis over calendar day. It contains an intercept plus seasonal sine and cosine terms:

        ```text
        1, sin(2*pi*k*t), cos(2*pi*k*t), for k = 1..K
        ```

        where `t` is the fraction of the way through the year and `K = {model.harmonics}` for this loaded model.
        The smooth basis lets the probability vary through the year without estimating a separate value for every
        calendar date.

        Conditional on a measurable wet day, storm total is modeled with a Pareto Type I survival function:

        ```text
        P(x >= a | wet on day d) = (xm / a) ^ alpha(d), for a >= xm
        ```

        The Pareto shape also varies seasonally:

        ```text
        alpha(d) = exp(F(d) * gamma)
        ```

        The exponential link keeps `alpha(d)` positive. The wet-day parameters are fit with logistic regression.
        The Pareto parameters are fit by maximum likelihood using only measurable wet days.

        The unconditional single-day exceedance probability is:

        ```text
        P(rain >= a on day d) = P(wet on day d) * P(x >= a | wet on day d)
        ```

        For a date range, the app reports the probability that one or more days reaches the amount, assuming daily
        exceedance events are independent after conditioning on the seasonal model:

        ```text
        P(one or more days >= a) = 1 - product(1 - P(rain >= a on day d))
        ```
        """
    )


def render_help_tab() -> None:
    st.subheader("Help")
    st.markdown(
        """
        Use the Predictions tab when you want to answer one of two questions:

        1. What is the chance of getting at least a certain amount of rain on one calendar date?
        2. What is the chance that at least one day in a date range reaches that amount?

        Start with the limiting rain amount. This is the amount you care about, in inches. For example, enter `0.50`
        if you want to know the chance of getting a half inch or more.

        Choose Single date if you care about one day, such as July 15. Choose Date range if you care about a window,
        such as July 1 through July 31. Dates use only the month and day because the model is about the normal seasonal
        pattern, not a forecast for a particular year.

        You can enter dates two ways. Type month/day if you prefer a simple entry like `7/15`. Pick from calendar if
        you prefer clicking a date. When you use the calendar, ignore the year shown there; the app only uses the month
        and day.

        Read the main result first. For a single date, the app shows the chance of a measurable wet day and the chance
        of reaching your rain amount. For a range, it shows the chance that one or more days in that window reaches your
        rain amount, plus the low, typical, and high daily chances inside the range.

        The plots below the result give seasonal context. The red line or shaded red area marks the date or date range
        you selected, so you can see whether your choice falls in a wetter or drier part of the year.
        """
    )


def main() -> None:
    st.set_page_config(page_title="Pointe Rain Predictions", layout="centered")
    st.title("Pointe Rain Predictions")
    st.write(
        "Estimate the chance of reaching a rain amount on a particular calendar date or during a seasonal window."
    )

    with st.sidebar:
        st.header("Model")
        model_source = st.radio("Load model from", ["File path", "Upload JSON"], horizontal=True)
        uploaded_model = None
        model_path = DEFAULT_MODEL_PATH
        if model_source == "File path":
            model_path = st.text_input("Saved model JSON", value=DEFAULT_MODEL_PATH)
        else:
            uploaded_model = st.file_uploader("Saved model JSON", type=["json"])

    try:
        if model_source == "Upload JSON":
            if uploaded_model is None:
                st.info("Upload a fitted model JSON to begin.")
                return
            model = load_model_from_upload(uploaded_model)
        else:
            if not Path(model_path).exists():
                st.info(f"Fit a model first or choose a model file. I looked for `{model_path}`.")
                st.code("uv run python main.py fit --data 68200_rain_cleaned.csv --out model.json")
                return
            model = load_model_from_path(model_path)
    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        return

    prediction_tab, background_tab, help_tab = st.tabs(["Predictions", "Background", "Help"])
    with prediction_tab:
        render_prediction_tab(model)
    with background_tab:
        render_background_tab(model)
    with help_tab:
        render_help_tab()


if __name__ == "__main__":
    main()
