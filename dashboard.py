"""Interactive, read-only dashboard for the Tata Play retention capstone."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_churn_features
from src.spend_model import SPEND_FEATURES


ROOT = Path(__file__).resolve().parent
RISK_HIGH = 0.40
RISK_MEDIUM = 0.20
PALETTE = {
    "navy": "#15324B",
    "teal": "#00A6A6",
    "blue": "#4C78A8",
    "gold": "#F2B84B",
    "coral": "#E76F6F",
    "green": "#54A878",
    "muted": "#66788A",
}
CHART_COLORS = [PALETTE["teal"], PALETTE["blue"], PALETTE["gold"], PALETTE["coral"], PALETTE["green"]]

st.set_page_config(
    page_title="Tata Play Retention Copilot",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --ink: #15324B; --teal: #00A6A6; --canvas: #F4F7FA; }
    .stApp { background: var(--canvas); }
    [data-testid="stSidebar"] { background: #102A43; }
    [data-testid="stSidebar"] * { color: #F4F8FB; }
    .hero {
        padding: 1.4rem 1.7rem; border-radius: 18px; color: white;
        background: linear-gradient(115deg, #102A43 0%, #176B78 68%, #00A6A6 100%);
        margin-bottom: 1.1rem;
    }
    .hero h1 { margin: 0 0 .25rem 0; font-size: 2rem; }
    .hero p { margin: 0; color: #E1F4F4; font-size: 1rem; }
    .kpi-card {
        min-height: 112px; padding: 1rem 1.1rem; border-radius: 14px;
        background: white; border: 1px solid #E1E9EF;
        box-shadow: 0 4px 14px rgba(21, 50, 75, .06);
    }
    .kpi-label { color: #66788A; font-size: .84rem; margin-bottom: .35rem; }
    .kpi-value { color: #15324B; font-size: 1.55rem; font-weight: 700; line-height: 1.15; }
    .kpi-help { color: #66788A; font-size: .76rem; margin-top: .35rem; }
    .section-note { color: #66788A; font-size: .9rem; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _read_csv_cached(path: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def _read_json_cached(path: str, modified_ns: int) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _read_jsonl_cached(path: str, modified_ns: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object at line {line_number}.")
            records.append(record)
    return records


@st.cache_data(show_spinner=False)
def _read_sqlite_cached(path: str, table: str, modified_ns: int) -> pd.DataFrame:
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    escaped_table = table.replace('"', '""')
    with sqlite3.connect(uri, uri=True) as connection:
        return pd.read_sql_query(f'SELECT * FROM "{escaped_table}"', connection)


@st.cache_resource(show_spinner=False)
def _load_model_cached(path: str, modified_ns: int) -> Any:
    return joblib.load(path)


def _file_signature(relative_path: str) -> tuple[Path, int] | None:
    path = ROOT / relative_path
    try:
        return path, path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def load_csv(relative_path: str) -> pd.DataFrame | None:
    """Load one project CSV through Streamlit's cache; never write to it."""
    signature = _file_signature(relative_path)
    if signature is None:
        return None
    path, modified_ns = signature
    return _read_csv_cached(str(path), modified_ns)


def load_json(relative_path: str) -> Any | None:
    """Load one project JSON document through Streamlit's cache."""
    signature = _file_signature(relative_path)
    if signature is None:
        return None
    path, modified_ns = signature
    return _read_json_cached(str(path), modified_ns)


def load_jsonl(relative_path: str) -> list[dict[str, Any]] | None:
    """Load JSON Lines records without changing the source file."""
    signature = _file_signature(relative_path)
    if signature is None:
        return None
    path, modified_ns = signature
    return _read_jsonl_cached(str(path), modified_ns)


def load_sqlite_table(relative_path: str, table: str) -> pd.DataFrame | None:
    """Load an SQLite table using a read-only connection."""
    signature = _file_signature(relative_path)
    if signature is None:
        return None
    path, modified_ns = signature
    return _read_sqlite_cached(str(path), table, modified_ns)


def score_population(
    subscribers: pd.DataFrame,
    recharges: pd.DataFrame,
    churn_model: Any,
    spend_model: Any,
) -> pd.DataFrame:
    """Apply the fitted capstone models to current clean subscriber records."""
    features = build_churn_features(subscribers, recharges)
    churn_inputs = features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    result = subscribers[["subscriber_id", "churned"]].copy()
    result["churn_probability"] = churn_model.predict_proba(churn_inputs)[:, 1]
    result["predicted_next_recharge_inr"] = spend_model.predict(subscribers[SPEND_FEATURES])
    result["revenue_at_risk_inr"] = (
        result["churn_probability"] * result["predicted_next_recharge_inr"]
    )
    result["risk_band"] = result["churn_probability"].map(risk_band)
    return result


def risk_band(probability: float) -> str:
    """Use the existing retention-copilot probability bands."""
    if pd.isna(probability):
        return "Unknown"
    if probability >= RISK_HIGH:
        return "High"
    if probability >= RISK_MEDIUM:
        return "Medium"
    return "Low"


def read_sources() -> tuple[dict[str, Any], dict[str, str]]:
    """Read the repository's existing input and output artifacts once per cache key."""
    sources: dict[str, Any] = {}
    errors: dict[str, str] = {}
    csv_paths = {
        "subscribers": "data/clean/subscribers.csv",
        "recharges": "data/clean/recharges.csv",
        "plans": "data/clean/plans.csv",
        "tickets": "data/raw/tickets.csv",
        "test_scores": "outputs/test_scores.csv",
        "segments": "outputs/segments.csv",
        "priority": "outputs/retention_priority.csv",
        "ticket_classification": "outputs/ticket_classification.csv",
        "rag_eval": "outputs/rag_eval.csv",
    }
    json_paths = {
        "churn_report": "outputs/churn_report.json",
        "spend_report": "outputs/spend_report.json",
        "execution_report": "outputs/execution_report.json",
    }
    jsonl_paths = {
        "extractions": "outputs/ticket_extractions.jsonl",
        "briefs": "outputs/retention_briefs.jsonl",
    }
    for key, path in csv_paths.items():
        try:
            sources[key] = load_csv(path)
        except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
            sources[key] = None
            errors[path] = str(exc)
    for key, path in json_paths.items():
        try:
            sources[key] = load_json(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            sources[key] = None
            errors[path] = str(exc)
    for key, path in jsonl_paths.items():
        try:
            sources[key] = load_jsonl(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            sources[key] = None
            errors[path] = str(exc)
    return sources, errors


def require_frame(
    sources: dict[str, Any],
    key: str,
    label: str,
    required_columns: tuple[str, ...] = (),
) -> pd.DataFrame | None:
    frame = sources.get(key)
    if frame is None:
        st.warning(f"{label} is unavailable. Check that its expected project file exists and is readable.")
        return None
    if frame.empty:
        st.warning(f"{label} is present but contains no records.")
        return None
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        st.error(f"{label} is missing required columns: {', '.join(missing)}.")
        return None
    return frame


def require_records(sources: dict[str, Any], key: str, label: str) -> list[dict[str, Any]] | None:
    records = sources.get(key)
    if records is None:
        st.warning(f"{label} is unavailable. Check that its expected project file exists and is readable.")
        return None
    if not records:
        st.warning(f"{label} is present but contains no records.")
        return None
    return records


def format_inr(value: Any, decimals: int = 0) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "Unavailable"
    return f"₹{number:,.{decimals}f}"


def format_percent(value: Any) -> str:
    number = pd.to_numeric(value, errors="coerce")
    return f"{number:.1%}" if pd.notna(number) else "Unavailable"


def show_kpis(items: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        with column:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-value">{value}</div>
                  <div class="kpi-help">{help_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def style_figure(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        font={"family": "Inter, Segoe UI, sans-serif", "color": PALETTE["navy"]},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 16, "r": 16, "t": 42, "b": 16},
        legend_title_text="",
    )
    return figure


def show_chart(figure: go.Figure, key: str) -> None:
    st.plotly_chart(style_figure(figure), width="stretch", key=key)


def add_download(frame: pd.DataFrame, name: str, label: str = "Download CSV") -> None:
    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=name,
        mime="text/csv",
    )


def get_population_scores(sources: dict[str, Any]) -> tuple[pd.DataFrame | None, str | None]:
    needed = [
        "data/clean/subscribers.csv",
        "data/clean/recharges.csv",
        "outputs/churn_model.joblib",
        "outputs/ridge_spend_model.joblib",
    ]
    signatures = [_file_signature(path) for path in needed]
    missing = [path for path, signature in zip(needed, signatures) if signature is None]
    if missing:
        return None, f"Full-population scoring is unavailable; missing: {', '.join(missing)}."
    if sources.get("subscribers") is None or sources.get("recharges") is None:
        return None, "Full-population scoring is unavailable because clean subscriber or recharge data is missing."
    if sources["subscribers"].empty or sources["recharges"].empty:
        return None, "Full-population scoring is unavailable because clean subscriber or recharge data is empty."
    cache_key = tuple((str(path), modified_ns) for path, modified_ns in signatures)
    if st.session_state.get("_population_scores_key") == cache_key:
        return st.session_state["_population_scores"], None
    try:
        subscribers_signature, recharges_signature, churn_signature, spend_signature = signatures
        with st.spinner("Scoring subscribers with the saved models..."):
            churn_model = _load_model_cached(str(churn_signature[0]), churn_signature[1])
            spend_model = _load_model_cached(str(spend_signature[0]), spend_signature[1])
            scored = score_population(sources["subscribers"], sources["recharges"], churn_model, spend_model)
    except (OSError, EOFError, ImportError, KeyError, TypeError, ValueError) as exc:
        return None, f"Could not score the full subscriber population with the saved models: {exc}"
    st.session_state["_population_scores_key"] = cache_key
    st.session_state["_population_scores"] = scored
    return scored, None


def build_segment_frame(subscribers: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    return subscribers.merge(segments, on="subscriber_id", how="left")


def render_overview(sources: dict[str, Any], population_scores: pd.DataFrame | None) -> None:
    st.header("Executive Overview")
    subscribers = require_frame(
        sources, "subscribers", "Clean subscriber data",
        ("subscriber_id", "churned", "monthly_recharge_inr"),
    )
    if subscribers is None:
        return
    churned = pd.to_numeric(subscribers["churned"], errors="coerce")
    active_count = int(churned.eq(0).sum())
    churned_count = int(churned.eq(1).sum())
    known_count = int(churned.isin([0, 1]).sum())
    churn_rate = churned.eq(1).sum() / known_count if known_count else float("nan")

    recharges = sources.get("recharges")
    successful_revenue: float | None = None
    monthly_revenue = pd.DataFrame()
    if recharges is not None and {"status", "amount_inr", "recharge_date"}.issubset(recharges.columns):
        success = recharges["status"].fillna("").astype(str).str.strip().str.lower().eq("success")
        recharge_amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
        successful_revenue = recharge_amounts.loc[success].sum(min_count=1)
        dates = pd.to_datetime(recharges.loc[success, "recharge_date"], errors="coerce")
        monthly = pd.DataFrame(
            {"month": dates.dt.to_period("M"), "revenue": recharge_amounts.loc[success]}
        ).dropna()
        if not monthly.empty:
            monthly_revenue = monthly.groupby("month", as_index=False)["revenue"].sum()
            monthly_revenue["month"] = monthly_revenue["month"].astype(str)

    top15 = sources.get("priority")
    top15_risk = (
        pd.to_numeric(top15["revenue_at_risk_inr"], errors="coerce").sum(min_count=1)
        if top15 is not None and "revenue_at_risk_inr" in top15
        else None
    )
    estimated_risk = (
        pd.to_numeric(population_scores["revenue_at_risk_inr"], errors="coerce").sum(min_count=1)
        if population_scores is not None
        else top15_risk
    )
    risk_help = "All subscribers; probability × predicted next recharge" if population_scores is not None else "Available generated priority cohort only"
    high_risk_count = (
        int(population_scores["risk_band"].eq("High").sum())
        if population_scores is not None
        else None
    )
    if high_risk_count is None:
        briefs = sources.get("briefs")
        if briefs:
            high_risk_count = sum(record.get("risk_band") == "High" for record in briefs)
    ticket_total = len(sources["tickets"]) if sources.get("tickets") is not None else None
    churn_text = f"{churn_rate:.1%}" if pd.notna(churn_rate) else "Unavailable"
    show_kpis(
        [
            ("Total subscribers", f"{len(subscribers):,}", "Clean subscriber records"),
            ("Active subscribers", f"{active_count:,}", "Observed churn label = 0"),
            ("Churned subscribers", f"{churned_count:,}", "Observed churn label = 1"),
            ("Churn rate", churn_text, "Based on non-null observed labels"),
        ]
    )
    st.write("")
    show_kpis(
        [
            ("Recharge revenue", format_inr(successful_revenue), "Successful clean recharges"),
            ("Estimated revenue at risk", format_inr(estimated_risk, 2), risk_help),
            ("High-risk subscribers", f"{high_risk_count:,}" if high_risk_count is not None else "Unavailable", "Model-scored population where available"),
            ("Support tickets", f"{ticket_total:,}" if ticket_total is not None else "Unavailable", "Supplied raw ticket records"),
        ]
    )

    st.subheader("Subscriber and revenue signals")
    left, right = st.columns(2)
    with left:
        churn_chart = pd.DataFrame(
            {"Status": ["Active", "Churned"], "Subscribers": [active_count, churned_count]}
        )
        show_chart(
            px.pie(
                churn_chart, names="Status", values="Subscribers", hole=0.62,
                color_discrete_sequence=[PALETTE["teal"], PALETTE["coral"]],
            ),
            "overview-churn",
        )
        st.caption("Observed churn labels from the cleaned subscriber data.")
    with right:
        if population_scores is not None:
            risk_chart = population_scores["risk_band"].value_counts().reindex(
                ["High", "Medium", "Low"], fill_value=0
            ).rename_axis("Risk band").reset_index(name="Subscribers")
            show_chart(
                px.bar(
                    risk_chart, x="Risk band", y="Subscribers", color="Risk band",
                    color_discrete_map={"High": PALETTE["coral"], "Medium": PALETTE["gold"], "Low": PALETTE["teal"]},
                ),
                "overview-risk",
            )
            st.caption("Risk bands use the existing retention-copilot thresholds.")
        else:
            scores = sources.get("test_scores")
            if scores is None:
                st.info("Risk distribution needs the saved churn model or outputs/test_scores.csv.")
            else:
                test_risk = scores["churn_probability"].map(risk_band).value_counts().reindex(
                    ["High", "Medium", "Low"], fill_value=0
                ).rename_axis("Risk band").reset_index(name="Subscribers")
                show_chart(px.bar(test_risk, x="Risk band", y="Subscribers", color="Risk band", color_discrete_sequence=CHART_COLORS), "overview-test-risk")
                st.caption("Fallback view: generated held-out test scores only.")

    left, right = st.columns(2)
    with left:
        if monthly_revenue.empty:
            st.info("Recharge revenue chart is unavailable because clean recharge dates or amounts are missing.")
        else:
            show_chart(
                px.area(
                    monthly_revenue, x="month", y="revenue",
                    labels={"month": "Recharge month", "revenue": "Successful recharge revenue (INR)"},
                    markers=True,
                ),
                "overview-revenue",
            )
            st.caption("Monthly total of successful clean recharges.")
    with right:
        segments = sources.get("segments")
        if segments is None or "segment_name" not in segments:
            st.info("Customer segment distribution needs outputs/segments.csv.")
        else:
            segment_counts = segments["segment_name"].fillna("Unassigned").value_counts().rename_axis("Segment").reset_index(name="Subscribers")
            show_chart(
                px.bar(
                    segment_counts, x="Segment", y="Subscribers", color="Segment",
                    color_discrete_sequence=CHART_COLORS,
                ),
                "overview-segments",
            )

    st.subheader("Business insights")
    segment_file = sources.get("segments")
    if segment_file is not None and "subscriber_id" in segment_file:
        profile = build_segment_frame(subscribers, segment_file)
        if {"segment_name", "churned"}.issubset(profile.columns):
            profile["churned"] = pd.to_numeric(profile["churned"], errors="coerce")
            rates = profile.groupby("segment_name")["churned"].mean().dropna()
            if not rates.empty:
                st.info(f"Highest observed churn rate is in **{rates.idxmax()}** ({rates.max():.1%}).")
    if successful_revenue is not None and pd.notna(successful_revenue):
        st.info(f"Successful recharge revenue in the clean ledger totals **{format_inr(successful_revenue)}**.")
    st.caption("Revenue at risk is a model estimate, not realized financial loss.")


def render_churn(sources: dict[str, Any], population_scores: pd.DataFrame | None) -> None:
    st.header("Churn Prediction")
    report = sources.get("churn_report")
    test_scores = require_frame(
        sources, "test_scores", "Held-out churn test scores",
        ("subscriber_id", "churn_probability", "churned"),
    )
    if report:
        model_name = str(report.get("selected_model", "Unavailable")).replace("_", " ").title()
        threshold = report.get("selected_threshold")
        selected_metrics = report.get("threshold", {}).get(report.get("selected_model"), {})
        show_kpis(
            [
                ("Selected model", model_name, "Selected using validation cost"),
                ("Decision threshold", f"{threshold:.2f}" if isinstance(threshold, (float, int)) else "Unavailable", "Selected on validation data"),
                ("Test precision", format_percent(selected_metrics.get("precision")) if selected_metrics else "Unavailable", "Held-out test metrics"),
                ("Test recall", format_percent(selected_metrics.get("recall")) if selected_metrics else "Unavailable", "Held-out test metrics"),
            ]
        )
    if population_scores is None:
        st.warning("Showing saved held-out test results only; the fitted model or clean inputs needed for full-population scoring are unavailable.")
        predictions = test_scores.copy() if test_scores is not None else None
        if predictions is not None:
            predictions["risk_band"] = predictions["churn_probability"].map(risk_band)
    else:
        predictions = population_scores.copy()
        if report and isinstance(report.get("selected_threshold"), (float, int)):
            predictions["predicted_churn"] = (
                predictions["churn_probability"] >= float(report["selected_threshold"])
            ).astype(int)
    if predictions is None:
        st.info("No churn prediction outputs are available.")
        return

    left, right = st.columns(2)
    with left:
        show_chart(
            px.histogram(
                predictions, x="churn_probability", nbins=24,
                labels={"churn_probability": "Predicted churn probability", "count": "Subscribers"},
                color_discrete_sequence=[PALETTE["blue"]],
            ),
            "churn-probability",
        )
    with right:
        band_counts = predictions["risk_band"].value_counts().reindex(
            ["High", "Medium", "Low"], fill_value=0
        ).rename_axis("Risk band").reset_index(name="Subscribers")
        show_chart(
            px.bar(
                band_counts, x="Risk band", y="Subscribers", color="Risk band",
                color_discrete_map={"High": PALETTE["coral"], "Medium": PALETTE["gold"], "Low": PALETTE["teal"]},
            ),
            "churn-risk-bands",
        )
    st.caption("Risk bands follow the existing retention brief rules (High ≥ 0.40, Medium ≥ 0.20). The model's binary decision threshold is reported separately.")

    if test_scores is not None and report:
        raw_threshold = report.get("selected_threshold")
        if not isinstance(raw_threshold, (float, int)):
            st.warning("The saved churn report has no numeric selected threshold; test evaluation charts are unavailable.")
            raw_threshold = None
        y_true = pd.to_numeric(test_scores["churned"], errors="coerce")
        y_prob = pd.to_numeric(test_scores["churn_probability"], errors="coerce")
        valid = y_true.isin([0, 1]) & y_prob.notna()
        y_true = y_true.loc[valid].astype(int)
        y_prob = y_prob.loc[valid]
        if y_true.nunique() == 2 and raw_threshold is not None:
            threshold = float(raw_threshold)
            y_pred = (y_prob >= threshold).astype(int)
            matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
            left, right = st.columns(2)
            with left:
                st.subheader("Held-out test confusion matrix")
                show_chart(
                    go.Figure(
                        data=go.Heatmap(
                            z=matrix,
                            x=["Predicted active", "Predicted churn"],
                            y=["Actual active", "Actual churn"],
                            text=matrix,
                            texttemplate="%{text}",
                            colorscale=[[0, "#E7F4F4"], [1, PALETTE["teal"]]],
                        )
                    ),
                    "churn-confusion",
                )
            with right:
                st.subheader("Test ROC curve")
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                auc = roc_auc_score(y_true, y_prob)
                show_chart(
                    go.Figure(
                        [
                            go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC {auc:.3f})", line={"color": PALETTE["teal"], "width": 3}),
                            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash", "color": PALETTE["muted"]}),
                        ]
                    ).update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate"),
                    "churn-roc",
                )
            curve_left, curve_right = st.columns(2)
            with curve_left:
                st.subheader("Test precision-recall curve")
                precision, recall, _ = precision_recall_curve(y_true, y_prob)
                ap = average_precision_score(y_true, y_prob)
                show_chart(
                    go.Figure(
                        go.Scatter(x=recall, y=precision, mode="lines", name=f"Average precision {ap:.3f}", line={"color": PALETTE["blue"], "width": 3})
                    ).update_layout(xaxis_title="Recall", yaxis_title="Precision"),
                    "churn-pr",
                )
            with curve_right:
                selected = report.get("threshold", {}).get(report.get("selected_model"), {})
                if selected:
                    st.subheader("Reported selected-model metrics")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Metric": "Precision", "Value": pd.to_numeric(selected.get("precision"), errors="coerce")},
                                {"Metric": "Recall", "Value": pd.to_numeric(selected.get("recall"), errors="coerce")},
                                {"Metric": "F1", "Value": pd.to_numeric(selected.get("f1"), errors="coerce")},
                                {"Metric": "Validation cost (INR)", "Value": pd.to_numeric(selected.get("validation_cost"), errors="coerce")},
                                {"Metric": "Test cost (INR)", "Value": pd.to_numeric(selected.get("cost"), errors="coerce")},
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                    )

    st.subheader("Search and filter subscribers")
    search = st.text_input("Search subscriber ID", key="churn-search").strip().lower()
    bands = sorted(predictions["risk_band"].dropna().astype(str).unique().tolist())
    chosen_bands = st.multiselect("Risk band", bands, default=bands, key="churn-bands")
    filtered = predictions[predictions["risk_band"].isin(chosen_bands)].copy()
    if search:
        filtered = filtered[filtered["subscriber_id"].astype(str).str.lower().str.contains(search, na=False)]
    if "segment_name" not in filtered and sources.get("segments") is not None:
        filtered = filtered.merge(sources["segments"][["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
    st.dataframe(filtered, hide_index=True, width="stretch")
    add_download(filtered, "churn_predictions.csv")


def render_segmentation(sources: dict[str, Any]) -> None:
    st.header("Customer Segmentation")
    subscribers = require_frame(
        sources, "subscribers", "Clean subscriber data",
        ("subscriber_id", "tenure_months", "hours_watched_per_week", "monthly_recharge_inr"),
    )
    segments = require_frame(
        sources, "segments", "Generated subscriber segments",
        ("subscriber_id", "segment_id", "segment_name"),
    )
    if subscribers is None or segments is None:
        return
    profile = build_segment_frame(subscribers, segments)
    if profile["segment_name"].isna().all():
        st.warning("No subscriber records could be matched to the saved segment output.")
        return
    profile["tenure_months"] = pd.to_numeric(profile["tenure_months"], errors="coerce")
    profile["hours_watched_per_week"] = pd.to_numeric(profile["hours_watched_per_week"], errors="coerce")
    profile["monthly_recharge_inr"] = pd.to_numeric(profile["monthly_recharge_inr"], errors="coerce")
    profiles = (
        profile.groupby("segment_name", dropna=False)
        .agg(
            subscribers=("subscriber_id", "nunique"),
            average_monthly_recharge=("monthly_recharge_inr", "mean"),
            average_tenure=("tenure_months", "mean"),
            average_viewing_hours=("hours_watched_per_week", "mean"),
        )
        .reset_index()
        .rename(columns={"segment_name": "Segment"})
    )
    show_kpis(
        [
            ("Segments", f"{profiles['Segment'].notna().sum():,}", "Saved segment labels"),
            ("Subscribers assigned", f"{profile['segment_name'].notna().sum():,}", "Matched to outputs/segments.csv"),
            ("Average monthly recharge", format_inr(profile["monthly_recharge_inr"].mean(), 2), "Clean subscriber attribute"),
            ("Average tenure", f"{profile['tenure_months'].mean():.1f} months", "Clean subscriber attribute"),
        ]
    )
    selected_segment = st.selectbox("Inspect segment", ["All segments"] + sorted(profiles["Segment"].dropna().astype(str).tolist()))
    metric_columns = st.columns(4)
    with metric_columns[0]:
        show_chart(
            px.bar(profiles, x="Segment", y="subscribers", color="Segment", color_discrete_sequence=CHART_COLORS),
            "segment-size",
        )
    with metric_columns[1]:
        show_chart(px.bar(profiles, x="Segment", y="average_monthly_recharge", color="Segment", color_discrete_sequence=CHART_COLORS), "segment-recharge")
    with metric_columns[2]:
        show_chart(px.bar(profiles, x="Segment", y="average_tenure", color="Segment", color_discrete_sequence=CHART_COLORS), "segment-tenure")
    with metric_columns[3]:
        show_chart(px.bar(profiles, x="Segment", y="average_viewing_hours", color="Segment", color_discrete_sequence=CHART_COLORS), "segment-viewing")
    if selected_segment != "All segments":
        detail = profile[profile["segment_name"].astype(str).eq(selected_segment)].copy()
        st.subheader(f"{selected_segment}: customer records")
    else:
        detail = profile.copy()
        st.subheader("All customer records")
    st.dataframe(detail, hide_index=True, width="stretch")
    add_download(detail, "segment_customers.csv")


def render_revenue_risk(sources: dict[str, Any], population_scores: pd.DataFrame | None) -> None:
    st.header("Revenue at Risk")
    st.info(
        "Revenue at risk is an estimated one-cycle exposure (churn probability × predicted next recharge). "
        "It is not realized financial loss or a booked revenue forecast."
    )
    priority = require_frame(
        sources, "priority", "Generated retention priority output",
        ("subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr"),
    )
    total_estimate = (
        pd.to_numeric(population_scores["revenue_at_risk_inr"], errors="coerce").sum(min_count=1)
        if population_scores is not None
        else None
    )
    priority_total = (
        pd.to_numeric(priority["revenue_at_risk_inr"], errors="coerce").sum(min_count=1)
        if priority is not None
        else None
    )
    show_kpis(
        [
            ("All-subscriber estimated exposure", format_inr(total_estimate, 2), "Saved churn + spend models" if population_scores is not None else "Unavailable without both fitted models"),
            ("Generated priority cohort", f"{len(priority):,}" if priority is not None else "Unavailable", "Rows in outputs/retention_priority.csv"),
            ("Priority-cohort exposure", format_inr(priority_total, 2), "Sum of generated priority rows" if priority_total is not None else "Generated output unavailable"),
            ("Observed churners in priority cohort", f"{int(pd.to_numeric(priority['churned'], errors='coerce').eq(1).sum()):,}" if priority is not None and "churned" in priority else "Unavailable", "Retrospective test-label information"),
        ]
    )
    if priority is None:
        return
    ranking = priority.copy()
    ranking["revenue_at_risk_inr"] = pd.to_numeric(ranking["revenue_at_risk_inr"], errors="coerce")
    ranking = ranking.sort_values("revenue_at_risk_inr", ascending=False, na_position="last")
    rank_column = "priority_rank"
    ranking.insert(0, rank_column, range(1, len(ranking) + 1))
    chart_left, chart_right = st.columns(2)
    with chart_left:
        show_chart(
            px.bar(
                ranking.sort_values("revenue_at_risk_inr"),
                x="revenue_at_risk_inr",
                y="subscriber_id",
                orientation="h",
                color="churn_probability",
                color_continuous_scale=["#B8E3DE", PALETTE["teal"], PALETTE["navy"]],
                labels={"revenue_at_risk_inr": "Estimated exposure (INR)", "subscriber_id": "Subscriber"},
            ),
            "risk-ranking",
        )
    with chart_right:
        show_chart(
            px.scatter(
                ranking,
                x="churn_probability",
                y="predicted_next_recharge_inr",
                size="revenue_at_risk_inr",
                color="segment_name" if "segment_name" in ranking else None,
                hover_name="subscriber_id",
                labels={"churn_probability": "Churn probability", "predicted_next_recharge_inr": "Predicted next recharge (INR)"},
                color_discrete_sequence=CHART_COLORS,
            ),
            "risk-scatter",
        )
    st.subheader("Generated priority customers")
    st.caption("This persisted top-15 list is drawn from the held-out test cohort; its actual churn label is retrospective, not a forward-looking prediction.")
    st.dataframe(ranking, hide_index=True, width="stretch")
    add_download(ranking, "revenue_at_risk_priority.csv")


def build_ticket_frame(sources: dict[str, Any]) -> pd.DataFrame | None:
    tickets = require_frame(sources, "tickets", "Raw support tickets", ("ticket_id", "subscriber_id", "text"))
    classification = require_frame(
        sources, "ticket_classification", "Ticket classification output",
        ("ticket_id", "true_category", "zero_shot", "few_shot"),
    )
    extractions = require_records(sources, "extractions", "Ticket extraction output")
    if tickets is None or classification is None or extractions is None:
        return None
    extraction_rows = []
    for record in extractions:
        extracted = record.get("extracted")
        extracted = extracted if isinstance(extracted, dict) else {}
        extraction_rows.append(
            {
                "ticket_id": record.get("ticket_id"),
                "extraction_status": record.get("status"),
                "attempts": record.get("attempts"),
                "extracted_category": extracted.get("category"),
                "urgency": extracted.get("urgency"),
                "wants_refund": extracted.get("wants_refund"),
                "extracted_subscriber_id": extracted.get("subscriber_id"),
            }
        )
    frame = tickets.merge(classification, on="ticket_id", how="left", suffixes=("", "_classification"))
    frame = frame.merge(pd.DataFrame(extraction_rows), on="ticket_id", how="left")
    frame["category_filter"] = frame["extracted_category"].fillna("Manual review")
    return frame


def render_support(sources: dict[str, Any]) -> None:
    st.header("Support Ticket Intelligence")
    tickets = build_ticket_frame(sources)
    if tickets is None:
        return
    valid_extractions = tickets["extraction_status"].eq("valid")
    refund_count = tickets["wants_refund"].map(lambda value: value is True or value == 1).sum()
    manual_count = tickets["extraction_status"].eq("manual_review").sum()
    retry_count = pd.to_numeric(tickets["attempts"], errors="coerce").gt(1).sum()
    show_kpis(
        [
            ("Tickets processed", f"{len(tickets):,}", "Supplied raw ticket file"),
            ("Classified tickets", f"{int(tickets['few_shot'].notna().sum()):,}", "Generated few-shot classifications"),
            ("Validated extractions", f"{int(valid_extractions.sum()):,}", "Schema-validated JSON records"),
            ("Manual review", f"{int(manual_count):,}", "Not safely extracted"),
            ("Refund requests", f"{int(refund_count):,}", "Validated wants_refund = true"),
        ]
    )
    st.caption(
        f"{int(retry_count):,} extractions succeeded after a retry; "
        f"{int(valid_extractions.sum() - retry_count):,} validated on the first attempt."
    )
    category_counts = tickets["few_shot"].fillna("Unclassified").value_counts().rename_axis("Predicted category").reset_index(name="Tickets")
    urgency_values = pd.to_numeric(tickets["urgency"], errors="coerce")
    urgency_counts = urgency_values.value_counts().sort_index().rename_axis("Urgency").reset_index(name="Tickets")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        show_chart(px.bar(category_counts, x="Predicted category", y="Tickets", color="Predicted category", color_discrete_sequence=CHART_COLORS), "ticket-category")
    with chart_right:
        if urgency_counts.empty:
            st.info("No validated urgency values are available.")
        else:
            show_chart(px.bar(urgency_counts, x="Urgency", y="Tickets", color="Tickets", color_continuous_scale="Teal"), "ticket-urgency")

    st.subheader("Filter and inspect ticket records")
    left, right = st.columns(2)
    with left:
        categories = sorted(tickets["category_filter"].dropna().astype(str).unique().tolist())
        selected_categories = st.multiselect("Extracted category", categories, default=categories, key="ticket-categories")
    with right:
        urgency_filter = st.selectbox("Urgency", ["All", "1", "2", "3", "4", "5", "Not available"], key="ticket-urgency-filter")
    filtered = tickets[tickets["category_filter"].isin(selected_categories)].copy()
    if urgency_filter == "Not available":
        filtered = filtered[urgency_values.loc[filtered.index].isna()]
    elif urgency_filter != "All":
        filtered = filtered[urgency_values.loc[filtered.index].eq(int(urgency_filter))]
    display_columns = [
        "ticket_id", "subscriber_id", "text", "true_category", "zero_shot", "few_shot",
        "category_filter", "urgency", "wants_refund", "extraction_status", "attempts",
    ]
    st.dataframe(filtered[[column for column in display_columns if column in filtered]], hide_index=True, width="stretch")
    add_download(filtered, "support_ticket_intelligence.csv")


def render_rag(sources: dict[str, Any]) -> None:
    st.header("Policy RAG Intelligence")
    rag = require_frame(
        sources, "rag_eval", "Saved policy RAG evaluation",
        ("question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "top1_correct", "grounded_answer"),
    )
    if rag is None:
        return
    expected = rag["expected_file"].fillna("").astype(str).str.strip().ne("")
    answerable_count = int(expected.sum())
    unanswerable_count = int((~expected).sum())
    top1_correct = rag["top1_correct"].fillna(False).astype(bool)
    top3_hit = rag["hit_at_3"].fillna(False).astype(bool)
    top1_rate = float(top1_correct.loc[expected].mean()) if answerable_count else float("nan")
    top3_rate = float(top3_hit.loc[expected].mean()) if answerable_count else float("nan")
    execution = sources.get("execution_report") or {}
    rag_report = execution.get("rag", {}) if isinstance(execution, dict) else {}
    keyword_rate = rag_report.get("keyword_accuracy")
    refusal = "I don't have enough information to answer that."
    refusal_count = int(rag["grounded_answer"].fillna("").astype(str).str.strip().eq(refusal).sum())
    show_kpis(
        [
            ("Evaluation questions", f"{len(rag):,}", "Persisted outputs/rag_eval.csv"),
            ("Answerable questions", f"{answerable_count:,}", "Expected policy file is present"),
            ("Unanswerable questions", f"{unanswerable_count:,}", "No expected policy file"),
            ("Top-1 retrieval accuracy", f"{top1_rate:.1%}" if pd.notna(top1_rate) else "Unavailable", f"{int(top1_correct.loc[expected].sum())}/{answerable_count} answerable"),
            ("Top-3 retrieval accuracy", f"{top3_rate:.1%}" if pd.notna(top3_rate) else "Unavailable", f"{int(top3_hit.loc[expected].sum())}/{answerable_count} answerable"),
        ]
    )
    if keyword_rate is not None and answerable_count:
        comparison = pd.DataFrame(
            {
                "Method": ["Saved RAG top-1", "Saved RAG top-3", "Keyword baseline"],
                "Accuracy": [top1_rate, top3_rate, float(keyword_rate)],
            }
        )
        show_chart(
            px.bar(comparison, x="Method", y="Accuracy", color="Method", range_y=[0, 1], color_discrete_sequence=CHART_COLORS),
            "rag-baseline-comparison",
        )
    else:
        st.info("Keyword baseline comparison is unavailable because its execution-report metric is missing.")
    st.metric("Grounded answers returning the configured abstention", f"{refusal_count:,}")
    similarity = rag.copy()
    similarity["Question type"] = expected.map({True: "Answerable", False: "Unanswerable"})
    show_chart(
        px.scatter(
            similarity,
            x="top1_similarity",
            y="question",
            color="Question type",
            hover_data=["top1_source", "hit_at_3"],
            color_discrete_map={"Answerable": PALETTE["teal"], "Unanswerable": PALETTE["coral"]},
        ),
        "rag-similarity",
    )
    st.caption("The persisted evaluation contains top-1 source and similarity, but not retrieved chunk text. No fresh retrieval or live LLM call is performed by this dashboard.")
    display_columns = [
        "question", "expected_file", "top1_source", "top1_similarity", "hit_at_3",
        "top1_correct", "grounded_answer", "ungrounded_answer",
    ]
    st.dataframe(rag[[column for column in display_columns if column in rag]], hide_index=True, width="stretch")
    add_download(rag, "policy_rag_evaluation.csv")
    st.info("Policy answers in these artifacts were produced by the project's offline mock LLM; this page does not claim live LLM functionality.")


def render_action_center(sources: dict[str, Any]) -> None:
    st.header("Retention Action Center")
    priority = require_frame(
        sources, "priority", "Generated retention priority output",
        ("subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr"),
    )
    briefs = require_records(sources, "briefs", "Generated retention briefs")
    if priority is None or briefs is None:
        return
    brief_frame = pd.DataFrame(briefs)
    if "subscriber_id" not in brief_frame:
        st.error("Retention briefs do not contain the expected subscriber_id field.")
        return
    actions = priority.merge(brief_frame, on="subscriber_id", how="left", suffixes=("", "_brief"))
    if "risk_band" not in actions:
        st.warning("Risk bands are not present in the generated retention briefs.")
        return
    action_counts = actions["recommended_action"].fillna("Unavailable").value_counts().rename_axis("Policy-based action").reset_index(name="Customers")
    risk_counts = actions["risk_band"].fillna("Unavailable").value_counts().rename_axis("Risk band").reset_index(name="Customers")
    show_kpis(
        [
            ("Priority customers", f"{len(actions):,}", "Persisted test-cohort priority list"),
            ("High risk", f"{int(actions['risk_band'].eq('High').sum()):,}", "Risk band from generated brief"),
            ("Medium risk", f"{int(actions['risk_band'].eq('Medium').sum()):,}", "Risk band from generated brief"),
            ("Policy-linked briefs", f"{int(actions['policy_source'].notna().sum()):,}" if "policy_source" in actions else "Unavailable", "Existing generated brief output"),
        ]
    )
    chart_left, chart_right = st.columns(2)
    with chart_left:
        show_chart(px.bar(risk_counts, x="Risk band", y="Customers", color="Risk band", color_discrete_map={"High": PALETTE["coral"], "Medium": PALETTE["gold"], "Low": PALETTE["teal"]}), "action-risk-bands")
    with chart_right:
        show_chart(px.bar(action_counts, x="Customers", y="Policy-based action", orientation="h", color="Customers", color_continuous_scale="Teal"), "action-offers")

    st.subheader("Filter retention priorities")
    left, right = st.columns(2)
    with left:
        available_bands = sorted(actions["risk_band"].dropna().astype(str).unique().tolist())
        chosen_bands = st.multiselect("Risk band", available_bands, default=available_bands, key="action-bands")
    with right:
        available_actions = sorted(actions["recommended_action"].dropna().astype(str).unique().tolist())
        chosen_actions = st.multiselect("Recommended action", available_actions, default=available_actions, key="action-offers-filter")
    filtered = actions[
        actions["risk_band"].isin(chosen_bands)
        & actions["recommended_action"].isin(chosen_actions)
    ].copy()
    st.dataframe(filtered, hide_index=True, width="stretch")
    add_download(filtered, "retention_action_center.csv")

    policy_path = "data/policies/retention_offers_policy.txt"
    signature = _file_signature(policy_path)
    if signature is None:
        st.warning(f"Retention policy text is unavailable: {policy_path}")
    else:
        with st.expander("Existing retention-offer policy"):
            try:
                st.text(signature[0].read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError) as exc:
                st.error(f"Could not read the retention policy: {exc}")
    st.caption("Actions are shown verbatim from outputs/retention_briefs.jsonl. This is an offline, generated recommendation list, not a live LLM action.")


sources, source_errors = read_sources()
population_scores, population_score_error = get_population_scores(sources)

with st.sidebar:
    st.markdown("## Tata Play")
    st.caption("Retention Copilot · Business intelligence")
    page = st.selectbox(
        "Navigate",
        [
            "Executive Overview",
            "Churn Prediction",
            "Customer Segmentation",
            "Revenue at Risk",
            "Support Ticket Intelligence",
            "Policy RAG Intelligence",
            "Retention Action Center",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Offline capstone artifacts · Synthetic data")
    with st.expander("Data availability"):
        if source_errors:
            for path, message in source_errors.items():
                st.error(f"{path}: {message}")
        missing_files = []
        for path in [
            "data/clean/subscribers.csv",
            "data/clean/recharges.csv",
            "outputs/test_scores.csv",
            "outputs/segments.csv",
            "outputs/retention_priority.csv",
            "outputs/ticket_classification.csv",
            "outputs/ticket_extractions.jsonl",
            "outputs/rag_eval.csv",
            "outputs/retention_briefs.jsonl",
            "outputs/churn_report.json",
            "outputs/spend_report.json",
            "outputs/execution_report.json",
            "data/clean/plans.csv",
            "data/raw/tickets.csv",
        ]:
            if _file_signature(path) is None:
                missing_files.append(path)
        if missing_files:
            for missing_file in missing_files:
                st.warning(f"Missing: {missing_file}")
        elif not source_errors:
            st.success("Expected dashboard data files are present.")
        if population_score_error:
            st.warning(population_score_error)

st.markdown(
    """
    <div class="hero">
      <h1>Tata Play – Subscriber Retention Copilot</h1>
      <p>Customer Churn Analytics | Customer Segmentation | Revenue at Risk | AI Support Intelligence</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if population_score_error and page in {"Executive Overview", "Revenue at Risk"}:
    st.warning(population_score_error)

if page == "Executive Overview":
    render_overview(sources, population_scores)
elif page == "Churn Prediction":
    render_churn(sources, population_scores)
elif page == "Customer Segmentation":
    render_segmentation(sources)
elif page == "Revenue at Risk":
    render_revenue_risk(sources, population_scores)
elif page == "Support Ticket Intelligence":
    render_support(sources)
elif page == "Policy RAG Intelligence":
    render_rag(sources)
else:
    render_action_center(sources)

st.divider()
st.caption("Academic capstone decision-support project. Data is synthetic; model estimates are illustrative and require human review.")
