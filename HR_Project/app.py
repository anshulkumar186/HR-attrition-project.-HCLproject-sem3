"""HR Attrition and Performance dashboard.  Run with:  streamlit run app.py"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
PRIORITY = "Priority: retain now"

st.set_page_config(page_title="HR Attrition Dashboard", layout="wide")


@st.cache_data
def load_data():
    data = pd.read_csv(ROOT / "data" / "scored_employees.csv")
    data["left"] = data["attrition"].eq("Yes")
    results = json.loads((ROOT / "models" / "results.json").read_text())
    return data, results


@st.cache_resource
def load_models():
    return (joblib.load(ROOT / "models" / "attrition_classifier.pkl"),
            joblib.load(ROOT / "models" / "performance_regressor.pkl"))


def style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      font=dict(color="#191919"), legend=dict(orientation="h", y=1.03, yanchor="bottom", x=1, xanchor="right", title=None), bargap=0.4)
    fig.update_xaxes(gridcolor="#e7e7e7", zeroline=False)
    fig.update_yaxes(gridcolor="#e7e7e7", zeroline=False)
    return fig


def assign_segments(data, risk_cut, perf_cut):
    risky, strong = data.attrition_risk >= risk_cut, data.predicted_performance >= perf_cut
    return np.select([risky & strong, risky & ~strong, ~risky & strong],
                     [PRIORITY, "At risk, lower potential", "High potential, stable"], "Stable")


def encode_employee(values, data, features):
    """Turn form values into one row with the same columns the models were trained on."""
    numeric = [c for c in features if c in data.columns]
    row = pd.Series(0.0, index=features)
    row[numeric] = data[numeric].median()
    for name, value in values.items():
        if name in row.index:
            row[name] = value
        elif f"{name}_{value}" in row.index:      # one-hot column; the first level has no column of its own
            row[f"{name}_{value}"] = 1
    row["role_stagnation_ratio"] = row["years_in_current_role"] / (row["years_at_company"] + 1)
    row["overtime_strain"] = (6 - row["work_life_balance"]) if values["overtime"] == "Yes" else 0
    edges = data["years_at_company"].quantile([.25, .5, .75]).to_numpy()
    band = ["Low", "Medium", "High", "Very High"][int(np.searchsorted(edges, row["years_at_company"]))]
    if f"tenure_band_{band}" in row.index:
        row[f"tenure_band_{band}"] = 1
    return row.to_frame().T[features]


df, results = load_data()
st.title("Employee attrition and performance")
st.caption("Who is likely to leave, who is likely to perform well, and who to retain first. "
           "Risk and performance values are predictions made for employees the model had not seen in training.")

f1, f2, f3 = st.columns(3)
departments = f1.multiselect("Department", sorted(df.department.unique()), placeholder="All departments")
roles = f2.multiselect("Job role", sorted(df.job_role.unique()), placeholder="All job roles")
overtime = f3.selectbox("Overtime", ["All", "Yes", "No"])
view = df
if departments:
    view = view[view.department.isin(departments)]
if roles:
    view = view[view.job_role.isin(roles)]
if overtime != "All":
    view = view[view.overtime == overtime]
if view.empty:
    st.warning("No employees match these filters. Remove one to continue.")
    st.stop()

overview, retain, drivers, models_tab, predict = st.tabs(["Overview", "Who to retain", "What drives it", "Model results", "Try an employee"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Employees", f"{len(view):,}")
    b.metric("Attrition rate", f"{view.left.mean():.1%}")
    c.metric("Median monthly income", f"{view.monthly_income.median():,.0f}")
    d.metric("Average performance score", f"{view.performance_score_next_year.mean():.1f}")
    left, right = st.columns(2)
    by_dep = view.groupby("department").agg(rate=("left", "mean"), employees=("left", "size")).reset_index().sort_values("rate")
    fig = px.bar(by_dep, x="rate", y="department", orientation="h", title="Attrition rate by department", hover_data={"employees": True, "rate": ":.1%"},
                 labels={"rate": "Attrition rate", "department": "", "employees": "Employees"}, color_discrete_sequence=[BLUE])
    left.plotly_chart(style(fig).update_xaxes(tickformat=".0%"), width="stretch")
    fig = px.histogram(view, x="performance_score_next_year", nbins=30, title="Next year's performance score",
                       labels={"performance_score_next_year": "Score"}, color_discrete_sequence=[BLUE])
    right.plotly_chart(style(fig).update_layout(bargap=0.05, yaxis_title="Employees"), width="stretch")

with retain:
    s1, s2 = st.columns(2)
    risk_cut = s1.slider("Flag as at risk from", 0.10, 0.90, float(results["risk_cut"]), 0.05, help="A lower value finds more leavers but raises more false alarms.")
    perf_cut = s2.slider("Count as high potential from (predicted score)", 60.0, 95.0, round(float(results["perf_cut"]), 1), 0.5)
    view = view.assign(segment=assign_segments(view, risk_cut, perf_cut))
    group = view[view.segment == PRIORITY]
    current = group[~group.left].sort_values("attrition_risk", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Priority employees still here", f"{len(current):,}")
    b.metric("Priority group that actually left", f"{group.left.mean():.0%}" if len(group) else "n/a", help="A check on the targeting. Compare with the overall attrition rate.")
    c.metric("Overall attrition rate", f"{view.left.mean():.0%}")
    fig = go.Figure()
    for name, part, colour in (("All other employees", view[view.segment != PRIORITY], GREY), (PRIORITY, group, ORANGE)):
        fig.add_scatter(x=part.attrition_risk, y=part.predicted_performance, mode="markers", name=name, marker=dict(color=colour, size=7, opacity=.35 if colour == GREY else .8),
                        customdata=part[["employee_id", "department", "job_role"]],
                        hovertemplate="%{customdata[0]}<br>%{customdata[1]}, %{customdata[2]}<br>Risk %{x:.0%}<br>Performance %{y:.1f}<extra></extra>")
    fig.add_vline(x=risk_cut, line_color="#666666", line_width=1)
    fig.add_hline(y=perf_cut, line_color="#666666", line_width=1)
    fig.update_layout(title="Risk of leaving and predicted performance", xaxis_title="Predicted risk of leaving", yaxis_title="Predicted performance")
    st.plotly_chart(style(fig, 430).update_xaxes(tickformat=".0%"), width="stretch")
    st.subheader("Priority list")
    columns = {"employee_id": "Employee", "department": "Department", "job_role": "Job role", "monthly_income": "Monthly income",
               "job_satisfaction": "Job satisfaction", "attrition_risk": "Risk of leaving", "predicted_performance": "Predicted performance"}
    table = current[list(columns)].rename(columns=columns)
    if table.empty:
        st.info("Nobody matches. Lower one of the sliders to widen the list.")
    else:
        st.dataframe(table.style.format({"Monthly income": "{:,.0f}", "Job satisfaction": "{:.0f}", "Risk of leaving": "{:.0%}", "Predicted performance": "{:.1f}"}), hide_index=True, width="stretch")
        st.download_button("Download priority list", table.to_csv(index=False), "priority_employees.csv", "text/csv")

with drivers:
    left, right = st.columns(2)
    bands = pd.cut(view.monthly_income, [0, 30000, 45000, 60000, 75000, np.inf], labels=["Under 30k", "30-45k", "45-60k", "60-75k", "Over 75k"])
    by_band = view.groupby(bands, observed=True).agg(rate=("left", "mean"), employees=("left", "size")).reset_index()
    fig = px.bar(by_band, x="monthly_income", y="rate", title="Attrition rate by monthly income", text_auto=".0%", hover_data={"employees": True},
                 labels={"monthly_income": "Monthly income", "rate": "Attrition rate", "employees": "Employees"}, color_discrete_sequence=[BLUE])
    left.plotly_chart(style(fig).update_yaxes(tickformat=".0%").update_traces(textposition="outside", cliponaxis=False), width="stretch")
    by_sat = view.groupby("job_satisfaction").agg(score=("performance_score_next_year", "mean"), employees=("left", "size")).reset_index()
    fig = px.line(by_sat, x="job_satisfaction", y="score", markers=True, title="Average performance by job satisfaction", hover_data={"employees": True},
                  labels={"job_satisfaction": "Job satisfaction (1-5)", "score": "Average performance score", "employees": "Employees"}, color_discrete_sequence=[BLUE])
    right.plotly_chart(style(fig).update_xaxes(dtick=1), width="stretch")
    st.info(f"Income dominates the attrition model. Without it, ROC-AUC falls to {results['no_income_auc']:.2f}, close to guessing (0.50). "
            "This is a pattern in the data, not proof that raising pay would stop someone leaving.")

with models_tab:
    best, reg = results["classification"]["Tuned Random Forest"], results["regression"]["Linear Regression"]
    checks = pd.DataFrame([["Attrition", "Accuracy", "at least 0.83", best["Accuracy"], best["Accuracy"] >= .83], ["Attrition", "ROC-AUC", "at least 0.78", best["ROC-AUC"], best["ROC-AUC"] >= .78],
                           ["Attrition", "Recall", "at least 0.60", best["Recall"], best["Recall"] >= .60], ["Performance", "R²", "at least 0.68", reg["R2"], reg["R2"] >= .68],
                           ["Performance", "RMSE", "at most 10.5", reg["RMSE"], reg["RMSE"] <= 10.5]], columns=["Model", "Measure", "Target", "Result", "Status"])
    checks["Status"] = checks["Status"].map({True: "✓ Met", False: "✗ Missed"})
    st.subheader("Results against the project targets")
    st.dataframe(checks.style.format({"Result": "{:.3f}"}), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.subheader("Attrition models")
    left.dataframe(pd.DataFrame(results["classification"]).T.sort_values("F1", ascending=False).style.format("{:.3f}"), width="stretch")
    right.subheader("Performance models")
    right.dataframe(pd.DataFrame(results["regression"]).T.sort_values("R2", ascending=False).rename(columns={"R2": "R²"}).style.format("{:.3f}"), width="stretch")
    st.caption(f"The RMSE target is easy: predicting the average score for everyone already gives {results['baseline_rmse']:.2f}.")

with predict:
    st.write("Enter an employee's details to see both predictions. Fields not shown use the typical value in the data.")
    with st.form("employee"):
        a, b, c = st.columns(3)
        values = {"monthly_income": a.number_input("Monthly income", 12000, 144000, 45000, 1000),
                  "years_at_company": a.number_input("Years at company", 0.0, 32.0, 3.0, 0.5),
                  "years_in_current_role": a.number_input("Years in current role", 0.0, 30.0, 1.5, 0.5),
                  "job_satisfaction": b.slider("Job satisfaction", 1, 5, 3), "environment_satisfaction": b.slider("Environment satisfaction", 1, 5, 3),
                  "work_life_balance": b.slider("Work-life balance", 1, 5, 3), "training_hours_last_year": c.number_input("Training hours last year", 0, 107, 35),
                  "overtime": c.selectbox("Overtime", ["No", "Yes"]), "department": c.selectbox("Department", sorted(df.department.unique()), key="form_department")}
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        if values["years_in_current_role"] > values["years_at_company"]:
            st.error("Years in current role cannot be more than years at company.")
        else:
            classifier, regressor = load_models()
            row = encode_employee(values, df, results["features"])
            risk, score = float(classifier.predict_proba(row)[0, 1]), float(np.clip(regressor.predict(row)[0], 0, 100))
            a, b, c = st.columns(3)
            a.metric("Risk of leaving", f"{risk:.0%}")
            b.metric("Predicted performance", f"{score:.1f}")
            c.metric("Group", assign_segments(pd.DataFrame({"attrition_risk": [risk], "predicted_performance": [score]}), results["risk_cut"], results["perf_cut"])[0])
            st.caption("Use this to start a conversation, not to make a decision about one person.")
