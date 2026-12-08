"""MLOps Observatory: Registry, Champion-Challenger governance & uncertainty diagnostics."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components import section_heading, status_panel, subsection
from src.models.champion_challenger import (
    ApprovalRequiredError,
    RETRAINING_REPORT_DIR,
    evaluate_candidate_against_champion,
    get_champion_challenger_overview,
    promote_challenger_to_champion,
    reject_challenger_candidate,
    summarize_metric_comparison,
    train_and_evaluate_challenger,
)
from src.models.uncertainty import CALIBRATION_FILENAME, EVALUATION_DIR, UNCERTAINTY_DIR

NAVY = "#101820"
SLATE = "#1C2935"
TEAL = "#087B66"
AMBER = "#F2B84B"
PAPER = "#F4F6F8"
GRID = "#D6DEE2"


def _style_figure(figure: go.Figure, *, height: int = 340) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=18, r=18, t=38, b=24),
        paper_bgcolor=PAPER,
        plot_bgcolor="#FFFFFF",
        font=dict(family="Aptos, Segoe UI, sans-serif", color=SLATE, size=12),
        title_font=dict(color=NAVY, size=15),
        legend=dict(font=dict(color=SLATE), bgcolor="rgba(255,255,255,0.86)"),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    figure.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    return figure


def _load_uncertainty_calibration(uncertainty_dir: Path | None = None) -> dict[str, Any] | None:
    target = (Path(uncertainty_dir) if uncertainty_dir else UNCERTAINTY_DIR) / CALIBRATION_FILENAME
    if not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _comparison_label(report: dict[str, Any]) -> str:
    label = report.get("challenger_label") or report.get("challenger_version") or "Challenger"
    stamp = str(report.get("monitoring_timestamp", ""))[:19].replace("T", " ")
    decision = report.get("decision", "UNKNOWN")
    promo = report.get("promotion_status", "PENDING")
    return f"{label} · {stamp} UTC · {decision} ({promo})"


def render_model_observatory(
    st,
    *,
    model_summary: dict[str, Any],
    evaluation: dict[str, Any],
    uncertainty_dir: Path | None = None,
    report_dir: Path | None = None,
    governance_dir: Path | None = None,
    tracking_uri: str | None = None,
) -> None:
    """Render MLOps Observatory with Champion-Challenger governance and CQR diagnostics."""
    section_heading(
        st,
        "MODEL / GOVERNANCE",
        "MLOps Observatory",
        "MLflow Registry oversight, Champion–Challenger validation comparisons, explicit human promotion controls, and uncertainty calibration.",
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        subsection(st, "Active Champion", "Production serving version resolved via MLflow Registry.")
        if model_summary.get("available"):
            champ_ver = model_summary.get("champion_version") or model_summary.get("version")
            ver_count = model_summary.get("version_count", 1)
            status_panel(
                st,
                model_summary["name"],
                f"Champion v{champ_ver} · {model_summary['status']}",
                f"Run {model_summary['run_id']} · {ver_count} registered version(s)",
            )
            if model_summary.get("source_training_run_id"):
                st.caption(f"Source training run · {model_summary['source_training_run_id']}")
            if model_summary.get("model_source_uri"):
                st.caption(f"Registered model source · {model_summary['model_source_uri']}")
            with st.expander("Version loading and artifact URIs"):
                st.code(model_summary.get("registered_model_uri", "Unavailable"), language=None)
                st.caption(f"Registration run artifacts · {model_summary.get('run_artifact_uri', 'Unavailable')}")
        else:
            status_panel(
                st,
                "MLflow Registry",
                "Metadata unavailable",
                str(model_summary.get("detail", model_summary.get("status"))),
                tone="warning",
            )
    with right:
        subsection(st, "Archived 2022 final holdout (v1)", "Untouched test benchmark; never read during retraining or calibration.")
        if evaluation.get("available"):
            metrics = evaluation["metrics"]
            st.markdown(
                f'<div class="cc-panel"><div class="cc-meta">{escape(str(evaluation["period"]))} · {evaluation["rows"]:,} rows</div>'
                f'<div style="display:flex;gap:2rem;margin-top:.8rem">'
                f'<div><div class="cc-section-label">MAE</div><div class="cc-value">{metrics["mae"]:.4f}</div></div>'
                f'<div><div class="cc-section-label">RMSE</div><div class="cc-value">{metrics["rmse"]:.4f}</div></div>'
                f'<div><div class="cc-section-label">WAPE</div><div class="cc-value">{metrics["wape_percent"]:.2f}%</div></div></div></div>',
                unsafe_allow_html=True,
            )
            st.caption("Archived untouched holdout record only.")
        else:
            st.info("Archived 2022 evaluation report is not available.")

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)

    validation_path = EVALUATION_DIR / "lightgbm_validation_2021.json"
    if validation_path.is_file():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        validation_metrics = validation.get("metrics", {}).get("overall", {})
        subsection(st, "Validation & holdout comparison", "Validation uses 2021; the final 2022 holdout remains untouched and archived.")
        comparison_rows = []
        for period_label, metrics in (("2021 validation", validation_metrics),
                                      ("2022 final holdout", json.loads((EVALUATION_DIR / "lightgbm_final_test_2022.json").read_text(encoding="utf-8")).get("overall", {}))):
            for model_label, values in metrics.items():
                comparison_rows.append({"Period": period_label, "Model": model_label.replace("_", " "),
                    "MAE": values.get("mae"), "RMSE": values.get("rmse"), "WAPE (%)": values.get("wape_percent")})
        if comparison_rows:
            st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, use_container_width=True)
        st.caption("MAE is average absolute error; RMSE penalizes larger errors more; WAPE is absolute error divided by total actual pickups.")

    overview = get_champion_challenger_overview(
        tracking_uri=tracking_uri,
        report_dir=report_dir,
        governance_dir=governance_dir,
    )
    tab_cc, tab_cqr, tab_audit = st.tabs([
        "Champion–Challenger Management",
        "Uncertainty Calibration",
        "Registry & Governance Log",
    ])

    with tab_cc:
        _render_champion_challenger_tab(
            st,
            overview=overview,
            report_dir=report_dir,
            governance_dir=governance_dir,
            tracking_uri=tracking_uri,
        )

    with tab_cqr:
        _render_uncertainty_tab(st, uncertainty_dir=uncertainty_dir)

    with tab_audit:
        _render_audit_tab(st, overview=overview)


def _render_champion_challenger_tab(
    st,
    *,
    overview: dict[str, Any],
    report_dir: Path | None,
    governance_dir: Path | None,
    tracking_uri: str | None,
) -> None:
    st.markdown(
        '<div class="cc-note"><strong>Promotion safeguard active</strong><br>'
        'Champion and Challenger are always scored on the exact same 2021 chronological validation rows '
        '(2022 test data is never accessed). A Challenger never replaces the Champion automatically—explicit '
        'human review, reviewer identity, and rationale are required.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.85rem'></div>", unsafe_allow_html=True)

    with st.expander("Train or compare a Challenger model on 2021 validation", expanded=False):
        col_a, col_b = st.columns([1.2, 0.8], gap="large")
        with col_a:
            subsection(st, "Train new LightGBM Challenger", "Fits on 2019–2020 (stride 3 days) and evaluates vs Champion on full 2021.")
            p1, p2, p3, p4 = st.columns(4)
            num_leaves = p1.number_input("num_leaves", min_value=8, max_value=128, value=47, step=1, key="cc_num_leaves")
            learning_rate = p2.number_input("learning_rate", min_value=0.01, max_value=0.20, value=0.04, step=0.01, format="%.2f", key="cc_lr")
            min_data = p3.number_input("min_data_in_leaf", min_value=20, max_value=500, value=80, step=10, key="cc_min_leaf")
            feat_frac = p4.number_input("feature_fraction", min_value=0.5, max_value=1.0, value=0.9, step=0.05, format="%.2f", key="cc_feat_frac")
            label_input = st.text_input(
                "Challenger label",
                value=f"LightGBM Challenger (leaves={int(num_leaves)}, lr={learning_rate:.2f})",
                key="cc_label",
            )
            if st.button("Train & Evaluate Challenger", key="cc_train_btn"):
                with st.spinner("Training Challenger on 2019–2020 and scoring both models on 2021 validation…"):
                    try:
                        created = train_and_evaluate_challenger(
                            num_leaves=int(num_leaves),
                            learning_rate=float(learning_rate),
                            min_data_in_leaf=int(min_data),
                            feature_fraction=float(feat_frac),
                            challenger_label=label_input.strip() or None,
                            report_dir=report_dir,
                            governance_dir=governance_dir,
                            tracking_uri=tracking_uri,
                        )
                        st.session_state["cc_flash"] = (
                            "success",
                            f"Completed 2021 validation evaluation ({created['decision']}). Champion remains unchanged.",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Challenger evaluation failed: {type(exc).__name__}: {exc}")
        with col_b:
            subsection(st, "Compare registered MLflow version", "Re-score an existing registered version against active Champion.")
            versions = [v["version"] for v in overview.get("versions", [])]
            if len(versions) >= 1:
                selected_ver = st.selectbox("Registered version", options=versions, key="cc_compare_ver")
                if st.button("Evaluate Registered Version vs Champion", key="cc_eval_ver_btn"):
                    with st.spinner(f"Evaluating version {selected_ver} against Champion v{overview['champion_version']} on 2021…"):
                        try:
                            created = evaluate_candidate_against_champion(
                                challenger_version=str(selected_ver),
                                challenger_label=f"Registered Version v{selected_ver}",
                                report_dir=report_dir,
                                governance_dir=governance_dir,
                                tracking_uri=tracking_uri,
                            )
                            st.session_state["cc_flash"] = (
                                "success",
                                f"Compared v{selected_ver} vs Champion v{overview['champion_version']} ({created['decision']}).",
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Comparison failed: {type(exc).__name__}: {exc}")
            else:
                st.info("No registered model versions found.")

    if "cc_flash" in st.session_state:
        kind, msg = st.session_state.pop("cc_flash")
        if kind == "success":
            st.success(msg)
        else:
            st.warning(msg)

    reports = overview.get("comparison_reports") or []
    if not reports:
        st.info("No Champion–Challenger evaluation reports found yet. Use the panel above to train and evaluate a Challenger.")
        return

    report_options = list(range(len(reports)))
    selected_idx = st.selectbox(
        "Select Champion–Challenger evaluation report",
        options=report_options,
        format_func=lambda i: _comparison_label(reports[i]),
        key="cc_selected_report",
    )
    report = reports[selected_idx]
    champ_metrics = report.get("incumbent_metrics") or {}
    chal_metrics = report.get("candidate_metrics") or {}
    breakdown = report.get("metric_breakdown") or summarize_metric_comparison(chal_metrics, champ_metrics)
    comparison = report.get("comparison") or {}
    gate_passed = bool(comparison.get("accepted"))
    promo_status = report.get("promotion_status") or ("PENDING_APPROVAL" if gate_passed else "BLOCKED_FAILED_GATE")

    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.metric("Champion version", f"v{report.get('champion_version', overview['champion_version'])}")
    c2.metric("Validation rows (2021)", f"{int(report.get('validation_rows', champ_metrics.get('n', 0))):,}")
    c3.metric("Gate / promotion status", f"{report.get('decision', 'UNKNOWN')} · {promo_status}")

    comp_df = pd.DataFrame([
        {
            "Metric": row["metric"],
            "Champion": round(row["champion"], 4) if row["champion"] is not None else None,
            "Challenger": round(row["challenger"], 4) if row["challenger"] is not None else None,
            "Absolute Delta": round(row["absolute_delta"], 4) if row["absolute_delta"] is not None else None,
            "Relative Change (%)": f"{row['relative_change_pct']:+.2f}%" if row["relative_change_pct"] is not None else "n/a",
            "Outcome": row["status"],
        }
        for row in breakdown
    ])
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    for reason in report.get("decision_reasons") or []:
        st.caption(f"Gate rule: {reason}")

    chart_col1, chart_col2 = st.columns([0.95, 1.05], gap="large")
    with chart_col1:
        fig_bar = go.Figure()
        metrics_x = [row["metric"] for row in breakdown]
        fig_bar.add_trace(go.Bar(
            name=f"Champion v{report.get('champion_version', '1')}",
            x=metrics_x,
            y=[row["champion"] for row in breakdown],
            marker_color=NAVY,
        ))
        fig_bar.add_trace(go.Bar(
            name=report.get("challenger_label") or "Challenger",
            x=metrics_x,
            y=[row["challenger"] for row in breakdown],
            marker_color=TEAL if gate_passed else AMBER,
        ))
        fig_bar.update_layout(barmode="group", title="Overall 2021 validation metrics (lower is better)", yaxis_title="Value")
        st.plotly_chart(_style_figure(fig_bar, height=320), use_container_width=True, config={"displayModeBar": False})

    with chart_col2:
        horizon_rows = report.get("by_horizon_comparison") or []
        if horizon_rows:
            hdf = pd.DataFrame(horizon_rows)
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(
                x=hdf["horizon"], y=hdf["champion_mae"], mode="lines+markers",
                name="Champion MAE", line=dict(color=NAVY, width=2.5),
            ))
            fig_h.add_trace(go.Scatter(
                x=hdf["horizon"], y=hdf["challenger_mae"], mode="lines+markers",
                name="Challenger MAE", line=dict(color=TEAL if gate_passed else AMBER, width=2.5, dash="dot"),
            ))
            fig_h.update_layout(title="2021 Validation MAE by forecast horizon (1–24h)", xaxis_title="Horizon (hour)", yaxis_title="MAE")
            st.plotly_chart(_style_figure(fig_h, height=320), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Per-horizon comparison details are not stored in this report.")

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Human approval & promotion decision", "Explicit reviewer sign-off is mandatory before updating the Champion alias in MLflow.")

    if promo_status == "PROMOTED":
        reg = report.get("registration") or {}
        st.success(
            f"Promoted to Champion v{reg.get('version')} by {reg.get('promoted_by')} at {reg.get('promoted_at')}."
        )
    elif promo_status == "REJECTED_BY_REVIEWER":
        st.warning(
            f"Formally rejected by {report.get('rejected_by')}: {report.get('rejection_rationale')}"
        )
    else:
        r_col1, r_col2 = st.columns([1, 1.4], gap="large")
        reviewer = r_col1.text_input("Reviewer name / ID", value="", placeholder="e.g. ml-lead@cabcast", key=f"cc_reviewer_{selected_idx}")
        rationale = r_col2.text_input(
            "Decision rationale",
            value="",
            placeholder="Summarize validation comparison review and deployment decision",
            key=f"cc_rationale_{selected_idx}",
        )
        confirm_check = st.checkbox(
            "I confirm I have reviewed the 2021 validation MAE/RMSE/WAPE comparison and approve promoting this Challenger to Champion.",
            value=False,
            disabled=not gate_passed,
            key=f"cc_confirm_{selected_idx}",
        )
        btn_col1, btn_col2, _ = st.columns([1, 1, 2])
        can_promote = gate_passed and confirm_check and bool(reviewer.strip()) and bool(rationale.strip())
        if btn_col1.button(
            "Approve & Promote to Champion",
            type="primary",
            disabled=not can_promote,
            key=f"cc_promote_btn_{selected_idx}",
        ):
            try:
                decision = promote_challenger_to_champion(
                    report_path=Path(report["report_path"]),
                    approved=True,
                    reviewer=reviewer,
                    rationale=rationale,
                    governance_dir=governance_dir,
                    tracking_uri=tracking_uri,
                )
                st.session_state["cc_flash"] = (
                    "success",
                    f"Promoted Challenger to Champion v{decision['new_champion_version']} (previous Champion v{decision['previous_champion_version']} preserved).",
                )
                st.rerun()
            except ApprovalRequiredError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Promotion failed: {type(exc).__name__}: {exc}")

        can_reject = bool(reviewer.strip()) and bool(rationale.strip())
        if btn_col2.button(
            "Record Rejection",
            disabled=not can_reject,
            key=f"cc_reject_btn_{selected_idx}",
        ):
            try:
                reject_challenger_candidate(
                    report_path=Path(report["report_path"]),
                    reviewer=reviewer,
                    rationale=rationale,
                    governance_dir=governance_dir,
                    tracking_uri=tracking_uri,
                )
                st.session_state["cc_flash"] = (
                    "warning",
                    "Challenger rejection recorded in governance log. Champion remains unchanged.",
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to record rejection: {type(exc).__name__}: {exc}")

        if not gate_passed:
            st.caption("Promotion is disabled because this Challenger did not pass the non-inferiority & improvement validation gate.")


def _render_uncertainty_tab(st, *, uncertainty_dir: Path | None) -> None:
    cal = _load_uncertainty_calibration(uncertainty_dir)
    if cal is None:
        st.info("Uncertainty calibration artifact (`conformal_calibration.json`) was not found.")
        return

    proto = cal.get("protocol") or {}
    eval_q4 = cal.get("evaluation_2021_q4") or {}
    uncal = eval_q4.get("uncalibrated_quantile") or {}
    cqr = eval_q4.get("calibrated_cqr") or {}
    serving = eval_q4.get("serving_interval") or {}

    st.markdown(
        f'<div class="cc-teal-rule"><strong>{escape(str(cal.get("method", "CQR")))}</strong><br>'
        f'Train: {proto.get("train_years")} · Early stop: {proto.get("early_stopping_period")} · '
        f'Calibration: {proto.get("calibration_period")} ({int(cal.get("calibration_rows", 0)):,} rows) · '
        f'Evaluation: {proto.get("evaluation_period")} · '
        f'2022 final test accessed during calibration: <strong>{proto.get("final_test_accessed")}</strong></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)

    summary_rows = [
        {"Variant": "Uncalibrated Quantile (P10–P90)", **uncal},
        {"Variant": "Mondrian CQR (calibrated)", **cqr},
        {"Variant": "Serving Interval (point-bracketed CQR)", **serving},
    ]
    summary_df = pd.DataFrame([
        {
            "Interval Variant": r["Variant"],
            "Evaluated Rows": f"{int(r.get('n', 0)):,}",
            "Nominal Target": f"{float(r.get('nominal_coverage', 0.8)):.1%}",
            "Empirical Coverage": f"{float(r.get('empirical_coverage', 0.0)):.2%}",
            "Mean Width": round(float(r.get("mean_width", 0.0)), 3),
            "Median Width": round(float(r.get("median_width", 0.0)), 3),
            "Winkler Score": round(float(r.get("mean_winkler_score", 0.0)), 3),
        }
        for r in summary_rows if r.get("n")
    ])
    st.dataframe(summary_df, hide_index=True, use_container_width=True)

    tiers = eval_q4.get("by_demand_tier") or []
    if tiers:
        subsection(st, "Coverage & width by demand tier (2021 Q4)", "Mondrian CQR calibrates adjustment factors separately across Low, Moderate, and High demand regimes.")
        tier_df = pd.DataFrame([
            {
                "Demand Tier": t["tier"],
                "Rows": f"{int(t['n']):,}",
                "Empirical Coverage": f"{float(t['empirical_coverage']):.2%}",
                "Coverage Gap": f"{float(t['coverage_error']):+.2%}",
                "Mean Width": round(float(t["mean_width"]), 2),
                "Median Width": round(float(t["median_width"]), 2),
                "Winkler Score": round(float(t["mean_winkler_score"]), 2),
            }
            for t in tiers if t.get("n")
        ])
        st.dataframe(tier_df, hide_index=True, use_container_width=True)

    by_h = eval_q4.get("by_horizon") or []
    if by_h:
        hdf = pd.DataFrame([
            {
                "horizon": row["horizon"],
                "coverage_pct": float(row["serving_interval"]["empirical_coverage"]) * 100.0,
                "mean_width": float(row["serving_interval"]["mean_width"]),
            }
            for row in by_h
        ])
        col1, col2 = st.columns(2, gap="large")
        with col1:
            fig_cov = go.Figure()
            fig_cov.add_trace(go.Scatter(
                x=hdf["horizon"], y=hdf["coverage_pct"], mode="lines+markers",
                name="Empirical coverage (%)", line=dict(color=TEAL, width=2.5),
            ))
            fig_cov.add_hline(y=float(cal.get("confidence_level", 0.8)) * 100.0, line_dash="dash", line_color=NAVY, annotation_text="80% nominal target")
            fig_cov.update_layout(title="2021 Q4 Coverage by Horizon", xaxis_title="Horizon (hour)", yaxis_title="Coverage (%)")
            st.plotly_chart(_style_figure(fig_cov, height=300), use_container_width=True, config={"displayModeBar": False})
        with col2:
            fig_w = go.Figure()
            fig_w.add_trace(go.Bar(
                x=hdf["horizon"], y=hdf["mean_width"], name="Mean width", marker_color=AMBER,
            ))
            fig_w.update_layout(title="2021 Q4 Mean Interval Width by Horizon", xaxis_title="Horizon (hour)", yaxis_title="Pickups")
            st.plotly_chart(_style_figure(fig_w, height=300), use_container_width=True, config={"displayModeBar": False})

    test_2022_path = EVALUATION_DIR / "uncertainty_final_test_2022.json"
    if test_2022_path.is_file():
        try:
            test_eval = json.loads(test_2022_path.read_text(encoding="utf-8"))
            if test_eval.get("calibrated_on_test") is False and "serving_interval" in test_eval:
                s22 = test_eval["serving_interval"]
                subsection(
                    st,
                    "Out-of-sample 2022 holdout check (read-only)",
                    "Frozen 2021-calibrated CQR intervals scored on 2022 without recalibration (calibrated_on_test=false).",
                )
                t22_df = pd.DataFrame([{
                    "Period": test_eval.get("period"),
                    "Rows Scored": f"{int(test_eval.get('rows_evaluated', 0)):,}",
                    "Nominal Target": f"{float(s22['nominal_coverage']):.1%}",
                    "Empirical Coverage": f"{float(s22['empirical_coverage']):.2%}",
                    "Mean Width": round(float(s22["mean_width"]), 3),
                    "Median Width": round(float(s22["median_width"]), 3),
                    "Winkler Score": round(float(s22["mean_winkler_score"]), 3),
                }])
                st.dataframe(t22_df, hide_index=True, use_container_width=True)
        except (OSError, ValueError, KeyError, TypeError):
            pass


def _render_audit_tab(st, *, overview: dict[str, Any]) -> None:
    subsection(st, "Registered model versions", "All versions in MLflow Model Registry remain preserved across promotions.")
    versions = overview.get("versions") or []
    if versions:
        v_df = pd.DataFrame([
            {
                "Version": f"v{v['version']}",
                "Role": "CHAMPION" if v["is_champion"] else "Registered",
                "Status": v["status"],
                "Aliases": ", ".join(v["aliases"]) if v["aliases"] else "—",
                "MLflow Run ID": v["run_id"],
                "Source Training Run": v.get("source_training_run_id") or "—",
            }
            for v in versions
        ])
        st.dataframe(v_df, hide_index=True, use_container_width=True)
    else:
        st.info("No registered model versions found.")

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Governance & promotion decision log", "Append-only audit trail of evaluations, promotions, and rejections.")
    history = overview.get("governance_history") or []
    if history:
        h_df = pd.DataFrame([
            {
                "Timestamp (UTC)": str(item.get("timestamp", ""))[:19].replace("T", " "),
                "Action": item.get("action"),
                "Champion": f"v{item.get('new_champion_version') or item.get('champion_version') or '1'}",
                "Challenger": (
                    f"v{item['challenger_version']}"
                    if item.get("challenger_version")
                    else (item.get("challenger_label") or "Candidate")
                ),
                "Reviewer": item.get("reviewer") or "Automated Eval (No Promo)",
                "Rationale": item.get("rationale") or "—",
            }
            for item in history
        ])
        st.dataframe(h_df, hide_index=True, use_container_width=True)
    else:
        st.info("No governance decisions recorded yet.")
