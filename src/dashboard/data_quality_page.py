"""Data Quality Guard & Quarantine interactive section for Command Center."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.dashboard.components import status_panel, subsection
from src.monitoring.quarantine import (
    DEFAULT_QUARANTINE_DIR,
    guard_data_file,
    load_quarantine_history,
    load_quarantined_records,
)

NAVY = "#101820"
SLATE = "#1C2935"
TEAL = "#087B66"
AMBER = "#F2B84B"
PAPER = "#F4F6F8"
GRID = "#D6DEE2"


def _style_figure(figure: go.Figure, *, height: int = 300) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=18, r=18, t=36, b=24),
        paper_bgcolor=PAPER,
        plot_bgcolor="#FFFFFF",
        font=dict(family="Aptos, Segoe UI, sans-serif", color=SLATE, size=12),
        title_font=dict(color=NAVY, size=15),
    )
    figure.update_xaxes(showgrid=True, gridcolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    figure.update_yaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=SLATE), title_font=dict(color=SLATE))
    return figure


def summarize_quarantine_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate accepted/rejected counts and rejection reason frequencies."""
    if not history:
        return {
            "total_runs": 0,
            "total_records": 0,
            "accepted_records": 0,
            "rejected_records": 0,
            "quarantined_files": 0,
            "latest_status": "No runs yet",
            "reason_counts": {},
        }
    reason_totals: dict[str, int] = {}
    quarantined_files = 0
    total_records = 0
    accepted_records = 0
    rejected_records = 0
    for item in history:
        total_records += int(item.get("total_records") or 0)
        accepted_records += int(item.get("accepted_records") or 0)
        rejected_records += int(item.get("rejected_records") or 0)
        if item.get("quarantined_file_path"):
            quarantined_files += 1
        for reason, count in (item.get("rejection_reason_counts") or {}).items():
            reason_totals[str(reason)] = reason_totals.get(str(reason), 0) + int(count)
    return {
        "total_runs": len(history),
        "total_records": total_records,
        "accepted_records": accepted_records,
        "rejected_records": rejected_records,
        "quarantined_files": quarantined_files,
        "latest_status": str(history[0].get("validation_status", "UNKNOWN")),
        "reason_counts": dict(sorted(reason_totals.items(), key=lambda pair: (-pair[1], pair[0]))),
    }


def _discover_feature_partitions(feature_dir: Path) -> list[tuple[str, Path, tuple[int, int]]]:
    items: list[tuple[str, Path, tuple[int, int]]] = []
    for path in sorted(Path(feature_dir).glob("year=*/month=*/part-00000.parquet"), reverse=True):
        try:
            year = int(next(p[5:] for p in path.parts if p.startswith("year=")))
            month = int(next(p[6:] for p in path.parts if p.startswith("month=")))
            items.append((f"Feature {year:04d}-{month:02d}", path, (year, month)))
        except (StopIteration, ValueError):
            continue
    return items


def _discover_bronze_files(bronze_dir: Path) -> list[tuple[str, Path, tuple[int, int] | None]]:
    items: list[tuple[str, Path, tuple[int, int] | None]] = []
    for path in sorted(Path(bronze_dir).glob("yellow_tripdata_*.parquet"), reverse=True):
        stem = path.stem.removeprefix("yellow_tripdata_")
        period = None
        if "-" in stem:
            y_s, m_s = stem.split("-", maxsplit=1)
            if y_s.isdigit() and m_s.isdigit():
                period = (int(y_s), int(m_s))
        items.append((f"Bronze {stem}", path, period))
    return items


def render_data_quality_guard(
    st,
    *,
    feature_dir: Path,
    bronze_dir: Path,
    quarantine_dir: Path | None = None,
    valid_zone_ids=None,
) -> None:
    """Render the interactive Data Quality Guard & Quarantine panel."""
    qdir = Path(quarantine_dir) if quarantine_dir else DEFAULT_QUARANTINE_DIR
    history = load_quarantine_history(qdir)
    summary = summarize_quarantine_history(history)

    st.markdown(
        '<div class="cc-teal-rule"><strong>Non-destructive Data Quality Guard</strong><br>'
        'Validates schema, required columns, timestamps, trip durations, TLC zone IDs, numeric bounds, '
        'and duplicates. Original source files are strictly read-only; rejected files or rows are quarantined '
        'with full metadata under <code>data/quarantine/</code>.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:.85rem'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        status_panel(
            st,
            "Latest Guard Status",
            summary["latest_status"],
            f"{summary['total_runs']} recorded audit run(s)",
            tone="warning" if summary["latest_status"] == "QUARANTINED_FILE" else None,
        )
    with c2:
        status_panel(
            st,
            "Accepted vs Rejected",
            f"{summary['accepted_records']:,} accepted",
            f"{summary['rejected_records']:,} rejected records quarantined",
        )
    with c3:
        status_panel(
            st,
            "Quarantined Files",
            f"{summary['quarantined_files']} file(s)",
            f"Preserved in {qdir.name}/files & records",
        )

    st.markdown("<div style='height:.85rem'></div>", unsafe_allow_html=True)
    with st.expander("Run Data Quality Guard on a stored partition or uploaded batch", expanded=False):
        mode = st.radio(
            "Validation source",
            ["Stored Feature Partition", "Stored Bronze File", "Upload CSV / Parquet Batch"],
            horizontal=True,
            key="dqg_mode",
        )
        if mode == "Stored Feature Partition":
            partitions = _discover_feature_partitions(feature_dir)
            if not partitions:
                st.info("No Feature partitions found.")
            else:
                idx = st.selectbox(
                    "Select Feature partition (source remains unmodified)",
                    options=list(range(len(partitions))),
                    format_func=lambda i: partitions[i][0],
                    key="dqg_feat_choice",
                )
                if st.button("Validate Feature Partition", key="dqg_run_feat"):
                    _, path, period = partitions[idx]
                    with st.spinner(f"Validating {path.name} ({period[0]:04d}-{period[1]:02d})…"):
                        _, audit = guard_data_file(
                            path,
                            dataset_layer="feature_partition",
                            quarantine_dir=qdir,
                            valid_zone_ids=valid_zone_ids,
                            expected_period=period,
                        )
                    st.session_state["dqg_flash"] = (
                        f"Validated {partitions[idx][0]}: status={audit['validation_status']}, "
                        f"accepted={audit['accepted_records']:,}, rejected={audit['rejected_records']:,}."
                    )
                    st.rerun()
        elif mode == "Stored Bronze File":
            bronze_files = _discover_bronze_files(bronze_dir)
            if not bronze_files:
                st.info("No Bronze Parquet files found.")
            else:
                idx = st.selectbox(
                    "Select Bronze Parquet file (source remains unmodified)",
                    options=list(range(len(bronze_files))),
                    format_func=lambda i: bronze_files[i][0],
                    key="dqg_bronze_choice",
                )
                st.caption("Note: Bronze monthly files contain several million rows and may take 10–30 seconds to scan.")
                if st.button("Validate Bronze File", key="dqg_run_bronze"):
                    _, path, period = bronze_files[idx]
                    with st.spinner(f"Scanning {path.name}…"):
                        _, audit = guard_data_file(
                            path,
                            dataset_layer="bronze_trip",
                            quarantine_dir=qdir,
                            valid_zone_ids=valid_zone_ids,
                            expected_period=period,
                        )
                    st.session_state["dqg_flash"] = (
                        f"Validated {bronze_files[idx][0]}: status={audit['validation_status']}, "
                        f"accepted={audit['accepted_records']:,}, rejected={audit['rejected_records']:,}."
                    )
                    st.rerun()
        else:
            uploaded = st.file_uploader(
                "Upload CSV or Parquet batch to inspect & quarantine invalid data",
                type=["csv", "parquet"],
                key="dqg_upload",
            )
            layer_choice = st.selectbox(
                "Schema profile",
                options=["auto", "bronze_trip", "feature_partition"],
                key="dqg_upload_layer",
            )
            if uploaded is not None and st.button("Run Data Quality Guard on Upload", key="dqg_run_upload"):
                staging_dir = qdir / "_uploaded_batches"
                staging_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                staged_path = staging_dir / f"{stamp}__{Path(uploaded.name).name}"
                staged_path.write_bytes(uploaded.getvalue())
                with st.spinner(f"Validating {uploaded.name}…"):
                    _, audit = guard_data_file(
                        staged_path,
                        dataset_layer=layer_choice,
                        quarantine_dir=qdir,
                        valid_zone_ids=valid_zone_ids,
                    )
                st.session_state["dqg_flash"] = (
                    f"Validated upload {uploaded.name}: status={audit['validation_status']}, "
                    f"accepted={audit['accepted_records']:,}, rejected={audit['rejected_records']:,}."
                )
                st.rerun()

    if "dqg_flash" in st.session_state:
        st.success(st.session_state.pop("dqg_flash"))

    if not history:
        st.info("No quarantine audit runs recorded yet. Use the runner above to validate a partition or batch.")
        return

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        subsection(st, "Quarantine & validation history", "Chronological record of every schema and row-level guard execution.")
        hist_df = pd.DataFrame([
            {
                "Run ID": item.get("run_id"),
                "Timestamp (UTC)": str(item.get("validated_at", ""))[:19].replace("T", " "),
                "Layer": item.get("dataset_layer"),
                "Source": item.get("source_filename"),
                "Status": item.get("validation_status"),
                "Total": int(item.get("total_records") or 0),
                "Accepted": int(item.get("accepted_records") or 0),
                "Rejected": int(item.get("rejected_records") or 0),
                "Source Preserved": "Yes" if item.get("source_preserved") else "No",
            }
            for item in history
        ])
        st.dataframe(hist_df, hide_index=True, use_container_width=True, height=300)
    with right:
        subsection(st, "Rejection reasons breakdown", "Aggregated violation counts across recorded quarantine runs.")
        reasons = summary["reason_counts"]
        if reasons:
            rdf = pd.DataFrame([{"Reason": k, "Count": v} for k, v in reasons.items()]).sort_values("Count", ascending=True)
            fig = go.Figure(go.Bar(
                x=rdf["Count"],
                y=rdf["Reason"],
                orientation="h",
                marker_color=AMBER,
            ))
            fig.update_layout(title="Quarantine triggers by rule", xaxis_title="Record / file count", yaxis_title=None)
            st.plotly_chart(_style_figure(fig, height=300), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No rejections recorded across the audit runs.")

    st.markdown('<div class="cc-rule"></div>', unsafe_allow_html=True)
    subsection(st, "Quarantined record & metadata inspector", "Select an audit run to inspect preserved metadata and rejected rows.")
    selected_idx = st.selectbox(
        "Inspect guard run",
        options=list(range(len(history))),
        format_func=lambda i: (
            f"{history[i].get('run_id')} · {history[i].get('source_filename')} · "
            f"{history[i].get('validation_status')} (rejected={history[i].get('rejected_records', 0):,})"
        ),
        key="dqg_inspect_run",
    )
    selected_run = history[selected_idx]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total records", f"{int(selected_run.get('total_records') or 0):,}")
    m2.metric("Accepted", f"{int(selected_run.get('accepted_records') or 0):,}")
    m3.metric("Rejected", f"{int(selected_run.get('rejected_records') or 0):,}")
    m4.metric("Schema valid", "Yes" if selected_run.get("schema_valid") else "No")

    meta_lines = [
        f"**Source path:** `{selected_run.get('source_path')}`",
        f"**Source SHA-256:** `{selected_run.get('source_sha256') or 'n/a'}`",
        f"**Source preserved:** `{selected_run.get('source_preserved')}`",
    ]
    if selected_run.get("missing_columns"):
        meta_lines.append(f"**Missing required columns:** `{', '.join(selected_run['missing_columns'])}`")
    if selected_run.get("unexpected_columns"):
        meta_lines.append(f"**Unexpected / extra columns:** `{', '.join(selected_run['unexpected_columns'])}`")
    if selected_run.get("quarantined_file_path"):
        meta_lines.append(f"**Quarantined file copy:** `{selected_run['quarantined_file_path']}`")
    if selected_run.get("error_detail"):
        meta_lines.append(f"**File rejection detail:** {selected_run['error_detail']}")
    st.markdown("  \n".join(meta_lines))

    rec_path = selected_run.get("quarantined_records_path")
    rejected_preview = pd.DataFrame()
    if rec_path and Path(rec_path).is_file():
        rejected_preview = load_quarantined_records(rec_path, limit=200)
    elif selected_run.get("sample_rejected_records"):
        rejected_preview = pd.DataFrame(selected_run["sample_rejected_records"])

    if not rejected_preview.empty:
        st.caption(f"Showing up to {len(rejected_preview)} preserved quarantined record(s) with rejection reasons and source row index.")
        st.dataframe(rejected_preview, hide_index=True, use_container_width=True, height=320)
        st.download_button(
            "Download quarantined sample CSV",
            data=rejected_preview.to_csv(index=False),
            file_name=f"quarantine_{selected_run['run_id']}.csv",
            mime="text/csv",
            key=f"dqg_dl_{selected_run['run_id']}",
        )
    elif selected_run.get("validation_status") == "PASS":
        st.success("All records passed validation; zero rows quarantined.")
    else:
        st.info("File-level quarantine preserved the original file copy; no row-level Parquet was extracted.")
