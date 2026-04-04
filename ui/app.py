"""
Streamlit dashboard. Run from repo root:

  uv run streamlit run ui/app.py

Set STREAMLIT_API_BASE if the API is not at http://127.0.0.1:8000/api/v1
"""
from __future__ import annotations

import io
import json
import os
import time
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_API = "http://127.0.0.1:8000/api/v1"
_POLL_INTERVAL = 5  # seconds between job status checks


def api_base() -> str:
    return os.getenv("STREAMLIT_API_BASE", DEFAULT_API).rstrip("/")


def _get(path: str, params: Optional[dict] = None) -> Any:
    r = requests.get(f"{api_base()}{path}", params=params, timeout=120)
    r.raise_for_status()
    return r.json()


def _post(path: str, json_body: Optional[dict] = None) -> Any:
    """Submit an evaluation job (returns job descriptor, not final result)."""
    r = requests.post(f"{api_base()}{path}", json=json_body, timeout=60)
    r.raise_for_status()
    return r.json()


def _post_empty(path: str) -> Any:
    """Submit an evaluation job (returns job descriptor, not final result)."""
    r = requests.post(f"{api_base()}{path}", timeout=60)
    r.raise_for_status()
    return r.json()


def _await_job(job_id: str, status_placeholder: Any) -> dict:
    """Poll GET /evaluate/jobs/{job_id} until the job finishes. Returns the job dict."""
    start = time.monotonic()
    while True:
        job = _get(f"/evaluate/jobs/{job_id}")
        elapsed = int(time.monotonic() - start)
        status = job.get("status", "unknown")
        status_placeholder.info(
            f"Job `{job_id}` — **{status}** — {elapsed}s elapsed "
            f"(checking every {_POLL_INTERVAL}s)"
        )
        if status in ("completed", "failed"):
            return job
        time.sleep(_POLL_INTERVAL)


@st.cache_data(ttl=60)
def load_facets(domain: Optional[str] = None, scorability: Optional[str] = None) -> list[dict]:
    params = {}
    if domain:
        params["domain"] = domain
    if scorability:
        params["scorability"] = scorability
    return _get("/facets", params=params or None)


def facet_domain_map(facets: list[dict]) -> dict[str, str]:
    return {f["facet_id"]: (f.get("domain") or "") for f in facets}


st.set_page_config(page_title="Conversation Eval", layout="wide", initial_sidebar_state="expanded")

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Evaluate Conversation",
        "Score Heatmap",
        "Facet Registry",
        "Run History",
    ],
)

# --- Page 1: Evaluate ---
if page == "Evaluate Conversation":
    st.title("Evaluate a conversation")
    st.caption(f"API: `{api_base()}`")

    tab_json, tab_stored = st.tabs(["Upload / paste JSON", "Stored conversation ID"])

    with tab_json:
        uploaded = st.file_uploader("Upload conversation JSON", type=["json"])
        pasted = st.text_area("Or paste JSON", height=220, placeholder='{"conversation_id": "...", "turns": [...]}')
        domain_hint = st.text_input(
            "Optional domain label (stored on conversation)",
            value="general",
            help="Does not filter which facets are scored; only metadata.",
        )

        if st.button("Run evaluation", type="primary", key="eval_json"):
            raw: Optional[str] = None
            if uploaded is not None:
                raw = uploaded.getvalue().decode("utf-8")
            elif pasted.strip():
                raw = pasted.strip()
            if not raw:
                st.error("Provide a JSON file or paste JSON.")
            else:
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")
                else:
                    if "domain" not in payload and domain_hint:
                        payload["domain"] = domain_hint
                    try:
                        job_resp = _post("/evaluate", json_body=payload)
                        job_id = job_resp["job_id"]
                        st.info(f"Job started: `{job_id}`")
                        status_box = st.empty()
                        job = _await_job(job_id, status_box)
                        status_box.empty()
                        if job["status"] == "failed":
                            st.error(f"Evaluation failed: {job.get('error', 'unknown error')}")
                        else:
                            result = job.get("result") or {}
                            st.session_state["last_evaluation"] = result
                            st.session_state["last_conversation_id"] = result.get("conversation_id")
                            st.success(
                                f"Done in {result.get('duration_sec', 0)}s — "
                                f"scored {result.get('total_scored', 0)}, "
                                f"skipped {result.get('total_skipped', 0)}"
                            )
                    except requests.HTTPError as e:
                        st.error(f"API error: {e.response.text if e.response else e}")

    with tab_stored:
        cid = st.text_input("Conversation ID (already in database)", key="stored_cid")
        if st.button("Evaluate stored", type="primary", key="eval_stored"):
            if not cid.strip():
                st.error("Enter a conversation_id.")
            else:
                try:
                    job_resp = _post_empty(f"/evaluate/{cid.strip()}")
                    job_id = job_resp["job_id"]
                    st.info(f"Job started: `{job_id}`")
                    status_box = st.empty()
                    job = _await_job(job_id, status_box)
                    status_box.empty()
                    if job["status"] == "failed":
                        st.error(f"Evaluation failed: {job.get('error', 'unknown error')}")
                    else:
                        result = job.get("result") or {}
                        st.session_state["last_evaluation"] = result
                        st.session_state["last_conversation_id"] = result.get("conversation_id")
                        st.success(
                            f"Done in {result.get('duration_sec', 0)}s — "
                            f"run_id {result.get('run_id')}"
                        )
                except requests.HTTPError as e:
                    st.error(f"API error: {e.response.text if e.response else e}")

    if st.session_state.get("last_evaluation"):
        with st.expander("Last response (raw JSON)"):
            st.json(st.session_state["last_evaluation"])

# --- Page 2: Heatmap ---
elif page == "Score Heatmap":
    st.title("Score heatmap")
    st.caption(
        "Scores are conversation-level (one column). Confidence is shown in the hover tooltip "
        "and in the sidebar when you pick a facet."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        use_last = st.checkbox("Use last evaluation from this session", value=True)
    with col_b:
        manual_cid = st.text_input("Or load latest results for conversation ID", disabled=use_last)

    scores: list[dict] = []
    conv_id = ""

    if use_last and st.session_state.get("last_evaluation"):
        ev = st.session_state["last_evaluation"]
        conv_id = ev.get("conversation_id", "")
        scores = ev.get("scores") or []
    elif not use_last and manual_cid.strip():
        try:
            data = _get(f"/results/{manual_cid.strip()}")
            conv_id = data.get("conversation_id", manual_cid.strip())
            scores = data.get("scores") or []
        except requests.HTTPError as e:
            st.error(f"Could not load results: {e.response.text if e.response else e}")

    if not scores:
        st.info("Run an evaluation first, or enter a conversation ID with existing results.")
    else:
        try:
            all_facets = load_facets()
        except Exception as e:
            st.warning(f"Could not load facet metadata: {e}")
            all_facets = []

        fmap = facet_domain_map(all_facets)
        domains = sorted({d for d in fmap.values() if d})
        filter_domains = st.multiselect("Highlight domains (empty = all)", domains)

        rows = []
        for s in scores:
            dom = fmap.get(s["facet_id"], "")
            if filter_domains and dom not in filter_domains:
                continue
            sc = s.get("score")
            rows.append(
                {
                    "facet": s.get("facet_name") or s.get("facet_id"),
                    "domain": dom or "—",
                    "score": float(sc) if sc is not None else float("nan"),
                    "confidence": s.get("confidence") or 0.0,
                    "evidence": s.get("evidence_summary") or "",
                    "skipped": s.get("skipped", False),
                }
            )

        if not rows:
            st.warning("No scores after domain filter.")
        else:
            df = pd.DataFrame(rows).sort_values(["domain", "facet"])
            z = df["score"].to_numpy(dtype=float, na_value=float("nan")).reshape(-1, 1)
            custom = (
                df["facet"].astype(str) + "<br>conf: " + df["confidence"].round(2).astype(str)
            ).to_numpy(dtype=str).reshape(-1, 1)

            fig = go.Figure(
                data=go.Heatmap(
                    z=z,
                    x=[conv_id or "conversation"],
                    y=df["facet"].tolist(),
                    text=custom,
                    hovertemplate="%{text}<extra></extra>",
                    colorscale=[[0, "#f7f7f7"], [0.25, "#ccecea"], [0.5, "#66b2a8"], [1, "#0d4d4a"]],
                    zmin=1,
                    zmax=5,
                    showscale=True,
                )
            )
            fig.update_layout(
                height=min(1200, max(400, 14 * len(df))),
                yaxis=dict(autorange="reversed"),
                margin=dict(l=200, r=20, t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

            pick = st.selectbox("Facet detail", options=df["facet"].tolist())
            row = df[df["facet"] == pick].iloc[0]
            st.sidebar.markdown("### Evidence")
            st.sidebar.write(f"**{pick}** ({row['domain']})")
            st.sidebar.metric("Score", row["score"] if pd.notna(row["score"]) else "—")
            st.sidebar.metric("Confidence", f"{row['confidence']:.2f}")
            st.sidebar.write(row["evidence"] or "_No evidence text_")

# --- Page 3: Facet registry ---
elif page == "Facet Registry":
    st.title("Facet registry")
    c1, c2 = st.columns(2)
    with c1:
        dom_f = st.text_input("Filter domain (exact)", "")
    with c2:
        sco_f = st.selectbox("Scorability", ["", "HIGH", "MEDIUM", "LOW", "NOT_SCORABLE"])

    try:
        facets = load_facets(
            domain=dom_f.strip() or None,
            scorability=sco_f or None,
        )
    except Exception as e:
        st.error(str(e))
        facets = []

    if facets:
        fdf = pd.DataFrame(facets)
        show_cols = [
            c
            for c in [
                "facet_id",
                "facet_name",
                "domain",
                "scorability",
                "evaluation_strategy",
                "score_anchor_1",
                "score_anchor_3",
                "score_anchor_5",
            ]
            if c in fdf.columns
        ]
        st.dataframe(fdf[show_cols], use_container_width=True, height=520)
        buf = io.StringIO()
        fdf.to_csv(buf, index=False)
        st.download_button(
            "Download CSV",
            buf.getvalue(),
            file_name="facets.csv",
            mime="text/csv",
        )
    else:
        st.info("No facets (check API / DB seed).")

# --- Page 4: Run history ---
elif page == "Run History":
    st.title("Evaluation run history")
    try:
        runs = _get("/runs", params={"limit": 200})
    except Exception as e:
        st.error(str(e))
        runs = []

    if runs:
        rdf = pd.DataFrame(runs)
        st.dataframe(rdf, use_container_width=True, height=360)
        b1 = io.StringIO()
        rdf.to_csv(b1, index=False)
        st.download_button(
            "Download runs CSV",
            b1.getvalue(),
            file_name="evaluation_runs.csv",
            mime="text/csv",
        )

        st.subheader("Export scores for a run")
        rid = st.number_input("Run ID", min_value=1, value=int(runs[0]["id"]), step=1)
        if st.button("Fetch scores for this run"):
            try:
                data = _get(f"/runs/{int(rid)}/results")
                sdf = pd.DataFrame(data.get("scores") or [])
                st.dataframe(sdf, use_container_width=True, height=320)
                b2 = io.StringIO()
                sdf.to_csv(b2, index=False)
                st.download_button(
                    "Download scores CSV",
                    b2.getvalue(),
                    file_name=f"scores_run_{int(rid)}.csv",
                    mime="text/csv",
                )
            except requests.HTTPError as e:
                st.error(e.response.text if e.response else e)
    else:
        st.info("No runs yet.")
