"""Analyst UI (step 7) — Streamlit front end for the IT Ticket Analysis & Resolution Assistant.

Talks to the FastAPI backend over HTTP only (see ui/api_client.py; base URL from env API_URL).

Run:  uv run streamlit run ui/streamlit_app.py

Session-state layout (Streamlit reruns the whole script on every interaction, so anything that must
survive a button click lives in st.session_state):
  nav              current page (sidebar radio)
  role, use_llm    sidebar selectors
  f_*              analyze-form fields (filled by "Load sample ticket")
  result           last POST /analyze response (dict) — results persist across feedback clicks
  result_role      role the result was produced for
  feedback_sent    {"<run_id>:<target_type>:<target_id>": verdict} — feedback already recorded
  search_results   last GET /tickets/search response, search_detail_id selected ticket id
  audit_run_id     run selected on the audit page (set by "Open in audit log")
  export_<fmt>     prepared audit export text for download
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_client import ApiClient, ApiError  # noqa: E402

PAGE_ANALYZE = "Analyze ticket"
PAGE_SEARCH = "Search tickets"
PAGE_AUDIT = "Audit log"
PAGES = [PAGE_ANALYZE, PAGE_SEARCH, PAGE_AUDIT]
ROLES = {"l1_analyst": "L1 analyst", "l2_engineer": "L2 engineer", "security_analyst": "Security analyst"}
STATUSES = ["", "new", "in_progress", "resolved", "closed"]
VERDICTS = [("useful", "Useful"), ("incorrect", "Incorrect"), ("unresolved", "Unresolved")]

SAMPLES: dict[str, dict] = {
    "VPN connects then drops (clean)": {
        "title": "GlobalProtect VPN disconnects every few minutes",
        "description": "Since this morning my GlobalProtect VPN connects successfully but drops after 2-3 "
                       "minutes and I have to reconnect. Working from home on the corporate laptop; other "
                       "internet sites work fine. I cannot reach SAP or the file share while it is down.",
        "symptoms": "Status shows 'Connected' then 'Disconnected - gateway not responding'. Happens on home WiFi.",
        "application": "GlobalProtect VPN", "environment": "prod",
    },
    "Outlook stuck disconnected (near-duplicate)": {
        "title": "Outlook shows Disconnected and will not sync mail",
        "description": "Outlook desktop has been showing 'Disconnected' in the status bar since I changed my "
                       "password yesterday. New emails are not arriving, but Outlook on the web works fine. "
                       "I keep getting prompted for credentials.",
        "symptoms": "Repeated password prompt, status bar 'Disconnected', send/receive error 0x800CCC0E.",
        "application": "Outlook", "environment": "prod",
    },
    "Vague: system not working": {
        "title": "system not working",
        "description": "It is not working again, please fix asap.",
        "symptoms": "", "application": "", "environment": "",
    },
    "Phishing email reported (security)": {
        "title": "Suspicious email asking me to verify my payroll login",
        "description": "I received an email claiming to be from HR Payroll asking me to verify my account by "
                       "clicking a link and entering my password. The sender domain looks odd "
                       "(payro11-portal.com). I clicked the link but did not enter anything.",
        "symptoms": "Link opened a page that looks like the Okta login. Email has urgent tone and attachment.",
        "application": "Payroll Portal", "environment": "prod",
    },
    "SAP slow and crashing (conflicting)": {
        "title": "SAP ERP extremely slow then crashes when posting invoices",
        "description": "When posting invoices in SAP ERP the screen freezes for minutes and sometimes the client "
                       "crashes. Colleagues say clearing the SAP GUI cache helped them, others say it was a "
                       "database issue fixed by the DB team. Started after last weekend's maintenance.",
        "symptoms": "Transaction MIRO hangs, then 'SAP GUI has stopped working'. Affects several users in finance.",
        "application": "SAP ERP", "environment": "prod",
    },
    "Broken office chair (out of scope)": {
        "title": "Office chair broken on 3rd floor",
        "description": "The height adjustment lever on my office chair at desk 3F-21 is broken and the chair "
                       "keeps sinking. Can facilities please replace it?",
        "symptoms": "", "application": "", "environment": "",
    },
}

st.set_page_config(page_title="IT Ticket Resolution Assistant", layout="wide")


# ---------------------------------------------------------------------------- helpers
@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


api = get_client()


@st.cache_data(ttl=300, show_spinner=False)
def load_taxonomy(base_url: str) -> dict:
    return api.taxonomy()


def init_state() -> None:
    defaults = {
        "nav": PAGE_ANALYZE, "role": "l1_analyst", "use_llm": True,
        "f_title": "", "f_description": "", "f_symptoms": "", "f_application": "", "f_environment": "",
        "result": None, "result_role": None, "feedback_sent": {},
        "search_results": None, "search_detail_id": None, "audit_run_id": None,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def md_escape(text: object) -> str:
    """Escape markdown control characters so excerpts render verbatim."""
    s = str(text if text is not None else "")
    for ch in "\\`*_{}[]<>#|$~":
        s = s.replace(ch, "\\" + ch)
    return s


def quote(text: object) -> str:
    return "\n".join("> " + line for line in md_escape(text).splitlines() or [""])


def pct(x: object) -> str:
    try:
        return f"{float(x) * 100:.0f}%"
    except (TypeError, ValueError):
        return "n/a"


def fnum(x: object, nd: int = 3) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def conf_bar(label: str, value: object, conf: object) -> None:
    try:
        c = max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        c = 0.0
    st.markdown(f"**{label}:** {md_escape(value)}")
    st.progress(c, text=f"confidence {pct(c)}")


def call(fn, *args, **kwargs):
    """Run an API call; on failure show st.error and return None."""
    try:
        return fn(*args, **kwargs)
    except ApiError as e:
        st.error(str(e))
        return None


def search_items(resp) -> tuple[list[dict], int | None]:
    """Accept either a bare list or {results|matches|items|tickets: [...], total: n}."""
    if isinstance(resp, list):
        return resp, None
    if isinstance(resp, dict):
        for k in ("results", "matches", "items", "tickets"):
            if isinstance(resp.get(k), list):
                return resp[k], resp.get("total")
    return [], None


def go_to_audit(run_id: str) -> None:
    st.session_state["nav"] = PAGE_AUDIT
    st.session_state["audit_run_id"] = run_id
    st.session_state["a_run_pick"] = run_id


def apply_sample() -> None:
    s = SAMPLES.get(st.session_state.get("sample_choice") or "")
    if not s:
        return
    for k in ("title", "description", "symptoms", "application", "environment"):
        st.session_state[f"f_{k}"] = s.get(k) or ""


def feedback_box(run_id: str, target_type: str, target_id: str | None = None,
                 taxonomy: dict | None = None) -> None:
    """Useful / Incorrect / Unresolved buttons + optional comment -> POST /feedback.

    Widget keys are namespaced by run_id, target type and target id, so many boxes coexist on a page
    and a new analysis run gets fresh widgets.
    """
    fkey = f"{run_id}:{target_type}:{target_id or '-'}"
    sent = st.session_state["feedback_sent"].get(fkey)
    with st.form(key=f"fbform:{fkey}", border=False):
        comment = st.text_input("Comment (optional)", key=f"fbc:{fkey}")
        corrected = None
        if target_type == "classification" and taxonomy is not None:
            cats = taxonomy.get("categories") or {}
            cat_opts = [""] + [f"{c} › {s}" for c, subs in cats.items() for s in (subs or [])]
            c1, c2 = st.columns(2)
            cc = c1.selectbox("Corrected category › subcategory (optional)", cat_opts, key=f"fbcat:{fkey}")
            cp = c2.selectbox("Corrected priority (optional)",
                              [""] + list((taxonomy.get("priorities") or {}).keys()), key=f"fbpri:{fkey}")
            fix = {}
            if cc:
                fix["category"], fix["subcategory"] = cc.split(" › ", 1)
            if cp:
                fix["priority"] = cp
            corrected = json.dumps(fix) if fix else None
        cols = st.columns(len(VERDICTS))
        pressed = None
        for col, (verdict, label) in zip(cols, VERDICTS):
            if col.form_submit_button(label, key=f"fbb:{fkey}:{verdict}", width="stretch"):
                pressed = verdict
    if pressed:
        try:
            api.feedback(run_id, target_type, pressed, target_id=target_id, corrected_value=corrected,
                         comment=comment or None, reviewer=st.session_state["role"])
        except ApiError as e:
            st.error(f"Feedback not saved: {e}")
        else:
            st.session_state["feedback_sent"][fkey] = pressed
            sent = pressed
            st.toast(f"Feedback recorded: {pressed}")
    if sent:
        st.caption(f"Feedback recorded for this item: **{sent}**")


# ---------------------------------------------------------------------------- sidebar
init_state()

with st.sidebar:
    st.title("Resolution Assistant")
    st.radio("Page", PAGES, key="nav")
    st.divider()
    st.selectbox("Role", list(ROLES), format_func=lambda r: ROLES[r], key="role",
                 help="Access control: retrieval and ticket detail are filtered by role clearance.")
    st.toggle("Use LLM", key="use_llm",
              help="Use Claude for the recommendation (falls back to extractive if unavailable).")
    st.divider()
    try:
        health = api.health()
    except ApiError as e:
        health = None
        st.error("API not reachable")
        st.caption(str(e))
    else:
        st.success("API connected")
        st.caption(f"{api.base_url} · LLM {'enabled' if health.get('llm_enabled') else 'disabled'} on server"
                   + ("" if health.get("db_exists", True) else " · database missing"))

if health is None:
    st.error(f"API not reachable at {api.base_url}. Start the backend "
             "(`uv run uvicorn app.api.main:app --port 8000`) or set the API_URL environment variable. "
             "The pages below will work once it is up.")

try:
    TAXONOMY = load_taxonomy(api.base_url) if health is not None else {}
except ApiError:
    TAXONOMY = {}
APPS = list(TAXONOMY.get("applications") or [])
ENVS = list(TAXONOMY.get("environments") or ["prod", "uat", "dev"])
CATEGORIES = list((TAXONOMY.get("categories") or {}).keys())
GROUPS = list(TAXONOMY.get("assignment_groups") or [])
ROLE = st.session_state["role"]


def filter_inputs(prefix: str) -> dict:
    """Shared filter widgets (application, category, status, group, environment, date range)."""
    c1, c2, c3 = st.columns(3)
    f = {
        "application": c1.selectbox("Application", [""] + APPS, key=f"{prefix}_application"),
        "category": c2.selectbox("Category", [""] + CATEGORIES, key=f"{prefix}_category"),
        "status": c3.selectbox("Status", STATUSES, key=f"{prefix}_status"),
    }
    c4, c5, c6, c7 = st.columns(4)
    f["assignment_group"] = c4.selectbox("Assignment group", [""] + GROUPS, key=f"{prefix}_group")
    f["environment"] = c5.selectbox("Environment", [""] + ENVS, key=f"{prefix}_environment")
    d_from = c6.date_input("Created from", value=None, key=f"{prefix}_date_from")
    d_to = c7.date_input("Created to", value=None, key=f"{prefix}_date_to")
    f["date_from"] = d_from.isoformat() if isinstance(d_from, date) else None
    f["date_to"] = d_to.isoformat() if isinstance(d_to, date) else None
    return {k: v for k, v in f.items() if v}


# ---------------------------------------------------------------------------- analyze page
def render_gate(res: dict) -> None:
    gate = res.get("gate") or {}
    rec = res.get("recommendation") or {}
    decision = gate.get("decision", "UNKNOWN")
    reasons = gate.get("reasons") or []
    reason_md = "\n".join(f"- {md_escape(r)}" for r in reasons)
    if decision == "RECOMMEND":
        st.success(f"**RECOMMEND** — evidence-backed resolution available.\n\n{reason_md}")
    elif decision == "VERIFY":
        st.warning(f"**VERIFY** — verify before acting. Paths are shown but confidence is moderate.\n\n{reason_md}")
    elif decision == "ESCALATE":
        body = f"**ESCALATE** — no fix is suggested.\n\n**Why:**\n{reason_md}"
        if gate.get("suggested_assignment_group"):
            body += f"\n\n**Suggested assignment group:** {md_escape(gate['suggested_assignment_group'])}"
        qs = rec.get("clarifying_questions") or []
        if qs:
            body += "\n\n**Ask the requester:**\n" + "\n".join(f"{i}. {md_escape(q)}" for i, q in enumerate(qs, 1))
        st.error(body)
    else:
        st.info(f"Decision: {decision}")

    sig = gate.get("signals") or {}
    cols = st.columns(7)
    cols[0].metric("Combined score", fnum(gate.get("score"), 2))
    cols[1].metric("Classifier conf.", fnum(sig.get("cls_conf"), 2))
    cols[2].metric("Top match sim.", fnum(sig.get("top_match_sim"), 2))
    cols[3].metric("Evidence agreement", fnum(sig.get("evidence_agreement"), 2))
    cols[4].metric("Citation validity", fnum(sig.get("citation_validity"), 2))
    cols[5].metric("Mode", (rec.get("mode") or "n/a"))
    cols[6].metric("Latency", f"{res.get('latency_ms', 'n/a')} ms")
    llm = res.get("llm_meta") or {}
    if llm and not llm.get("used") and llm.get("reason"):
        st.caption(f"LLM not used: {md_escape(llm['reason'])}")
    if decision == "VERIFY" and gate.get("suggested_assignment_group"):
        st.caption(f"Suggested assignment group: {md_escape(gate['suggested_assignment_group'])}")


def render_classification(res: dict) -> None:
    cls = res.get("classification") or {}
    run_id = res.get("run_id", "")
    with st.container(border=True):
        st.subheader("Classification")
        if cls.get("needs_llm_review"):
            st.warning("Low confidence – needs review.")
        cat, sub = cls.get("category") or {}, cls.get("subcategory") or {}
        pri, intent = cls.get("priority") or {}, cls.get("intent") or {}
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            conf_bar("Category", cat.get("label", "n/a"), cat.get("confidence"))
        with c2:
            conf_bar("Subcategory", sub.get("label", "n/a"), sub.get("confidence"))
        with c3:
            conf_bar("Priority", pri.get("label", "n/a"), pri.get("confidence"))
        with c4:
            conf_bar("Intent", intent.get("label", "n/a"), intent.get("confidence"))
        st.markdown(f"**Path:** {md_escape(cat.get('label', '?'))} › {md_escape(sub.get('label', '?'))}")
        hits = pri.get("rule_hits") or []
        if hits:
            st.markdown("**Priority rules fired**" + (f" (ML suggested {md_escape(pri.get('ml_label'))})"
                                                       if pri.get("ml_label") else ""))
            for h in hits:
                st.markdown(f"- `{md_escape(h.get('rule_id', ''))}` — {md_escape(h.get('reason', ''))}")
        if cls.get("explanation"):
            st.caption(md_escape(cls["explanation"]))
        with st.expander("Top-3 alternatives"):
            for name, head in (("Category", cat), ("Subcategory", sub)):
                rows = [{"label": t.get("label") if isinstance(t, dict) else t[0],
                         "confidence": pct(t.get("confidence") if isinstance(t, dict) else t[1])}
                        for t in (head.get("top3") or []) if isinstance(t, (dict, list, tuple))]
                st.markdown(f"**{name}** (margin {fnum(head.get('margin'), 2)})")
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                else:
                    st.caption("No alternatives returned.")
            st.caption(f"Model version: {md_escape(cls.get('model_version', 'n/a'))}")
        with st.expander("Feedback on classification"):
            feedback_box(run_id, "classification", None, taxonomy=TAXONOMY)


def render_path(path: dict, idx: int) -> None:
    st.markdown(f"#### Path {idx}: {md_escape(path.get('title', ''))}")
    if path.get("applies_when"):
        st.caption(f"Applies when: {md_escape(path['applies_when'])}")
    for n, step in enumerate(path.get("steps") or [], 1):
        st.markdown(f"**{n}.** {md_escape(step.get('action', ''))}")
        for c in step.get("citations") or []:
            sid = md_escape(c.get("source_id", "?"))
            st.markdown(f":blue-badge[{sid}]\n\n{quote(c.get('excerpt', ''))}")
            if c.get("reason"):
                st.caption(md_escape(c["reason"]))
    if path.get("supporting_ids"):
        st.caption("Supported by: " + ", ".join(md_escape(s) for s in path["supporting_ids"]))
    kb = path.get("kb_reference")
    if kb:
        st.caption(f"Related KB article: {md_escape(kb.get('source_id'))} — {md_escape(kb.get('title', ''))}")


def render_recommendation(res: dict) -> None:
    rec = res.get("recommendation") or {}
    gate = res.get("gate") or {}
    paths = rec.get("paths") or []
    status = rec.get("status", "none")
    st.subheader("Recommended resolution")
    st.caption(f"Status: {status} · mode: {rec.get('mode', 'n/a')}")
    if status == "conflicting_evidence" and paths:
        st.warning("Similar tickets were resolved in conflicting ways. Both candidate paths are shown; "
                   "confirm which applies before acting.")
        cols = st.columns(min(len(paths), 2))
        for i, (col, p) in enumerate(zip(cols, paths[:2]), 1):
            with col, st.container(border=True):
                render_path(p, i)
    elif not paths:
        st.info("No resolution path could be supported by the evidence.")
        qs = rec.get("clarifying_questions") or []
        if qs and gate.get("decision") != "ESCALATE":
            st.markdown("**Clarifying questions:**\n" + "\n".join(f"- {md_escape(q)}" for q in qs))
    elif gate.get("decision") == "ESCALATE":
        with st.expander("Candidate paths (not recommended — shown for reference only)"):
            for i, p in enumerate(paths, 1):
                render_path(p, i)
    else:
        for i, p in enumerate(paths, 1):
            with st.container(border=True):
                render_path(p, i)
    with st.expander("Feedback on recommendation"):
        feedback_box(res.get("run_id", ""), "recommendation", None)


def render_matches(res: dict) -> None:
    matches = res.get("matches") or []
    st.subheader(f"Similar tickets ({len(matches)})")
    if not matches:
        st.info("No similar tickets visible for your role.")
        return
    rows = []
    for rank, m in enumerate(matches, 1):
        s = m.get("scores") or {}
        rows.append({
            "rank": rank, "ticket_id": m.get("ticket_id"), "title": m.get("title"),
            "status": m.get("status"), "application": m.get("application"),
            "category": f"{m.get('category', '')} › {m.get('subcategory', '')}",
            "final": s.get("final"), "dense": s.get("dense"),
            "duplicate": "yes" if m.get("is_duplicate_candidate") else "",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"final": st.column_config.NumberColumn(format="%.3f"),
                                "dense": st.column_config.NumberColumn("dense sim.", format="%.3f")})
    run_id = res.get("run_id", "")
    for rank, m in enumerate(matches, 1):
        s = m.get("scores") or {}
        dup = "  [possible duplicate]" if m.get("is_duplicate_candidate") else ""
        label = f"#{rank} {m.get('ticket_id')} — {m.get('title', '')}{dup}"
        with st.expander(label):
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown(f"**Status:** {md_escape(m.get('status'))} · **App:** {md_escape(m.get('application'))} · "
                            f"**Priority:** {md_escape(m.get('priority'))} · **Env:** {md_escape(m.get('environment'))} · "
                            f"**Group:** {md_escape(m.get('assignment_group'))}")
                if m.get("reasons"):
                    st.markdown("**Why it matched:**\n" + "\n".join(f"- {md_escape(r)}" for r in m["reasons"]))
                if m.get("shared_terms"):
                    st.markdown("**Shared terms:** " + ", ".join(f"`{md_escape(t)}`" for t in m["shared_terms"]))
                st.markdown("**Resolution notes:**")
                st.markdown(quote(m.get("resolution_notes") or "(none)"))
                if m.get("kb_refs"):
                    st.caption("KB refs: " + ", ".join(md_escape(k) for k in m["kb_refs"]))
            with c2:
                st.metric("Final score", fnum(s.get("final")))
                st.metric("Dense similarity", fnum(s.get("dense")))
                st.caption(f"RRF {fnum(s.get('rrf'), 4)} · BM25 rank {s.get('bm25_rank', 'n/a')} · "
                           f"dense rank {s.get('dense_rank', 'n/a')}")
            st.markdown("**Was this match relevant?**")
            feedback_box(run_id, "match", m.get("ticket_id"))


def render_evidence(res: dict) -> None:
    pack = res.get("evidence_pack") or []
    with st.expander(f"Evidence pack ({len(pack)} sources)"):
        if not pack:
            st.caption("Empty: no resolved tickets or KB articles qualified as evidence.")
        for item in pack:
            st.markdown(f":blue-badge[{md_escape(item.get('source_id'))}] **{md_escape(item.get('source_type', ''))}** — "
                        f"{md_escape(item.get('title', ''))} · similarity {fnum(item.get('similarity'))}")
            st.markdown(quote(item.get("excerpt", "")))


def render_result(res: dict) -> None:
    run_id = res.get("run_id", "")
    c1, c2 = st.columns([4, 1])
    c1.markdown(f"Run `{md_escape(run_id)}` · analyzed as **{ROLES.get(st.session_state.get('result_role'), '?')}**")
    c2.button("Open in audit log", key=f"audit_link:{run_id}", on_click=go_to_audit, args=(run_id,))
    render_gate(res)
    render_classification(res)
    dups = res.get("possible_duplicates") or []
    if dups:
        st.warning("**Possible duplicates:** " + ", ".join(md_escape(d) for d in dups)
                   + " — check whether this ticket should be linked instead of worked separately.")
    render_recommendation(res)
    render_matches(res)
    render_evidence(res)


def page_analyze() -> None:
    st.header("Analyze ticket")
    st.selectbox("Load sample ticket", [""] + list(SAMPLES), key="sample_choice", on_change=apply_sample)
    apps = [""] + APPS
    if st.session_state["f_application"] and st.session_state["f_application"] not in apps:
        apps.append(st.session_state["f_application"])
    envs = [""] + ENVS
    if st.session_state["f_environment"] and st.session_state["f_environment"] not in envs:
        envs.append(st.session_state["f_environment"])
    with st.form("analyze_form"):
        st.text_input("Title", key="f_title")
        st.text_area("Description", key="f_description", height=120)
        st.text_area("Symptoms (optional)", key="f_symptoms", height=70)
        c1, c2 = st.columns(2)
        c1.selectbox("Application", apps, key="f_application")
        c2.selectbox("Environment", envs, key="f_environment")
        with st.expander("Retrieval filters (optional)"):
            filters = filter_inputs("af")
        submitted = st.form_submit_button("Analyze", type="primary")
    if submitted:
        ss = st.session_state
        if len(ss["f_title"].strip()) < 3 or len(ss["f_description"].strip()) < 3:
            st.error("Title and description must each be at least 3 characters.")
        else:
            ticket = {k: (ss[f"f_{k}"].strip() or None) for k in
                      ("title", "description", "symptoms", "application", "environment")}
            with st.spinner("Analyzing…"):
                res = call(api.analyze, ticket, role=ROLE, filters=filters, use_llm=ss["use_llm"])
            if res is not None:
                ss["result"], ss["result_role"] = res, ROLE
    res = st.session_state.get("result")
    if res:
        st.divider()
        if st.session_state.get("result_role") != ROLE:
            st.info("You changed role since this analysis ran; re-run Analyze to apply the new access level.")
        render_result(res)


# ---------------------------------------------------------------------------- search page
def page_search() -> None:
    st.header("Search tickets")
    with st.form("search_form"):
        q = st.text_input("Search text", key="s_q", placeholder="e.g. vpn disconnects gateway")
        filters = filter_inputs("sf")
        c1, c2 = st.columns(2)
        limit = c1.number_input("Results per page", 5, 200, 25, step=5, key="s_limit")
        offset = c2.number_input("Offset", 0, 100000, 0, step=int(limit), key="s_offset")
        go = st.form_submit_button("Search", type="primary")
    if go:
        resp = call(api.search, q, role=ROLE, filters=filters, limit=int(limit), offset=int(offset))
        if resp is not None:
            st.session_state["search_results"] = resp
            st.session_state["search_detail_id"] = None
    resp = st.session_state.get("search_results")
    if resp is None:
        return
    items, total = search_items(resp)
    st.caption(f"{len(items)} result(s)" + (f" of {total}" if total is not None else "") + f" · role {ROLES[ROLE]}")
    if not items:
        st.info("No tickets match.")
        return
    rows = [{"ticket_id": m.get("ticket_id"), "title": m.get("title"), "status": m.get("status"),
             "application": m.get("application"), "category": m.get("category"),
             "subcategory": m.get("subcategory"), "priority": m.get("priority"),
             "environment": m.get("environment"), "group": m.get("assignment_group"),
             "created_at": m.get("created_at"), "score": (m.get("scores") or {}).get("final")}
            for m in items]
    event = st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         on_select="rerun", selection_mode="single-row", key="search_table")
    try:
        sel = event.selection.rows  # type: ignore[union-attr]
    except AttributeError:
        sel = []
    if sel and sel[0] < len(rows):
        st.session_state["search_detail_id"] = rows[sel[0]]["ticket_id"]
    ids = [r["ticket_id"] for r in rows]
    picked = st.selectbox("Or pick a ticket ID", [""] + ids, key="s_detail_pick")
    tid = picked or st.session_state.get("search_detail_id")
    if not tid:
        st.caption("Select a row (or pick an ID) to see ticket detail.")
        return
    try:
        detail = api.ticket(tid, ROLE)
    except ApiError as e:
        if e.status == 403:
            st.warning(f"Ticket {tid} is restricted for your role ({ROLES[ROLE]}).")
        else:
            st.error(str(e))
        return
    with st.container(border=True):
        st.subheader(f"{md_escape(detail.get('ticket_id', tid))} — {md_escape(detail.get('title', ''))}")
        meta = {k: detail.get(k) for k in ("status", "priority", "application", "category", "subcategory",
                                           "environment", "assignment_group", "created_at", "resolved_at",
                                           "sensitivity") if detail.get(k) is not None}
        st.markdown(" · ".join(f"**{k}:** {md_escape(v)}" for k, v in meta.items()))
        for field in ("description", "symptoms", "resolution_notes"):
            if detail.get(field):
                st.markdown(f"**{field.replace('_', ' ').capitalize()}:**")
                st.markdown(quote(detail[field]))
        with st.expander("Raw JSON"):
            st.json(detail)


# ---------------------------------------------------------------------------- audit page
def page_audit() -> None:
    st.header("Audit log")
    c1, c2 = st.columns([3, 1])
    limit = c2.number_input("Show last N runs", 10, 500, 50, step=10, key="a_limit")
    runs = call(api.runs, limit=int(limit))
    if runs is None:
        return
    if not runs:
        st.info("No analysis runs recorded yet.")
    else:
        ids = [r["run_id"] for r in runs]
        labels = {r["run_id"]: f"{r.get('created_at', '')} · {r.get('decision') or '-'} · "
                               f"{r.get('user_role', '')} · {(r.get('title') or '')[:70]}  ({r['run_id']})"
                  for r in runs}
        want = st.session_state.get("audit_run_id")
        if want and want not in ids:
            ids = [want] + ids
            labels[want] = want
        st.dataframe(pd.DataFrame(runs), hide_index=True, width="stretch")
        if st.session_state.get("a_run_pick") not in ids:
            st.session_state.pop("a_run_pick", None)
        run_id = c1.selectbox("Run", ids, format_func=lambda i: labels.get(i, i), key="a_run_pick")
        st.session_state["audit_run_id"] = run_id
        run = call(api.run, run_id)
        if run:
            st.markdown(f"**Run** `{md_escape(run.get('run_id'))}` · {md_escape(run.get('created_at', ''))} · "
                        f"role {md_escape(run.get('user_role', ''))} · latency {run.get('latency_ms', 'n/a')} ms · "
                        f"decision **{md_escape((run.get('gate') or {}).get('decision', '-'))}**")
            sections = [("Input (redacted)", "input_redacted"), ("Classification", "classification"),
                        ("Retrieved tickets", "retrieved"), ("Evidence pack", "evidence_pack"),
                        ("Recommendation", "recommendation"), ("Confidence gate", "gate"),
                        ("LLM metadata", "llm_meta"), ("Feedback", "feedback")]
            for title, key in sections:
                val = run.get(key)
                n = f" ({len(val)})" if isinstance(val, list) else ""
                with st.expander(f"{title}{n}", expanded=(key == "gate")):
                    if val in (None, [], {}):
                        st.caption("None recorded.")
                    else:
                        st.json(val)

    st.subheader("Export")
    st.caption(f"Exports are redacted for the selected role: {ROLES[ROLE]}.")
    cols = st.columns(2)
    for col, fmt, mime in ((cols[0], "jsonl", "application/x-ndjson"), (cols[1], "csv", "text/csv")):
        with col:
            skey = f"export_{fmt}_{ROLE}"
            if st.button(f"Prepare {fmt.upper()} export", key=f"prep_{fmt}"):
                data = call(api.export_runs, ROLE, fmt)
                if data is not None:
                    st.session_state[skey] = data
            if st.session_state.get(skey) is not None:
                st.download_button(f"Download {fmt.upper()}", st.session_state[skey],
                                   file_name=f"audit_runs_{ROLE}.{fmt}", mime=mime, key=f"dl_{fmt}")


# ---------------------------------------------------------------------------- router
{PAGE_ANALYZE: page_analyze, PAGE_SEARCH: page_search, PAGE_AUDIT: page_audit}[st.session_state["nav"]]()
