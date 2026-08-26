"""
app.py — AI Log Analyzer  (File-Upload First)
==============================================
Just upload your .log files — no database setup, no scripts to run.
The app parses, tags, and analyses everything automatically.

Run:
  source .venv/bin/activate
  streamlit run app.py
"""

import os, sys, re, io, json, tempfile
from pathlib import Path
from datetime import datetime

import duckdb
import polars as pl
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"), override=False)
sys.path.insert(0, os.path.dirname(__file__))

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Log Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0d1117; }
[data-testid="stSidebar"]          { background: #161b22; border-right:1px solid #30363d; }
h1,h2,h3,h4   { color: #e6edf3; }
p,li,span,div  { color: #c9d1d9; }

.kpi-card {
    background:#161b22; border:1px solid #30363d;
    border-radius:12px; padding:20px 16px; text-align:center;
}
.kpi-value { font-size:2.2rem; font-weight:700; line-height:1.1; }
.kpi-label { font-size:0.72rem; text-transform:uppercase;
              letter-spacing:.08em; color:#8b949e; margin-top:4px; }
.p1{color:#ff4b4b;} .p2{color:#ff8c00;} .p3{color:#ffd700;} .p4{color:#3fb950;}

.upload-box {
    border:2px dashed #30363d; border-radius:12px;
    padding:32px; text-align:center; color:#8b949e;
    background:#0d1117;
}
.file-chip {
    display:inline-block; background:#21262d;
    border:1px solid #30363d; border-radius:6px;
    padding:4px 10px; margin:3px; font-size:0.78rem; color:#c9d1d9;
}
.section-divider { border:none; border-top:1px solid #30363d; margin:14px 0; }
.sidebar-label { font-size:0.72rem; text-transform:uppercase;
                 letter-spacing:.08em; color:#8b949e; margin-bottom:2px; }

[data-baseweb="tab-list"] { background:#161b22 !important; gap:4px; }
[data-baseweb="tab"]      { color:#8b949e !important; border-radius:8px 8px 0 0; }
[aria-selected="true"]    { color:#58a6ff !important;
                             border-bottom:2px solid #58a6ff !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────
TEMP_DB         = os.path.join(tempfile.gettempdir(), "ai_log_analyzer_session.db")
PRIORITY_ORDER  = ["P1","P2","P3","P4"]
PRIORITY_COLORS = {"P1":"#ff4b4b","P2":"#ff8c00","P3":"#ffd700","P4":"#3fb950"}
PROVIDER_MODELS = {
    "groq":   ["llama-3.3-70b-versatile","llama-3.1-8b-instant","mixtral-8x7b-32768","gemma2-9b-it"],
    "ollama": ["qwen2.5:7b","llama3.1:8b","mistral:7b","deepseek-r1:7b"],
    "gemini": ["gemini-2.0-flash","gemini-1.5-flash","gemini-1.5-pro"],
    "openai": ["gpt-4o-mini","gpt-4o"],
}

# Fallback chain: when a model hits its rate/token limit, try the next one
FALLBACK_CHAIN = [
    ("groq",   "llama-3.3-70b-versatile"),   # primary  — 100k TPD
    ("groq",   "llama-3.1-8b-instant"),       # fallback — separate TPD limit, very fast
    ("groq",   "mixtral-8x7b-32768"),         # fallback — separate TPD limit
    ("gemini", "gemini-2.0-flash"),           # fallback — completely separate free tier
]

def _parse_rate_limit_wait(err_str: str) -> str:
    """Extract human-readable wait time from a 429 error message."""
    import re as _re
    m = _re.search(r"try again in (\d+m[\d.]+s|\d+s)", err_str)
    return m.group(1) if m else "a few minutes"

# ── Log parsing (all inline — no external parser.py needed) ────────────────
LOG_RE      = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[.\d]*Z?)"
    r"\s+\[(?P<level>[A-Z]+)\]"
    r"\s+\[(?P<component>[^\]]+)\]"
    r"\s+(?P<message>.+)$"
)
VERSION_RE  = re.compile(r"v\d+\.\d+\.\d+")

def _priority_expr():
    msg = pl.col("message").str.to_lowercase()
    lvl = pl.col("level")
    p1m = msg.str.contains("oom killer") | msg.str.contains("segmentation fault") \
        | msg.str.contains("memory leak") | msg.str.contains("jvm crash")
    return (
        pl.when(lvl.is_in(["CRITICAL","FATAL"]) | p1m).then(pl.lit("P1"))
        .when(lvl == "ERROR").then(pl.lit("P2"))
        .when(lvl == "WARN").then(pl.lit("P3"))
        .otherwise(pl.lit("P4"))
        .alias("priority")
    )

def _category_expr():
    msg = pl.col("message").str.to_lowercase()
    def _any(kws):
        e = msg.str.contains(kws[0])
        for k in kws[1:]: e = e | msg.str.contains(k)
        return e
    return (
        pl.when(_any(["database","connection pool","sql","replica","deadlock","transaction","migration"])).then(pl.lit("Database"))
        .when(_any(["auth","login","permission","token","jwt","oauth","password","session"])).then(pl.lit("Authentication"))
        .when(_any(["timeout","gateway","http","api","rest","request","response","retry","rate limit"])).then(pl.lit("Network/API"))
        .when(_any(["memory","heap","oom","cpu","disk","filesystem","thread","process"])).then(pl.lit("Infrastructure"))
        .otherwise(pl.lit("General"))
        .alias("category")
    )

def _extract_version(name: str) -> str:
    m = VERSION_RE.search(name)
    return m.group(0) if m else "unknown"

def _infer_app(name: str) -> str:
    """Best-effort: strip version + extension from filename."""
    stem = Path(name).stem
    stem = VERSION_RE.sub("", stem).strip("-_. ")
    return stem if stem else Path(name).stem

def parse_uploaded_file(file_obj, filename: str) -> pl.DataFrame:
    """Parse a single uploaded .log file into a tagged Polars DataFrame."""
    version  = _extract_version(filename)
    app_name = _infer_app(filename)

    content = file_obj.read()
    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")

    rows, malformed = [], 0
    for i, raw in enumerate(content.splitlines(), 1):
        line = raw.rstrip()
        if not line.strip():
            continue
        m = LOG_RE.match(line)
        if m:
            rows.append({
                "line_no": i, "timestamp": m["timestamp"],
                "level": m["level"], "component": m["component"],
                "message": m["message"], "malformed": False,
            })
        else:
            malformed += 1
            rows.append({
                "line_no": i, "timestamp": None, "level": None,
                "component": None, "message": line, "malformed": True,
            })

    if not rows:
        return pl.DataFrame()

    schema = {"line_no":pl.Int32,"timestamp":pl.Utf8,"level":pl.Utf8,
              "component":pl.Utf8,"message":pl.Utf8,"malformed":pl.Boolean}
    df = pl.DataFrame(rows, schema=schema)
    df = df.with_columns([pl.lit(app_name).alias("app_name"),
                           pl.lit(version).alias("version"),
                           pl.lit(filename).alias("source_file")])

    good = df.filter(~pl.col("malformed")).with_columns([_priority_expr(), _category_expr()])
    bad  = df.filter( pl.col("malformed")).with_columns([
               pl.lit("P4").alias("priority"), pl.lit("General").alias("category")])
    return pl.concat([good, bad], how="diagonal").sort("line_no")

# ── DuckDB helpers ─────────────────────────────────────────────────────────
CREATE_SQL = """
CREATE TABLE IF NOT EXISTS logs (
    line_no INTEGER, timestamp VARCHAR, level VARCHAR, component VARCHAR,
    message VARCHAR, malformed BOOLEAN, app_name VARCHAR, version VARCHAR,
    source_file VARCHAR, priority VARCHAR, category VARCHAR
);
"""

def _db_ready() -> bool:
    return os.path.exists(TEMP_DB) and "logs_loaded" in st.session_state

def init_db_from_frames(frames: list[pl.DataFrame]) -> int:
    """Write parsed DataFrames into a temp DuckDB. Returns total row count."""
    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)
    con = duckdb.connect(TEMP_DB)
    con.execute(CREATE_SQL)
    total = 0
    for df in frames:
        if df.is_empty():
            continue
        con.execute("INSERT INTO logs SELECT * FROM df")
        total += df.height
    for col in ["version","priority","level","category","app_name"]:
        con.execute(f"CREATE INDEX IF NOT EXISTS idx_{col} ON logs ({col})")
    con.close()
    return total

def qdf(sql: str) -> pd.DataFrame:
    if not _db_ready():
        return pd.DataFrame()
    con = duckdb.connect(TEMP_DB, read_only=True)
    df  = con.execute(sql).fetchdf()
    con.close()
    return df

def q_scalar(sql: str, default=0):
    df = qdf(sql)
    return df.iloc[0, 0] if not df.empty else default

# ── Agent helpers ──────────────────────────────────────────────────────────
def get_agent(provider: str, model: str):
    key = f"agent_{provider}_{model}"
    if key not in st.session_state:
        try:
            from bot_agent import build_agent
            with st.spinner(f"Loading {provider} / {model} …"):
                st.session_state[key] = build_agent(
                    provider=provider, model=model,
                    temperature=0, max_tokens=2048, db_path=TEMP_DB,
                )
        except SystemExit:
            st.session_state[key] = None
        except Exception as e:
            st.error(f"Agent error: {e}")
            st.session_state[key] = None
    return st.session_state[key]

# Apply one-click model switch (set by rate-limit buttons) before sidebar renders
if "_switch_prov" in st.session_state:
    st.session_state["prov"] = st.session_state.pop("_switch_prov")
if "_switch_model" in st.session_state:
    st.session_state["mdl"]  = st.session_state.pop("_switch_model")

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔍 AI Log Analyzer")
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── File uploader ──────────────────────────────────────────────────────
    st.markdown("<p class='sidebar-label'>Upload Log Files</p>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        label="Drop .log files here",
        type=["log","txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload one or more .log files. Version is auto-detected from the filename (e.g. app-v1.2.3.log).",
    )

    # ── Parse on upload ────────────────────────────────────────────────────
    if uploaded:
        # Track which files have been parsed to avoid re-parsing on every render
        file_keys = tuple(sorted(f.name + str(f.size) for f in uploaded))
        if st.session_state.get("_parsed_keys") != file_keys:
            frames, summaries = [], []
            prog = st.progress(0, text="Parsing files…")
            for idx, uf in enumerate(uploaded):
                df = parse_uploaded_file(uf, uf.name)
                if not df.is_empty():
                    frames.append(df)
                    good = df.filter(~pl.col("malformed")).height
                    bad  = df.filter( pl.col("malformed")).height
                    summaries.append({"file": uf.name,
                                      "rows": df.height,
                                      "version": df["version"][0],
                                      "app": df["app_name"][0],
                                      "malformed": bad})
                prog.progress((idx+1)/len(uploaded),
                              text=f"Parsed {idx+1}/{len(uploaded)}: {uf.name}")

            if frames:
                total = init_db_from_frames(frames)
                st.session_state["logs_loaded"]  = True
                st.session_state["_parsed_keys"] = file_keys
                st.session_state["_summaries"]   = summaries
                st.session_state["_total_rows"]  = total
                # Invalidate any cached agent that held the old DB
                for k in list(st.session_state.keys()):
                    if k.startswith("agent_"):
                        del st.session_state[k]
                prog.empty()
                st.rerun()
            else:
                prog.empty()
                st.warning("No parseable lines found in uploaded files.")

    # ── Parsed file chips ──────────────────────────────────────────────────
    if _db_ready():
        summaries = st.session_state.get("_summaries", [])
        total_r   = st.session_state.get("_total_rows", 0)
        st.success(f"✅ **{total_r:,}** log lines ready")
        chips = "".join(
            f"<span class='file-chip'>📄 {s['file']} "
            f"<span style='color:#3fb950'>{s['version']}</span> "
            f"· {s['rows']:,} lines"
            + (f" <span style='color:#ff8c00'>⚠ {s['malformed']} malformed</span>" if s["malformed"] else "")
            + "</span>"
            for s in summaries
        )
        st.markdown(chips, unsafe_allow_html=True)

        if st.button("🗑️ Clear & upload new files", use_container_width=True):
            for k in ["logs_loaded","_parsed_keys","_summaries","_total_rows","messages"]:
                st.session_state.pop(k, None)
            for k in [k for k in st.session_state if k.startswith("agent_")]:
                del st.session_state[k]
            if os.path.exists(TEMP_DB):
                os.remove(TEMP_DB)
            st.rerun()

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── Filters (only when data is loaded) ─────────────────────────────────
    if _db_ready():
        st.markdown("<p class='sidebar-label'>Filters</p>", unsafe_allow_html=True)
        apps = ["All"] + qdf("SELECT DISTINCT app_name FROM logs ORDER BY app_name")["app_name"].tolist()
        sel_app = st.selectbox("Application", apps, key="g_app")

        ver_sql = "SELECT DISTINCT version FROM logs" + \
                  (f" WHERE app_name='{sel_app}'" if sel_app != "All" else "") + \
                  " ORDER BY version"
        vers = ["All"] + qdf(ver_sql)["version"].tolist()
        sel_ver = st.selectbox("Version", vers, key="g_ver")

        sel_pri = st.multiselect("Priority", PRIORITY_ORDER,
                                  default=PRIORITY_ORDER, key="g_pri")
        sel_cat = st.multiselect("Category",
                                  ["Database","Authentication","Network/API","Infrastructure","General"],
                                  default=["Database","Authentication","Network/API","Infrastructure","General"],
                                  key="g_cat")
    else:
        sel_app = sel_ver = "All"
        sel_pri = PRIORITY_ORDER
        sel_cat = ["Database","Authentication","Network/API","Infrastructure","General"]

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── LLM settings ───────────────────────────────────────────────────────
    st.markdown("<p class='sidebar-label'>LLM Provider</p>", unsafe_allow_html=True)
    try:
        cfg_llm = json.load(open(os.path.join(os.path.dirname(__file__),"config.json")))["llm"]
        def_prov, def_model = cfg_llm.get("provider","groq"), cfg_llm.get("model","llama-3.3-70b-versatile")
    except Exception:
        def_prov, def_model = "groq", "llama-3.3-70b-versatile"

    sel_prov  = st.selectbox("Provider", list(PROVIDER_MODELS), key="prov",
                              index=list(PROVIDER_MODELS).index(def_prov))
    mdl_list  = PROVIDER_MODELS[sel_prov]
    sel_model = st.selectbox("Model", mdl_list, key="mdl",
                              index=mdl_list.index(def_model) if def_model in mdl_list else 0)
    env_map   = {"groq":"GROQ_API_KEY","gemini":"GOOGLE_API_KEY","openai":"OPENAI_API_KEY"}
    env_k     = env_map.get(sel_prov)
    if env_k:
        ok = bool(os.environ.get(env_k))
        st.caption(f"{'🟢' if ok else '🔴'} `{env_k}` {'set' if ok else '**not set**'}")

# ══════════════════════════════════════════════════════════════════════════════
# LANDING — no files uploaded yet
# ══════════════════════════════════════════════════════════════════════════════
if not _db_ready():
    st.markdown("# 🔍 AI Log Analyzer")
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown("""
<div class='upload-box'>
    <div style='font-size:3rem'>📂</div>
    <h3 style='color:#e6edf3; margin:12px 0 6px'>Upload your .log files to get started</h3>
    <p style='color:#8b949e'>Use the <strong>Upload Log Files</strong> panel in the sidebar.<br>
    Version is auto-detected from the filename — e.g. <code>app-v1.2.3.log</code><br><br>
    The app will instantly show you a full dashboard, AI root-cause analysis,<br>
    and a searchable log explorer. No database setup required.</p>
    <br>
    <p style='color:#8b949e; font-size:0.85rem'>
    No .log files handy?
    Run <code>python generate_mock_logs.py</code> in the project folder
    to create sample files, then upload from <code>mock_logs/</code>.</p>
</div>
""", unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# MAIN — data is loaded
# ══════════════════════════════════════════════════════════════════════════════
def _where(app, ver, pris, cats, search=""):
    c = ["malformed=FALSE"]
    if app  != "All":  c.append(f"app_name='{app}'")
    if ver  != "All":  c.append(f"version='{ver}'")
    if pris:
        c.append(f"priority IN ({','.join(repr(p) for p in pris)})")
    if cats:
        c.append(f"category IN ({','.join(repr(x) for x in cats)})")
    if search.strip():
        c.append(f"LOWER(message) LIKE LOWER('%{search.replace(chr(39),chr(39)*2)}%')")
    return "WHERE " + " AND ".join(c)

W = _where(sel_app, sel_ver, sel_pri, sel_cat)

# ── Page title ─────────────────────────────────────────────────────────────
title_parts = []
if sel_app != "All": title_parts.append(f"**{sel_app}**")
if sel_ver != "All": title_parts.append(f"version **{sel_ver}**")
st.markdown("# 🔍 AI Log Analyzer")
if title_parts:
    st.caption("Showing " + " · ".join(title_parts))
else:
    st.caption("Showing all uploaded logs")

tab_dash, tab_chat, tab_explore = st.tabs(["📊 Dashboard","💬 AI Analyst","🔍 Log Explorer"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
with tab_dash:

    # KPIs
    kpi = qdf(f"""
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN priority='P1' THEN 1 ELSE 0 END) AS p1,
               SUM(CASE WHEN priority='P2' THEN 1 ELSE 0 END) AS p2,
               SUM(CASE WHEN priority='P3' THEN 1 ELSE 0 END) AS p3,
               COUNT(DISTINCT app_name) AS services,
               COUNT(DISTINCT version)  AS versions
        FROM logs {W}
    """).iloc[0]

    c1,c2,c3,c4,c5 = st.columns(5)
    for col,(val,lbl,cls) in zip(
        [c1,c2,c3,c4,c5],
        [(f"{int(kpi['total']):,}", "Total Lines",     ""),
         (f"{int(kpi['p1']):,}",    "P1 Critical",     "p1"),
         (f"{int(kpi['p2']):,}",    "P2 High",         "p2"),
         (f"{int(kpi['p3']):,}",    "P3 Medium",       "p3"),
         (f"{int(kpi['services'])}",f"{int(kpi['versions'])} version(s)","")],
    ):
        col.markdown(
            f"<div class='kpi-card'>"
            f"<div class='kpi-value {cls}'>{val}</div>"
            f"<div class='kpi-label'>{lbl}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Row — Priority donut + Category bar
    cL, cR = st.columns(2)
    with cL:
        st.markdown("#### Priority Distribution")
        pri_df = qdf(f"SELECT priority, COUNT(*) AS cnt FROM logs {W} GROUP BY priority ORDER BY priority")
        if not pri_df.empty:
            fig = px.pie(pri_df, names="priority", values="cnt", hole=0.55,
                         color="priority", color_discrete_map=PRIORITY_COLORS)
            fig.update_traces(textposition="outside", textinfo="percent+label",
                              pull=[0.07 if p=="P1" else 0 for p in pri_df["priority"]])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9", height=300,
                              legend=dict(orientation="h",y=-0.15,xanchor="center",x=0.5),
                              margin=dict(t=0,b=0,l=0,r=0))
            st.plotly_chart(fig, use_container_width=True)

    with cR:
        st.markdown("#### Issues by Category")
        cat_df = qdf(f"SELECT category, priority, COUNT(*) AS cnt FROM logs {W} GROUP BY category, priority")
        if not cat_df.empty:
            fig = px.bar(cat_df, x="cnt", y="category", color="priority",
                         orientation="h", barmode="stack",
                         color_discrete_map=PRIORITY_COLORS,
                         category_orders={"priority":PRIORITY_ORDER})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9", height=300,
                              xaxis=dict(gridcolor="#30363d",title="Count"),
                              yaxis=dict(gridcolor="#30363d",title=""),
                              margin=dict(t=0,b=0,l=0,r=0))
            st.plotly_chart(fig, use_container_width=True)

    # Row — Timeline + Top components
    cTL, cComp = st.columns([3,2])
    with cTL:
        st.markdown("#### P1 + P2 Error Timeline (by Hour)")
        app_f  = f"AND app_name='{sel_app}'" if sel_app!="All" else ""
        ver_f  = f"AND version='{sel_ver}'"  if sel_ver!="All" else ""
        tl_df  = qdf(f"""
            SELECT STRFTIME(CAST(timestamp AS TIMESTAMP),'%Y-%m-%d %H:00') AS hour,
                   priority, COUNT(*) AS cnt
            FROM logs
            WHERE malformed=FALSE AND priority IN ('P1','P2') {app_f} {ver_f}
            GROUP BY hour, priority ORDER BY hour, priority
        """)
        if not tl_df.empty:
            fig = px.bar(tl_df, x="hour", y="cnt", color="priority", barmode="stack",
                         color_discrete_map=PRIORITY_COLORS,
                         category_orders={"priority":["P1","P2"]})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9", height=280,
                              xaxis=dict(gridcolor="#30363d",title="",tickangle=-30),
                              yaxis=dict(gridcolor="#30363d",title="Count"),
                              margin=dict(t=0,b=40,l=0,r=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No P1/P2 events found.")

    with cComp:
        st.markdown("#### Top Components (P1+P2)")
        comp_df = qdf(f"""
            SELECT component, COUNT(*) AS cnt
            FROM logs WHERE malformed=FALSE AND priority IN ('P1','P2') {app_f} {ver_f}
            GROUP BY component ORDER BY cnt DESC LIMIT 10
        """)
        if not comp_df.empty:
            fig = px.bar(comp_df.sort_values("cnt"), x="cnt", y="component",
                         orientation="h", color="cnt",
                         color_continuous_scale=["#3fb950","#ffd700","#ff8c00","#ff4b4b"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9", coloraxis_showscale=False, height=280,
                              xaxis=dict(gridcolor="#30363d",title="Error Count"),
                              yaxis=dict(gridcolor="#30363d",title=""),
                              margin=dict(t=0,b=0,l=0,r=0))
            st.plotly_chart(fig, use_container_width=True)

    # Version comparison
    if q_scalar("SELECT COUNT(DISTINCT version) FROM logs") > 1:
        st.markdown("#### Version Comparison — P1 + P2")
        ver_df = qdf(f"""
            SELECT app_name, version,
                   SUM(CASE WHEN priority='P1' THEN 1 ELSE 0 END) AS P1,
                   SUM(CASE WHEN priority='P2' THEN 1 ELSE 0 END) AS P2
            FROM logs WHERE malformed=FALSE
              {"AND app_name='"+sel_app+"'" if sel_app!="All" else ""}
            GROUP BY app_name, version ORDER BY app_name, version
        """)
        if not ver_df.empty:
            ver_df["label"] = ver_df["app_name"].str.split("-").str[0] + " " + ver_df["version"]
            melt = ver_df.melt(id_vars=["label"], value_vars=["P1","P2"],
                               var_name="priority", value_name="count")
            fig = px.bar(melt, x="label", y="count", color="priority", barmode="group",
                         color_discrete_map=PRIORITY_COLORS,
                         category_orders={"priority":["P1","P2"]})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c9d1d9", height=260,
                              xaxis=dict(gridcolor="#30363d",title=""),
                              yaxis=dict(gridcolor="#30363d",title="Count"),
                              margin=dict(t=0,b=0,l=0,r=0))
            st.plotly_chart(fig, use_container_width=True)

    # Recent critical events
    st.markdown("#### Recent Critical Events (P1)")
    crit = qdf(f"""
        SELECT timestamp, app_name, version, component, category, message
        FROM logs WHERE malformed=FALSE AND priority='P1'
          {"AND app_name='"+sel_app+"'" if sel_app!="All" else ""}
          {"AND version='"+sel_ver+"'"  if sel_ver!="All"  else ""}
        ORDER BY timestamp DESC LIMIT 15
    """)
    if not crit.empty:
        st.dataframe(crit, hide_index=True, use_container_width=True,
                     column_config={
                         "timestamp":st.column_config.TextColumn("Timestamp",width=180),
                         "app_name": st.column_config.TextColumn("Service",  width=130),
                         "version":  st.column_config.TextColumn("Version",  width=70),
                         "component":st.column_config.TextColumn("Component",width=140),
                         "category": st.column_config.TextColumn("Category", width=120),
                         "message":  st.column_config.TextColumn("Message"),
                     })
    else:
        st.info("No P1 events in the current filter.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — AI ANALYST CHATBOT
# ─────────────────────────────────────────────────────────────────────────────
with tab_chat:

    # ── Header strip ───────────────────────────────────────────────────────
    h1, h2 = st.columns([3, 1])
    with h1:
        ctx_parts = [p for p in [
            f"app=**{sel_app}**"     if sel_app != "All" else "",
            f"version=**{sel_ver}**" if sel_ver != "All" else "",
            f"model=**{sel_prov}/{sel_model}**",
        ] if p]
        st.caption(" · ".join(ctx_parts))
    with h2:
        db_n = int(q_scalar("SELECT COUNT(*) FROM logs WHERE malformed=FALSE"))
        st.caption(f"🗄️ {db_n:,} log lines loaded")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── Chat history ────────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg.get("sql_queries"):
                with st.expander(f"🔧 {len(msg['sql_queries'])} SQL quer{'y' if len(msg['sql_queries'])==1 else 'ies'} executed"):
                    for q in msg["sql_queries"]:
                        st.code(q, language="sql")

    # ── Suggested prompts (only on empty chat) ──────────────────────────────
    if not st.session_state.messages:
        st.markdown("#### 💡 Try asking:")
        suggestions = [
            ("🔴 P1 deep-dive",       "What are all P1 critical errors? Give a full root cause analysis."),
            ("🔐 Auth failures",       "Summarise every authentication failure and its likely impact."),
            ("🗄️ Database issues",    "Which database errors are causing cascading failures?"),
            ("📊 Version comparison", "Compare error rates and severity between the different versions."),
        ]
        bc = st.columns(2)
        for i, (lbl, prompt) in enumerate(suggestions):
            if bc[i % 2].button(lbl, use_container_width=True, key=f"sug_{i}"):
                st.session_state["_prefill"] = prompt
                st.rerun()

    # ── Input ───────────────────────────────────────────────────────────────
    prefill    = st.session_state.pop("_prefill", None)
    user_input = st.chat_input("Ask anything about your logs…") or prefill

    if user_input:
        # Append and show user message immediately
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(user_input)

        # Build context-aware prompt
        ctx_hint = ""
        if sel_app != "All": ctx_hint += f" for service '{sel_app}'"
        if sel_ver != "All": ctx_hint += f" version '{sel_ver}'"
        full_prompt = user_input + (f"\n\n[Focus on{ctx_hint}]" if ctx_hint else "")

        # Load / retrieve cached agent
        agent = get_agent(sel_prov, sel_model)

        with st.chat_message("assistant", avatar="🤖"):
            if agent is None:
                env_needed = {"groq":"GROQ_API_KEY","gemini":"GOOGLE_API_KEY","openai":"OPENAI_API_KEY"}
                ek  = env_needed.get(sel_prov)
                msg = (f"⚠️ Could not load **{sel_prov}** agent.\n\n"
                       + (f"Add `{ek}` to your `.env` file." if ek
                          else "Make sure Ollama is running: `ollama serve`"))
                st.markdown(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})

            else:
                # ── Invoke the agent ───────────────────────────────────────
                import time as _time
                unique_prompt = full_prompt + f"\n\n[req:{int(_time.time()*1000)}]"

                sql_queries  = []
                final_answer = ""
                rate_limited = False
                wait_time    = ""

                with st.spinner("🔍 Analysing your logs…"):
                    try:
                        result = agent.invoke({"input": unique_prompt})

                        final_answer = (
                            result.get("output")
                            or result.get("response")
                            or result.get("result")
                            or ""
                        ).strip()

                        for step in result.get("intermediate_steps", []):
                            action, _ = step
                            ti = getattr(action, "tool_input", {})
                            q  = (ti.get("query", "") if isinstance(ti, dict) else str(ti)).strip()
                            q  = q.strip("```sql").strip("```").strip()
                            if q.upper().startswith("SELECT") and q not in sql_queries:
                                sql_queries.append(q)

                    except Exception as exc:
                        err_str = str(exc)
                        if "429" in err_str or "rate_limit" in err_str.lower() or "tokens per day" in err_str.lower():
                            rate_limited = True
                            wait_time    = _parse_rate_limit_wait(err_str)
                        else:
                            final_answer = f"❌ **Agent error:** `{exc}`"

                # ── Rate limit hit — show helpful recovery UI ──────────────
                if rate_limited:
                    st.warning(
                        f"⚠️ **Daily token limit reached** for "
                        f"`{sel_prov} / {sel_model}`.\n\n"
                        f"The free tier resets in approximately **{wait_time}**.\n\n"
                        f"**Switch to a free alternative right now ↓**"
                    )
                    st.markdown("##### One-click alternatives:")
                    alt_cols = st.columns(3)
                    alternatives = [
                        ("groq",   "llama-3.1-8b-instant",
                         "⚡ Groq\nllama-3.1-8b-instant",
                         "Separate daily limit · Very fast"),
                        ("groq",   "mixtral-8x7b-32768",
                         "🔀 Groq\nmixtral-8x7b-32768",
                         "Separate daily limit · Strong"),
                        ("gemini", "gemini-2.0-flash",
                         "✨ Gemini\ngemini-2.0-flash",
                         "Completely separate free tier"),
                    ]
                    for col, (prov, mdl, label, note) in zip(alt_cols, alternatives):
                        if prov == sel_prov and mdl == sel_model:
                            continue   # skip the one that just failed
                        with col:
                            st.caption(note)
                            if st.button(label, use_container_width=True,
                                         key=f"rl_switch_{prov}_{mdl}"):
                                # Clear cached agent and switch provider/model
                                for k in [k for k in st.session_state if k.startswith("agent_")]:
                                    del st.session_state[k]
                                st.session_state["_switch_prov"]  = prov
                                st.session_state["_switch_model"] = mdl
                                st.rerun()

                    if not os.environ.get("GOOGLE_API_KEY"):
                        st.info(
                            "💡 **Gemini** needs a free API key: "
                            "[aistudio.google.com](https://aistudio.google.com) → "
                            "Get API key → add `GOOGLE_API_KEY=...` to your `.env` file"
                        )
                    final_answer = f"⚠️ Rate limit reached for `{sel_prov}/{sel_model}`. Wait ~{wait_time} or switch model above."

                # ── Normal answer render ───────────────────────────────────
                elif final_answer:
                    st.markdown(final_answer)
                else:
                    st.warning(
                        "The agent didn't return an answer. "
                        "Try rephrasing — e.g. *'How many ERROR logs are there?'*"
                    )
                    final_answer = "*(No answer — try rephrasing)*"

                if sql_queries:
                    with st.expander(
                        f"🔧 {len(sql_queries)} SQL quer{'y' if len(sql_queries)==1 else 'ies'} executed"
                    ):
                        for q in sql_queries:
                            st.code(q, language="sql")

                st.session_state.messages.append({
                    "role":        "assistant",
                    "content":     final_answer,
                    "sql_queries": sql_queries,
                })

    # ── Clear button ────────────────────────────────────────────────────────
    if st.session_state.messages:
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        if st.button("🗑️ Clear chat history"):
            st.session_state.messages = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — LOG EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
with tab_explore:
    st.markdown("#### Advanced Filters")
    f1,f2,f3 = st.columns([2,2,3])
    with f1:
        ex_lvl = st.multiselect("Log Level",
                                 ["DEBUG","INFO","WARN","ERROR","CRITICAL"],
                                 default=["WARN","ERROR","CRITICAL"], key="ex_lvl")
    with f2:
        ex_mal = st.radio("Malformed lines",
                           ["Exclude","Include","Only malformed"],
                           horizontal=True, key="ex_mal")
    with f3:
        ex_search = st.text_input("🔎 Search message", key="ex_search",
                                   placeholder="e.g. connection pool, jwt, timeout")

    ex_c = []
    if sel_app!="All":  ex_c.append(f"app_name='{sel_app}'")
    if sel_ver!="All":  ex_c.append(f"version='{sel_ver}'")
    if sel_pri:         ex_c.append(f"priority IN ({','.join(repr(p) for p in sel_pri)})")
    if sel_cat:         ex_c.append(f"category IN ({','.join(repr(c) for c in sel_cat)})")
    if ex_lvl:          ex_c.append(f"level IN ({','.join(repr(l) for l in ex_lvl)})")
    if ex_mal == "Exclude":          ex_c.append("malformed=FALSE")
    elif ex_mal == "Only malformed": ex_c.append("malformed=TRUE")
    if ex_search.strip():
        ex_c.append(f"LOWER(message) LIKE LOWER('%{ex_search.replace(chr(39),chr(39)*2)}%')")
    ex_where = ("WHERE " + " AND ".join(ex_c)) if ex_c else ""

    total_ex = int(q_scalar(f"SELECT COUNT(*) FROM logs {ex_where}"))
    st.markdown(f"**{total_ex:,}** rows match")

    PAGE_SZ = 200
    max_pg  = max(1,(total_ex + PAGE_SZ - 1)//PAGE_SZ)
    page    = st.number_input("Page", 1, max_pg, 1, key="ex_page")
    off     = (page-1)*PAGE_SZ

    ex_df = qdf(f"""
        SELECT timestamp, app_name, version, level, priority,
               category, component, message
        FROM logs {ex_where}
        ORDER BY timestamp DESC
        LIMIT {PAGE_SZ} OFFSET {off}
    """)

    if not ex_df.empty:
        def _pc(v):
            return f"color:{PRIORITY_COLORS.get(v,'#c9d1d9')}"
        st.dataframe(
            ex_df.style.map(_pc, subset=["priority"]),
            hide_index=True, use_container_width=True, height=460,
            column_config={
                "timestamp":st.column_config.TextColumn("Timestamp",width=175),
                "app_name": st.column_config.TextColumn("Service",  width=130),
                "version":  st.column_config.TextColumn("Version",  width=70),
                "level":    st.column_config.TextColumn("Level",    width=75),
                "priority": st.column_config.TextColumn("Priority", width=75),
                "category": st.column_config.TextColumn("Category", width=115),
                "component":st.column_config.TextColumn("Component",width=140),
                "message":  st.column_config.TextColumn("Message"),
            },
        )
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dl1, dl2 = st.columns(2)
        dl1.download_button("⬇️ Download this page (CSV)",
                             data=ex_df.to_csv(index=False),
                             file_name=f"logs_page_{ts}.csv", mime="text/csv")
        if total_ex <= 100_000:
            full = qdf(f"SELECT timestamp,app_name,version,level,priority,category,component,message FROM logs {ex_where} ORDER BY timestamp DESC")
            dl2.download_button(f"⬇️ Download all {total_ex:,} rows (CSV)",
                                data=full.to_csv(index=False),
                                file_name=f"logs_full_{ts}.csv", mime="text/csv")
        else:
            dl2.caption(f"Dataset too large ({total_ex:,} rows) for full download in browser.")
    else:
        st.info("No rows match the current filters.")
