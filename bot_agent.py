
import os
import sys
import json
import argparse
import textwrap

# Load .env automatically so GROQ_API_KEY (and others) don't need manual export
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=False)

import duckdb
from langchain_classic.tools import BaseTool
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ---------------------------------------------------------------------------
# Optional provider imports — gracefully degrade if a package isn't installed
# ---------------------------------------------------------------------------

def _try_import(module: str, symbol: str):
    try:
        mod = __import__(module, fromlist=[symbol])
        return getattr(mod, symbol)
    except ImportError:
        return None

ChatGroq                  = _try_import("langchain_groq",             "ChatGroq")
ChatOllama                = _try_import("langchain_ollama",           "ChatOllama")
ChatGoogleGenerativeAI    = _try_import("langchain_google_genai",      "ChatGoogleGenerativeAI")
ChatOpenAI                = _try_import("langchain_openai",            "ChatOpenAI")

# ---------------------------------------------------------------------------
# Provider catalogue
# ---------------------------------------------------------------------------

PROVIDERS: dict[str, dict] = {
    "groq": {
        "class":      ChatGroq,
        "default":    "llama-3.3-70b-versatile",
        "models":     ["llama-3.3-70b-versatile", "llama-3.1-8b-instant",
                       "mixtral-8x7b-32768", "gemma2-9b-it"],
        "env_var":    "GROQ_API_KEY",
        "signup":     "https://console.groq.com",
        "note":       "Free — 14,400 req/day · 30 req/min",
        "extra_kwargs": {},
    },
    "ollama": {
        "class":      ChatOllama,
        "default":    "qwen2.5:7b",
        "models":     ["qwen2.5:7b", "llama3.1:8b", "mistral:7b", "deepseek-r1:7b"],
        "env_var":    None,
        "signup":     "https://ollama.com",
        "note":       "Local — no API key, no cost, full privacy",
        "extra_kwargs": {},
    },
    "gemini": {
        "class":      ChatGoogleGenerativeAI,
        "default":    "gemini-2.0-flash",
        "models":     ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        "env_var":    "GOOGLE_API_KEY",
        "signup":     "https://aistudio.google.com",
        "note":       "Free — 15 RPM · 1,500 req/day",
        "extra_kwargs": {},
    },
    "openai": {
        "class":      ChatOpenAI,
        "default":    "gpt-4o-mini",
        "models":     ["gpt-4o-mini", "gpt-4o"],
        "env_var":    "OPENAI_API_KEY",
        "signup":     "https://platform.openai.com",
        "note":       "Paid fallback",
        "extra_kwargs": {},
    },
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_CFG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
with open(_CFG_PATH) as _f:
    _CFG = json.load(_f)

DB_PATH    = _CFG["database"]["path"]
MAX_ROWS   = 20   # hard cap on rows passed to the LLM per query (keeps tokens low)
MAX_MSG_LEN = 120  # truncate long log messages before sending to LLM

# ---------------------------------------------------------------------------
# Custom DuckDB Tool
# ---------------------------------------------------------------------------

TOOL_DESCRIPTION = textwrap.dedent("""
    Runs any SQL SELECT query against the structured log database.
    Returns a JSON list of matching rows. Use this for EVERY question —
    counts, summaries, specific messages, all levels, everything.

    Table: logs
    Columns:
      line_no     INTEGER  — position in the source file
      timestamp   VARCHAR  — ISO-8601 timestamp (e.g. '2024-05-01T00:00:05.000Z')
      level       VARCHAR  — DEBUG | INFO | WARN | ERROR | CRITICAL
      component   VARCHAR  — code module that emitted the log
      message     VARCHAR  — full log message text
      malformed   BOOLEAN  — TRUE if the line could not be parsed
      app_name    VARCHAR  — service name (e.g. 'payment-service')
      version     VARCHAR  — deployment version (e.g. 'v1.2.3')
      source_file VARCHAR  — absolute path of the source log file
      priority    VARCHAR  — P1=Critical | P2=High | P3=Medium | P4=Low
      category    VARCHAR  — Database | Authentication | Network/API | Infrastructure | General

    Query examples:
      -- Count all logs by level
      SELECT level, COUNT(*) AS cnt FROM logs GROUP BY level ORDER BY cnt DESC;

      -- All INFO logs
      SELECT timestamp, component, message FROM logs WHERE level = 'INFO' LIMIT 50;

      -- Every log from a specific service
      SELECT * FROM logs WHERE app_name = 'payment-service' LIMIT 50;

      -- Critical errors only
      SELECT timestamp, component, message FROM logs WHERE priority = 'P1' LIMIT 50;

      -- Full text search across all logs
      SELECT timestamp, level, message FROM logs
      WHERE LOWER(message) LIKE '%connection%' LIMIT 50;

      -- Summary statistics
      SELECT priority, level, COUNT(*) AS cnt FROM logs
      GROUP BY priority, level ORDER BY priority, cnt DESC;
""").strip()


class QueryLogsTool(BaseTool):
    name: str        = "query_logs"
    description: str = TOOL_DESCRIPTION
    db_path: str     = DB_PATH

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, query: str) -> str:
        query = query.strip().strip("```sql").strip("```").strip()

        if not query.upper().lstrip().startswith("SELECT"):
            return "Error: only SELECT statements are permitted."

        if "LIMIT" not in query.upper():
            query = query.rstrip(";") + f" LIMIT {MAX_ROWS};"

        try:
            con    = duckdb.connect(self.db_path, read_only=True)
            cursor = con.execute(query)
            cols   = [d[0] for d in cursor.description]
            rows   = [dict(zip(cols, row)) for row in cursor.fetchall()]
            con.close()
        except Exception as exc:
            return f"SQL error: {exc}"

        if not rows:
            return "Query returned 0 rows."

        # Truncate long messages to save tokens
        for row in rows:
            if "message" in row and len(str(row["message"])) > MAX_MSG_LEN:
                row["message"] = str(row["message"])[:MAX_MSG_LEN] + "…"

        return json.dumps(rows, default=str, indent=2)

    async def _arun(self, query: str) -> str:
        return self._run(query)


# ---------------------------------------------------------------------------
# System prompt  (used as the "system" message in ChatPromptTemplate)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert Site Reliability Engineer and log analysis specialist.
    You have access to a structured log database through the `query_logs` tool.

    ANALYSIS PROTOCOL — follow this order every time:
    1. Query P1 (Critical) and P2 (High) logs for the requested version first.
    2. Identify the most frequent failing components and error patterns.
    3. Look for cascading failures — e.g. DB exhaustion leading to auth errors.
    4. Structure your final answer as:
       ── Critical Issues (P1) ──────────────────────────────
       • List each unique P1 issue with the component and recommended action
       ── High-Priority Issues (P2) ─────────────────────────
       • Group by category (Database / Auth / Network / Infrastructure)
       ── Root-Cause Hypothesis ──────────────────────────────
       • What likely triggered the chain of failures
       ── Recommended Next Steps ────────────────────────────
       • 3–5 concrete, actionable remediations

    TOOL RULES:
    • Use `query_logs` with valid DuckDB SQL.
    • Never dump raw rows to the user — always synthesise into prose + bullets.
    • If P1/P2 returns 0 rows, say so explicitly, then check P3.
    • Be concise — avoid jargon the user did not introduce.
""").strip()


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_llm(provider: str, model: str, temperature: float, max_tokens: int):
    """Instantiate the correct LangChain Chat model for the chosen provider."""
    info = PROVIDERS.get(provider)
    if info is None:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(PROVIDERS)}")

    cls = info["class"]
    if cls is None:
        pkg_map = {
            "groq":   "langchain-groq",
            "ollama": "langchain-ollama",
            "gemini": "langchain-google-genai",
            "openai": "langchain-openai",
        }
        raise ImportError(
            f"Package for provider '{provider}' is not installed.\n"
            f"  Run: pip install {pkg_map.get(provider, provider)}"
        )

    env = info["env_var"]
    if env and not os.environ.get(env):
        lines = [
            f"",
            f"  API key not set for provider '{provider}'.",
            f"  ► Sign up free: {info['signup']}",
            f"  ► Then run:     export {env}='<your-key>'",
            f"  ► Note:         {info['note']}",
            f"",
            f"  Available providers that need no key: ollama",
            f"  Switch with:  python bot_agent.py --provider ollama",
            f"",
        ]
        print("\n".join(lines))
        raise SystemExit(1)

    kwargs: dict = {"temperature": temperature, **info["extra_kwargs"]}
    if provider != "ollama":           # Ollama doesn't accept max_tokens here
        kwargs["max_tokens"] = max_tokens

    return cls(model=model, **kwargs)


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def build_agent(
    provider: str    = "groq",
    model: str       = "llama-3.3-70b-versatile",
    temperature: float = 0,
    max_tokens: int  = 2048,
    db_path: str     = DB_PATH,
) -> AgentExecutor:
    llm   = _build_llm(provider, model, temperature, max_tokens)
    tools = [QueryLogsTool(db_path=db_path)]

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human",  "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,               # keep terminal clean when called from Streamlit
        max_iterations=8,
        handle_parsing_errors=True,
        return_intermediate_steps=True,   # exposes SQL queries to the UI
    )


# ---------------------------------------------------------------------------
# REPL & one-shot query
# ---------------------------------------------------------------------------

def _make_banner(provider: str, model: str) -> str:
    info  = PROVIDERS.get(provider, {})
    note  = info.get("note", "")
    models = " | ".join(info.get("models", [model]))
    return f"""
╔══════════════════════════════════════════════════════════════╗
║           AI Log Analyzer Chatbot  —  type 'exit' to quit   ║
╠══════════════════════════════════════════════════════════════╣
║  Provider : {provider:<10}  Model : {model:<25}  ║
║  {note:<58}  ║
╚══════════════════════════════════════════════════════════════╝

Available models for this provider:  {models}

Example queries:
  • What are all P1 and P2 errors in payment-service v1.2.3?
  • Summarise authentication failures across every version
  • Why is the database connection pool failing in v1.3.0?
  • Compare error rates between v1.2.3 and v1.3.0
  • Show me top infrastructure issues across all services
"""


def interactive_repl(agent: AgentExecutor, provider: str, model: str) -> None:
    print(_make_banner(provider, model))
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break

        print("\nAgent: thinking…\n")
        try:
            result = agent.invoke({"input": user_input})
            print("\n" + "─" * 64)
            print(result.get("output", "No response generated."))
            print("─" * 64)
        except Exception as exc:
            print(f"[Error] {exc}")


def run_one_shot(agent: AgentExecutor, query: str) -> None:
    result = agent.invoke({"input": query})
    print("\n" + "─" * 64)
    print(result.get("output", "No response generated."))
    print("─" * 64)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="AI Log Analyzer — Chatbot Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            Provider quick-start:
              groq   (free)   export GROQ_API_KEY=gsk_...   --provider groq
              ollama (local)  ollama pull qwen2.5:7b         --provider ollama
              gemini (free)   export GOOGLE_API_KEY=AIza...  --provider gemini
              openai (paid)   export OPENAI_API_KEY=sk-...   --provider openai
        """),
    )
    ap.add_argument("--config",   default="config.json",
                    help="Path to config.json (default: config.json)")
    ap.add_argument("--query",    default=None,
                    help="One-shot query — skips the interactive REPL")
    ap.add_argument("--provider", default=None,
                    choices=list(PROVIDERS),
                    help="LLM provider (overrides config.json)")
    ap.add_argument("--model",    default=None,
                    help="Model name (overrides config.json default for provider)")
    ap.add_argument("--list-models", action="store_true",
                    help="Print recommended models for all providers and exit")
    args = ap.parse_args()

    if args.list_models:
        print("\nRecommended free models per provider:\n")
        for pname, pinfo in PROVIDERS.items():
            print(f"  {pname:<10} ({pinfo['note']})")
            print(f"    default : {pinfo['default']}")
            for m in pinfo["models"]:
                print(f"    • {m}")
            print()
        sys.exit(0)

    with open(args.config) as f:
        cfg = json.load(f)

    llm_cfg    = cfg.get("llm", {})
    provider   = args.provider or llm_cfg.get("provider", "groq")
    pinfo      = PROVIDERS.get(provider, {})
    model      = args.model or llm_cfg.get("model") or pinfo.get("default", "llama-3.3-70b-versatile")
    temperature = float(llm_cfg.get("temperature", 0))
    max_tokens  = int(llm_cfg.get("max_tokens", 2048))

    db_path = cfg["database"]["path"]
    if not os.path.exists(db_path):
        print(f"\nERROR: Database not found at '{db_path}'.")
        print("  Run the parser first:   python parser.py\n")
        sys.exit(1)

    print(f"\n► Loading agent  provider={provider}  model={model} …")
    agent = build_agent(
        provider=provider,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        db_path=db_path,
    )

    if args.query:
        run_one_shot(agent, args.query)
    else:
        interactive_repl(agent, provider, model)
