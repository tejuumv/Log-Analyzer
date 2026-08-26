# AI Log Analyzer

AI Log Analyzer is a Streamlit-based application for ingesting application logs, classifying their severity and category, and querying them with an LLM-powered agent to find root causes, high-risk issues, and suggested remediation steps.

The project is designed for operational debugging and incident analysis, with support for multiple services, versioned log sets, and provider-based LLM backends such as Groq, Ollama, Gemini, and OpenAI.

## Features

- Upload and parse log files directly in the browser
- Detect malformed log entries without failing the ingestion flow
- Tag logs with:
  - severity/priority: P1 to P4
  - category: Database, Authentication, Network/API, Infrastructure, General
- Store structured logs in DuckDB for fast SQL-based queries
- Ask natural-language questions about incidents using a LangChain agent
- Compare logs by service and application version
- Generate or inspect realistic mock logs for multiple services

## Project Architecture

- `app.py` — Streamlit dashboard and UI
- `bot_agent.py` — LLM agent, tool setup, provider configuration, SQL query executor
- `parser.py` — parsing and transformation layer for raw log files
- `generate_mock_logs.py` — creates mock log data for local testing
- `config.json` — default app configuration and model/provider settings
- `mock_logs/` — sample logs grouped by service and version
- `requirements.txt` — Python dependencies

## Tech Stack

- Streamlit for the web UI
- Polars for fast log parsing and transformation
- DuckDB for embedded log analytics
- LangChain + provider-specific LLM clients for AI-driven investigation
- Plotly and Pandas for analytics presentation

## Prerequisites

- Python 3.10+
- A virtual environment is recommended
- Optional API keys depending on your chosen LLM provider:
  - `GROQ_API_KEY`
  - `GOOGLE_API_KEY`
  - `OPENAI_API_KEY`
- If using local inference, install and run Ollama and pull a model such as `qwen2.5:7b`

## Setup

1. Clone the repository.
2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables if using cloud LLM providers:

   ```bash
   export GROQ_API_KEY="your_key_here"
   # or
   export GOOGLE_API_KEY="your_key_here"
   # or
   export OPENAI_API_KEY="your_key_here"
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

## Running the App

Once the app is running, open the local Streamlit URL in your browser and use the interface to:

- upload log files
- inspect parsed data
- filter by app, version, priority, and category
- ask questions about the logs with the AI agent

## Generating Sample Logs

The project includes mock logs representing several services and versions. To regenerate them:

```bash
python generate_mock_logs.py
```

This creates sample data under:

- `mock_logs/payment-service/v1.2.3/`
- `mock_logs/payment-service/v1.3.0/`
- `mock_logs/auth-service/v2.0.1/`
- `mock_logs/api-gateway/v3.1.0/`

## Supported LLM Providers

The agent in `bot_agent.py` supports:

- Groq
- Ollama
- Gemini
- OpenAI

The default configuration in `config.json` points to Groq with the `llama-3.3-70b-versatile` model.

## How It Works

1. Raw log files are parsed and normalized.
2. Each line is assigned a priority and category.
3. Structured records are written into DuckDB.
4. The AI agent queries the database using SQL through a purpose-built tool.
5. The model summarizes incidents and recommends likely root causes and remediation steps.

## Example Use Cases

- Investigating production errors across multiple service versions
- Identifying the most frequent error patterns by component
- Reviewing auth, API, or database-related failures
- Diagnosing root cause chains after incidents or deployment regressions

## Notes

- The database and generated artifacts are local to the project and can be rebuilt as needed.
- The agent is designed to use SQL for structured analysis before producing a human-readable summary.
- This project is intended for experimentation, debugging workflows, and operational log triage.

## License

This project is provided as a source example for log analysis and AI-assisted debugging workflows.
