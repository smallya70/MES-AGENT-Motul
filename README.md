# MES AI Agent — Motul

> **AI-powered decision-support layer for manufacturing operations at Motul**

MES AI Agent is an AI decision-support layer built on top of MES-style manufacturing data. It combines deterministic operational analytics with an LLM-powered orchestration layer to help manufacturing teams understand machine performance, downtime drivers, bottlenecks, schedule risk, root causes, and recommended actions.

The project is designed for practical operations use: business logic stays explicit and testable in Python, while the AI layer is used to interpret questions, call the right analysis tools, and present findings in a clear business-facing format.

---

## Dashboard Preview

![MES AI Agent Dashboard](docs/dashboard.png)

---

## Project Overview

Manufacturing teams often have MES data available, but turning raw machine logs and production orders into operational decisions still requires manual analysis. MES AI Agent addresses that gap by providing:

- Deterministic analysis modules for utilization, downtime, bottlenecks, root causes, actions, and confidence scoring
- A LangChain-based agent that translates natural-language questions into tool calls
- A Streamlit dashboard for interactive analysis, uploads, and business-friendly reporting
- A modular codebase suitable for demos, prototypes, and internal operational decision-support workflows

This repository is intended to demonstrate how AI can sit on top of structured manufacturing data as a decision-support layer, rather than replacing the core MES itself.

## Problem Statement

Manufacturing organizations frequently face a common challenge: the data exists, but the decision path is fragmented.

Typical questions such as these are still time-consuming to answer:

- Which machines are underperforming?
- Where is downtime concentrated?
- Which work centers are becoming bottlenecks?
- Which orders are at risk of delay?
- What is the likely root cause, and what action should operations take next?

MES AI Agent is built to reduce that gap by combining rules-based analytics with AI-assisted interaction. The goal is not autonomous control. The goal is faster, more explainable operational insight for planners, supervisors, and manufacturing leaders.

## Current Features

- Machine utilization analysis with machine metadata and order context
- Downtime summary by machine with event-level aggregation
- Bottleneck ranking with bottleneck scoring and reasons
- Schedule-risk analysis for production orders
- Deterministic root-cause analysis for machine and order delays
- Deterministic action recommendation engine for operational follow-up
- Confidence scoring for analysis outputs based on source completeness and consistency
- LangChain agent with tool-based orchestration over MES analytics
- Streamlit dashboard with chat, KPI summaries, uploads, and trace visibility
- CSV and XLSX upload support for machines, machine logs, and production orders
- Logging and error-handling improvements so one failed analysis does not crash the full app
- Automated unit tests for core analysis and agent integration paths

## Architecture Overview

The system follows a deliberate split between deterministic analytics and AI orchestration.

### 1. Data Layer

- Raw MES-style datasets are loaded from `data/raw/`
- Uploaded CSV/XLSX files can temporarily override the default datasets in the dashboard
- Column validation ensures required schema is present before analysis begins

### 2. Deterministic Analytics Layer

- Python modules in `src/analysis/` compute operational metrics and business logic
- These modules produce repeatable outputs for utilization, downtime, bottlenecks, root causes, actions, and confidence
- This layer is designed to remain testable, explainable, and independent of the LLM

### 3. AI Orchestration Layer

- The LangChain agent in `src/agents/mes_agent.py` interprets user questions
- The LLM selects and calls approved tools backed by deterministic Python functions
- The agent returns structured, business-readable answers instead of raw calculations

### 4. Presentation Layer

- Streamlit in `dashboard/mes_agent_app.py` provides the interactive UI
- Users can upload data, inspect KPIs, review bottlenecks and risks, and ask natural-language questions
- Clean error handling prevents a single failing module from breaking the entire interface

## Folder Structure

```text
mes-ai-agent/
├── README.md
├── requirements.txt
├── config/
├── dashboard/
│   └── mes_agent_app.py
├── data/
│   ├── processed/
│   └── raw/
│       ├── machine_logs.csv
│       ├── machines.csv
│       ├── production_orders.csv
│       └── README.md
├── notebooks/
├── src/
│   ├── agents/
│   │   └── mes_agent.py
│   ├── analysis/
│   │   ├── action_recommendations.py
│   │   ├── confidence_score.py
│   │   ├── decision_support.py
│   │   ├── machine_utilization.py
│   │   └── root_cause_analysis.py
│   ├── data_loader/
│   │   └── load_mes_data.py
│   └── tools/
│       └── logging_utils.py
└── tests/
	├── test_action_recommendations.py
	├── test_confidence_score.py
	├── test_decision_support.py
	├── test_machine_utilization.py
	├── test_mes_agent.py
	└── test_root_cause_analysis.py
```

## Setup Instructions

### Prerequisites

- Python 3.11+ recommended
- An OpenAI API key for the agent experience
- A virtual environment for dependency isolation

### 1. Clone the repository

```powershell
git clone https://github.com/smallya70/MES-AGENT-Motul.git
cd MES-AGENT-Motul
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Set the OpenAI API key

PowerShell for the current session:

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

Persist for future sessions on Windows:

```powershell
setx OPENAI_API_KEY "your-api-key"
```

### 5. Optional: run the test suite

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

## How to Run the Agent

Run the CLI agent from the repository root:

```powershell
python src/agents/mes_agent.py "Which machine is underperforming?"
```

Optional model selection:

```powershell
python src/agents/mes_agent.py "Why is production slowing down this week?" --model gpt-4o-mini
```

## How to Run Streamlit

Launch the dashboard from the repository root:

```powershell
streamlit run dashboard/mes_agent_app.py
```

Or use the PowerShell helpers from the repository root:

```powershell
.\start-mes-agent.ps1
.\stop-mes-agent.ps1
```

Optional custom port:

```powershell
.\start-mes-agent.ps1 -Port 8502
```

Optional status check:

```powershell
.\mes-agent.ps1 status
```

After startup, Streamlit will usually be available at:

- `http://localhost:8501`

Notes:

- The dashboard can run on the sample files in `data/raw/`
- Users can upload `machines`, `machine_logs`, and `production_orders` files in either CSV or XLSX format
- When all required uploads are present, the app uses the uploaded in-memory data instead of the default sample files

## Sample Questions for the Agent

- Which machine is currently underperforming?
- What is the downtime summary by machine?
- Which machines are acting as bottlenecks?
- Which production orders are at risk of delay?
- Why is production slowing down?
- What is the likely root cause for the worst-performing machine?
- What action should the operations team take first?
- Which orders should be rescheduled to reduce delivery risk?
- Where should maintenance attention be prioritized?
- How confident is the system in the current analysis?

## Example Use Cases

- Daily operations review for supervisors and planners
- Bottleneck monitoring for production meetings
- Schedule-risk visibility for manufacturing leadership
- Pilot AI copilot for MES-style datasets in internal innovation programs
- Decision-support demonstrations for digital manufacturing and Industry 4.0 initiatives

## Future Roadmap

- ERP and live MES connector support
- Near-real-time streaming analysis instead of file-based inputs
- Richer confidence scoring surfaced directly in the dashboard and agent responses
- Role-based views for planners, supervisors, and plant managers
- Historical trend visualizations and forecast-based delay prediction
- Scenario simulation for alternate machine assignment and rescheduling
- Integration with maintenance workflows and escalation logic
- Exportable reports for shift meetings and leadership reviews

## Positioning

MES AI Agent should be understood as an AI decision-support layer on top of MES-style data.

It is not a replacement for an MES platform, APS system, or ERP. Instead, it provides an additional intelligence layer that helps teams interpret operational signals faster, ask natural-language questions over manufacturing data, and move from raw events to recommended action more efficiently.

## License

Add the appropriate license for your organization or intended distribution model before public release.
