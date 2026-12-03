# DevMind AI

**Write Smarter. Debug Faster. Build Better.**

A local intelligent software development assistant combining a coding LLM, retrieval-augmented generation (RAG), and lightweight rule-based static analysis. Built with Python, Ollama and Gradio, with an initial focus on C#, .NET and SQL Server.

**Release status:** v1.0.0-beta — educational prototype, not a production security scanner.

## Features

| Area | Capabilities |
| --- | --- |
| Developer Workspace | Configurable LLM, RAG and static analysis; streamed reports |
| Developer Modules | Nine specialized developer tools |
| File Analysis | Upload, extension-based language detection, source preview and tracked analysis |
| Local RAG | Seven demo knowledge documents, 768-dimensional embeddings, NumPy cosine similarity, source references |
| Static analysis | Six regex-based rules for selected code-quality, architecture, SQL and security issues |
| Backend utilities | Knowledge management, Markdown/Text/JSON report export, analytics history and Matplotlib charts |

The current browser UI has three tabs. Knowledge management, report export and analytics visualization are available as Python functions, not separate browser tabs yet.

### Nine developer tools

1. Smart Code Review
2. Intelligent Debugging
3. Security Analysis
4. SQL Assistant
5. Code Refactoring
6. Unit Test Generation
7. Automatic Documentation
8. Git Assistant
9. JSON & API Analysis

## Architecture

```mermaid
flowchart TD
    A[Developer input] --> B[Gradio workspace]
    B --> C[Static rules]
    B --> D[Local RAG retrieval]
    D --> E[Nomic Embed Text]
    E --> F[NumPy vector search]
    C --> G[Context augmentation]
    F --> G
    B --> G
    G --> H[Qwen2.5-Coder 7B via Ollama]
    H --> I[Streamed report and sources]
    I --> J[Local analytics]
```

Specialized tools can also call the LLM directly; JSON validation uses Python without an LLM. Uploaded code is treated as text and is not executed.

## Setup

Requirements: Python 3.11 recommended, [Ollama](https://ollama.com/download), sufficient disk space and RAM for the local models. A CPU-only configuration is included; inference can take minutes.

From the repository folder, in an activated Python environment:

```bash
python -m pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text:latest
python app.py
```

If Ollama is not running, start the Ollama application or run `ollama serve` in a separate terminal. Open **http://127.0.0.1:7862**. The app binds to loopback and does not create a public Gradio share link. The first RAG request builds the local vector index; subsequent requests reuse it while the knowledge base is unchanged.

Alternatively, run `jupyter notebook` from the repository folder, open `DevMind_AI.ipynb`, choose the Python environment with the installed dependencies, and run cells in order. The last cell starts the same interface. Do not run both launch methods at once.

## Quick demo

- **JSON validation:** Developer Modules → JSON & API Analysis → JSON Validation. Try `{"project":"DevMind AI",}` to see a syntax error without running a model.
- **Security review:** File Analysis → upload `sample_files/UserRepository.cs` → Security Analysis. The file contains deliberately insecure synthetic code and a fake password, not a real credential.
- **SQL optimization:** Developer Workspace → SQL → SQL Optimization. Use `sample_files/OrdersQuery.sql`. Inspect the date-range recommendation and retrieved sources; verify results against your actual schema and execution plan.

## Project structure

```text
DevMind-AI/
├── app.py                  # Runnable Gradio application
├── DevMind_AI.ipynb        # Clean, sequential development notebook
├── requirements.txt       # Python dependencies
├── knowledge_base/         # Seven synthetic/reference documents
├── sample_files/           # Four demonstration code files
├── tests/                 # Local smoke tests
├── .gitignore
└── README.md
```

`rag_index/`, `analytics/` and `reports/` are local runtime directories excluded from Git. Do not commit proprietary documents, real credentials, private code or report outputs. Editing already tracked demo documents requires care even with `.gitignore`.

## Backend usage

```python
import app
print(app.get_knowledge_base_stats())
print(app.get_analytics_summary())
# After adding or modifying a document:
# app.rebuild_knowledge_index()
# Export an actual report:
# app.export_analysis_report(report_text, report_format="JSON")
```

Run offline smoke tests (no model downloads or inference required once Python dependencies are installed):

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Generated code is not compiled or executed. Review suggestions and test them independently.
- Regex rules can miss issues and produce false positives; they are not comprehensive security analysis.
- RAG references show retrieved documents, not proof that each generated claim is correct. The similarity threshold is experimental.
- Upload limit is 1 MB, with a separate 4,000-character analysis limit; context length is approximate.
- The local model is configured with a 4,096-token context and 1,024-token output budget. Long prompts may be truncated.
- Analytics counts rule-based findings, not all LLM findings. Tracking currently covers advanced workspace and file analysis, not every specialized tool.
- Single-user local prototype; no authentication or production deployment hardening.
- The original development tests observed roughly 80–198 seconds for two different analyses on a CPU-only machine; these are not controlled benchmark results.

## Technology

Python · Ollama · Qwen2.5-Coder 7B · Nomic Embed Text · Gradio 6 · NumPy · Pandas · Matplotlib · Jupyter

## Roadmap

Knowledge/report/analytics browser tabs, stronger context budgeting, structured analysis metadata, controlled comparative evaluation, and broader automated tests.

Model weights are downloaded separately from their providers. No license for this repository has been selected yet.
