# Project 04: Enterprise RAG Application

## Project objective
Build and study a Retrieval Augmented Generation pipeline that loads business documents, prepares searchable chunks, retrieves supporting evidence, and validates generated answers.

## Business problem
Users need answers grounded in organizational documents, with evidence retrieval and validation to reduce unsupported claims.

## Concepts learned
Document loading, text processing, chunking, embeddings, vector search, retrieval diagnostics, evidence matching, claim extraction and validation, NLI-based validation, and evaluation with pytest.

## Architecture
`Documents -> loaders and text processor -> embeddings and ChromaDB -> retrieval -> RAG and evidence validation`. The `app/ingestion`, `app/embeddings`, `app/retrieval`, `app/rag`, and `app/llm` packages hold the pipeline components. Several retrieval and validation experiments are also included.

## Technologies
Python, FastAPI/Pydantic dependencies, ChromaDB, Ollama, pypdf, python-docx, and pytest. Python 3.10 and Ollama are described by the existing project notes.

## Implementation
The source includes document loaders, ingestion and embedding services, ChromaDB retrieval, RAG response generation, evidence and claim validation, and a broad pytest suite. The current `docs/` directory is empty, and the source tree does not contain a FastAPI application entry point even though the earlier README roadmap mentions API integration.

## Installation
Use Python 3.10 or later. Create and activate a virtual environment, then install the dependencies:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Keep local credentials in `.env`. Run Ollama locally if using the LLM-backed components. The checked-in leave and payroll policy documents are synthetic demo fixtures. Do not replace them with real employee or payroll records.

## Execution
No complete application entry point is present in the current source tree, so this repository does not yet have a supported server launch command. The current implementation can be exercised through its Python services and automated tests. A documented API/server entry point is a future enhancement.

## Testing and validation
Run `python -m pytest` from the project directory. The suite covers document loading, ingestion, embeddings, retrieval, RAG, evidence/claim validation, and experiments. Tests were not run as part of this preparation.

## Simulation versus real integration
The application can call a local Ollama service and use a local ChromaDB store. This is not a live enterprise or Oracle Fusion integration. The included employee leave and payroll policy documents are synthetic demo inputs, and the checked-in ChromaDB vector store was generated from those samples for reproducible retrieval demonstrations.

## Known limitations
There is no application entry point or populated `docs/` directory in this project tree. The included sample policies and generated vector store are synthetic demo artifacts; rebuild the vector store when changing the input samples or embedding configuration.

## Future enhancements
Add an explicit service/API entry point, architecture and operations documentation, reproducible vector-store rebuild instructions, and deployment configuration.

## Learning documents

The updated Rev 3 technical guide and learning progress summary are in [`docs/learning/`](docs/learning/README.md).
