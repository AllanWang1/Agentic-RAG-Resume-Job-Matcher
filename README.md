# AI Career Assistant

## Overview
This is an AI career assistant that can be used by both employers and job seekers. This project
leverages RAG to provide reasoning for users and a voice AI (IPR) to assist with mock interviews. 

## Features
### Job seeker
 - Upload batches of job descriptions as text or PDF. 
 - Upload seeker's own resume. 
 - View the top job postings that are the closest matches to the seeker's own resume. 
 - Generate questions that the interviewer may ask based on a given job description and resume.
 - Join voice calls with agents for mock interviews and receive coaching on answers and tone (IPR). 
### Employers (IPR)
 - Upload the resumes received from a job posting to create a pool of candidates in storage.
 - Upload job description and criteria to assess the resumes with. 
 - View the top candidates selected from the pool with reasoning behind the selections. 
 - Generate questions tailored to the candidate's resume to understand their experiences better. 
 - Join voice calls with agents to mock the process of guiding candidates through technical rounds. 

## How it works
The user can match their own documents to a pool of candidate matches. The agent will identify the request
of the user. Then, it will search through the pool of potential matches based on the user's core requirements
and with reference to the user's own information. Then a list of most closely matched results will be produced
with citations to documents within the pool to explain why the match is relevant. Then a voice chat assistant
can be accessed by the user for mock practice and further coaching with relevant follow up questions based on
the user's responses. 

## Architecture

```mermaid
flowchart TB
    subgraph ING["1. Document Ingestion Pipeline"]
        A["PDF Documents"]
        B["Text Extraction & Chunking<br/>LlamaIndex"]
        C["Embedding Generation<br/>OpenAI text-embedding-3-large"]
        D["Ingestion API<br/>FastAPI"]
        E[("Vector Database<br/>Qdrant")]

        A --> B --> C --> D --> E
    end

    subgraph QUERY["2. Query & Retrieval Pipeline"]
        U["User Prompt / Question"]
        Q["Query API<br/>FastAPI"]
        QE["Query Embedding<br/>OpenAI API"]
        R["Similarity Search<br/>Qdrant Top-K Retrieval"]
        K["Retrieved Relevant Chunks"]
        L["Context Assembly + Prompt Construction"]
        G["LLM Generation<br/>OpenAI API"]
        O["Generated Response"]

        U --> Q --> QE --> R
        E --> R
        R --> K --> L --> G --> O
    end
```

### Multi-agent workflow

IPR

## Project setup

### Prerequisites
 - `uv` is required for python env setup
 - `node` is required to start INNGEST server
 - Docker desktop
 - OpenAI security key

### Installation


## Running the app
Set `OPENAI_API_KEY` and a long, private `RAG_API_TOKEN` in `.env`. Both processes load this file; use the same token for each. Optionally set `RAG_API_URL` for Streamlit if the API is not at `http://127.0.0.1:8000`.

The UI calls the FastAPI routes: `POST /api/ingest/text`, `POST /api/ingest/pdf`, `POST /api/query`, `GET /api/sources`, and `DELETE /api/sources`. These routes require `Authorization: Bearer <RAG_API_TOKEN>`. FastAPI also hosts the Inngest function endpoints for background workflows.
```
uv run uvicorn main:app        # start hosting API

npx inngest-cli@latest dev - u http://127.0.0.1:8000/api/inngest --no-discovery                # Connect to app running on local port as specified by uv

docker run -d --name qdrantRagDb -p 6333:6333 -v "./qdrant_storage:/qdrant/storage" qdrant/qdrant       # Run qdrant locally on local computer

uv run streamlit run user_app.py       # access user interface
```

## Data and privacy
 - Your data is embedded by OpenAI APIs. 
 - Your questions/responses goes through the OpenAI API.

## Evaluation

IPR

