# PDF Classifier API

A Python/FastAPI application that accepts PDF uploads, extracts text, classifies documents using AI, and provides downloadable structured results.

## Features

- **PDF Upload API** — Upload PDFs via REST endpoint with validation (file type, size, content type)
- **Text Extraction** — Extracts text from all pages using PyMuPDF
- **AI Classification** — Classifies documents into 12 categories (scientific paper, legal document, financial report, resume, invoice, etc.) using OpenAI or keyword-based fallback
- **AI Processing** — Generates summaries, extracts keywords, identifies named entities, and determines sentiment
- **Download Results** — Download structured JSON results for any processed document

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Configure OpenAI for AI-powered classification

```bash
export OPENAI_API_KEY="sk-..."
export AI_MODEL="gpt-3.5-turbo"   # optional, this is the default
```

> Without an API key the app uses built-in keyword heuristics — no external API calls are made.

### 3. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the interactive docs

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/upload` | Upload a PDF file |
| `GET` | `/api/v1/documents` | List all documents |
| `GET` | `/api/v1/documents/{id}` | Get document status |
| `GET` | `/api/v1/documents/{id}/results` | Get full processing results |
| `GET` | `/api/v1/documents/{id}/download` | Download results as JSON file |
| `DELETE`| `/api/v1/documents/{id}` | Delete a document |

## Usage Examples

### Upload a PDF

```bash
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@document.pdf"
```

Response:
```json
{
  "id": "abc-123-...",
  "filename": "document.pdf",
  "file_size": 102400,
  "status": "pending",
  "message": "PDF uploaded successfully. Processing has started."
}
```

### Check status

```bash
curl http://localhost:8000/api/v1/documents/abc-123-...
```

### Get results

```bash
curl http://localhost:8000/api/v1/documents/abc-123-.../results
```

### Download results

```bash
curl -OJ http://localhost:8000/api/v1/documents/abc-123-.../download
```

## Classification Categories

| Category | Description |
|----------|-------------|
| `scientific_paper` | Academic or research papers |
| `legal_document` | Contracts, court filings, legal briefs |
| `financial_report` | Earnings, balance sheets, annual reports |
| `resume` | CVs and resumes |
| `invoice` | Bills and invoices |
| `manual_or_guide` | User manuals, technical guides |
| `letter_or_correspondence` | Letters, memos, emails |
| `book_or_chapter` | Books or book chapters |
| `news_article` | News and press articles |
| `government_document` | Government publications, regulations |
| `medical_record` | Patient records, clinical documents |
| `other` | Documents that don't match above categories |

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `OPENAI_API_KEY` | *(empty)* | OpenAI API key for AI features |
| `AI_MODEL` | `gpt-3.5-turbo` | OpenAI model to use |
| `MAX_FILE_SIZE_MB` | `50` | Maximum upload file size in MB |

## Project Structure

```
PDFClassifier/
├── app/
│   ├── api/
│   │   └── routes.py          # API endpoint definitions
│   ├── core/
│   │   ├── config.py          # Application configuration
│   │   └── store.py           # In-memory document store
│   ├── models/
│   │   └── schemas.py         # Pydantic data models
│   ├── services/
│   │   ├── ai_processor.py    # AI analysis pipeline
│   │   ├── classifier.py      # Document classification
│   │   ├── pipeline.py        # End-to-end orchestrator
│   │   └── text_extraction.py # PDF text extraction
│   └── main.py                # FastAPI app entry point
├── tests/
│   └── test_app.py            # Application tests
├── uploads/                   # Uploaded PDFs (gitignored)
├── results/                   # Processing results (gitignored)
├── requirements.txt
└── README.md
```

## Running Tests

```bash
pip install pytest httpx
pytest tests/ -v
```
