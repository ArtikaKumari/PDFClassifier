"""PDF Classifier — FastAPI application entry point."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.api.routes import router
from app.core.config import PDF_CATEGORIES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="PDF Classifier API",
    description=(
        "Upload PDF documents for automatic text extraction, AI-powered classification, "
        "summarization, keyword extraction, entity recognition, and sentiment analysis. "
        "Download structured results as JSON."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1", tags=["PDF Processing"])


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    categories_html = "".join(f"<li><code>{c}</code></li>" for c in PDF_CATEGORIES)
    return f"""
    <!DOCTYPE html>
    <html>
    <head><title>PDF Classifier API</title>
    <style>
      body {{ font-family: system-ui, sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; color: #333; }}
      h1 {{ color: #1a1a2e; }}
      code {{ background: #f0f0f0; padding: 2px 6px; border-radius: 3px; }}
      a {{ color: #0066cc; }}
      .endpoint {{ background: #f8f9fa; border-left: 4px solid #0066cc; padding: 12px; margin: 8px 0; }}
      .method {{ font-weight: bold; color: #fff; padding: 2px 8px; border-radius: 3px; font-size: 0.85em; }}
      .post {{ background: #49cc90; }}
      .get {{ background: #61affe; }}
      .delete {{ background: #f93e3e; }}
    </style>
    </head>
    <body>
      <h1>PDF Classifier API</h1>
      <p>Upload PDFs for automatic classification, text extraction, and AI-powered analysis.</p>

      <h2>API Endpoints</h2>
      <div class="endpoint"><span class="method post">POST</span> <code>/api/v1/upload</code> — Upload a PDF file</div>
      <div class="endpoint"><span class="method get">GET</span> <code>/api/v1/documents</code> — List all documents</div>
      <div class="endpoint"><span class="method get">GET</span> <code>/api/v1/documents/{{id}}</code> — Get document status</div>
      <div class="endpoint"><span class="method get">GET</span> <code>/api/v1/documents/{{id}}/results</code> — Get processing results</div>
      <div class="endpoint"><span class="method get">GET</span> <code>/api/v1/documents/{{id}}/download</code> — Download results as JSON</div>
      <div class="endpoint"><span class="method delete">DELETE</span> <code>/api/v1/documents/{{id}}</code> — Delete a document</div>

      <h2>Supported Categories</h2>
      <ul>{categories_html}</ul>

      <h2>Interactive Docs</h2>
      <p><a href="/docs">Swagger UI</a> | <a href="/redoc">ReDoc</a></p>
    </body>
    </html>
    """


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
