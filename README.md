# Milvus Hybrid Search API (Node.js)

A small self-hosted document search service using **Milvus**, **BGE-M3**, and **BM25 + dense-vector hybrid retrieval**. It accepts PDF, DOCX, TXT, and Markdown files, chunks their text, stores chunks in Milvus, and exposes upload/search/delete HTTP APIs.

## Architecture

- Node.js 20 + Express: HTTP API and document processing
- Milvus 2.6 Standalone: vector and BM25 sparse retrieval
- BGE-M3: local dense embeddings (1024 dimensions) through a Python FastAPI service
- Reciprocal Rank Fusion (RRF): merges dense and BM25 result lists

## Quick start

### 1. Start Milvus

```bash
docker compose up -d
```

Milvus gRPC is exposed at `localhost:19530`; Attu is available at `http://localhost:8000`.

### 2. Start the embedding service

Requires Python 3.10+ and a machine with enough memory for BGE-M3.

```bash
cd embedding
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8001
```

The first startup downloads the BGE-M3 model. Set `MODEL_NAME` to a local model directory if you do not want to download it at runtime.

### 3. Start the Node API

```bash
cp .env.example .env
npm install
npm run dev
```

The API listens on `http://localhost:3000`. On first startup it creates and loads the configured collection.

## API

### Health

```bash
curl http://localhost:3000/health
```

### Upload a document

```bash
curl -X POST http://localhost:3000/api/documents \
  -F "file=@./handbook.pdf" \
  -F "title=Employee handbook" \
  -F "category=hr"
```

Supported extensions: PDF, DOCX, TXT, MD. The service extracts text, splits it into overlapping chunks, creates dense vectors, and inserts the chunks. Milvus generates BM25 sparse vectors automatically from the `content` field.

### Hybrid search (default)

```bash
curl -X POST http://localhost:3000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"年假可以休多少天？","topK":5,"mode":"hybrid"}'
```

Set `mode` to `dense` or `bm25` to use one retrieval path. Optional `category` filters results.

### Delete a document

```bash
curl -X DELETE http://localhost:3000/api/documents/DOCUMENT_ID
```

## Configuration

See [.env.example](.env.example). Important settings include Milvus address, collection name, embedding service URL, chunk size/overlap, and upload size limit.

## Notes

- The collection schema uses a 1024-dimensional dense vector and a Milvus BM25 function that derives sparse vectors from analyzed text.
- The Chinese analyzer is enabled for the content field. For domain-specific terminology, evaluate custom dictionaries and tokenization.
- Hybrid search uses RRF. Do not apply a cosine-similarity threshold to the fused RRF score.
- This is a starter implementation. Validate SDK compatibility against the exact Milvus server and `@zilliz/milvus2-sdk-node` versions you deploy, and add authentication, rate limiting, malware scanning, and durable file storage before exposing it publicly.
