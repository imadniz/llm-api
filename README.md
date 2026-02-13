# LLM Text Generation API

A production-ready REST API for text generation, built with FastAPI and Hugging Face Transformers. This project demonstrates end-to-end ML model serving—from loading a pre-trained language model to exposing it via a containerized API with proper validation, error handling, and CI/CD.

## Why This Project?

Most ML tutorials stop at model training. In production, you need to actually *serve* that model—handle concurrent requests, validate inputs, manage latency, and deploy reliably. This project covers that gap:

- **Model Serving**: Loads DistilGPT-2 (82M parameters) with efficient caching
- **API Design**: Clean REST endpoints with request validation and structured responses
- **Production Patterns**: Health checks, logging, error handling, Docker containerization
- **Testing & CI/CD**: Automated tests running on every push via GitHub Actions

## Demo

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The future of AI is", "max_tokens": 30}'
```

```json
{
  "generated_text": "The future of AI is in the hands of the people who build it...",
  "prompt": "The future of AI is",
  "tokens_generated": 30,
  "latency_ms": 742.15,
  "model": "distilgpt2"
}
```

## Quick Start

### Option 1: Local Development

```bash
# Clone the repo
git clone https://github.com/imadniz/llm-api.git
cd llm-api

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Run the server (downloads model on first run ~350MB)
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for interactive API documentation.

### Option 2: Docker

```bash
docker build -t llm-api .
docker run -p 8000:8000 llm-api
```

The Docker image pre-downloads the model during build for faster cold starts.

## API Reference

### `POST /generate`

Generate text continuation from a prompt.

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `prompt` | string | required | 1-1000 chars | Input text to continue |
| `max_tokens` | int | 50 | 1-200 | Maximum tokens to generate |
| `temperature` | float | 0.7 | 0.1-2.0 | Higher = more creative, lower = more focused |
| `top_p` | float | 0.9 | 0.1-1.0 | Nucleus sampling threshold |

### `GET /health`

Returns model status for container orchestration and load balancers.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "distilgpt2"
}
```

## Project Structure

```
llm-api/
├── app/
│   ├── __init__.py
│   └── main.py          # FastAPI app, endpoints, model loading
├── tests/
│   └── test_api.py      # API tests
├── .github/
│   └── workflows/
│       └── ci.yml       # GitHub Actions pipeline
├── Dockerfile
├── requirements.txt
└── README.md
```

## Architecture Decisions

**Why DistilGPT-2?**  
Small enough (82M params) to run on CPU with reasonable latency, but still demonstrates real LLM serving patterns. Easy to swap for larger models.

**Why `lru_cache` for model loading?**  
Ensures the model loads once and stays in memory across requests. No cold start penalty after the first request.

**Why Pydantic validation?**  
Catches bad inputs (empty prompts, out-of-range temperatures) before they hit the model, returning clear 422 errors.

## Performance

| Metric | Value |
|--------|-------|
| Model | DistilGPT-2 (82M params) |
| Cold start | ~15-20s (model loading) |
| Inference (50 tokens) | ~500-900ms on CPU |
| Memory usage | ~500MB |

## Running Tests

```bash
set PYTHONPATH=.  # Windows
export PYTHONPATH=.  # Mac/Linux
pytest
```

## Tech Stack

- **Python 3.11**
- **FastAPI** - Modern async web framework
- **Hugging Face Transformers** - Model loading and inference
- **PyTorch** - ML backend
- **Docker** - Containerization
- **GitHub Actions** - CI/CD

## License

MIT
