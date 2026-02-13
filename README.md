# LLM Text Generation API

[![CI/CD Pipeline](https://github.com/imadniz/llm-api/actions/workflows/ci.yml/badge.svg)](https://github.com/imadniz/llm-api/actions/workflows/ci.yml)

A production-ready REST API for text generation, built with FastAPI and Hugging Face Transformers.

## Why This Project?

Most ML tutorials stop at model training. In production, you need to actually *serve* that model—handle concurrent requests, validate inputs, manage latency, and deploy reliably. This project covers that gap:

| Challenge | Solution |
|-----------|----------|
| Model loading is slow | `lru_cache` loads once, serves from memory |
| Bad inputs crash inference | Pydantic validates before model sees data |
| Deployment is manual | Docker + GitHub Actions CI/CD |
| No observability | Health checks, latency tracking, structured logging |

## Results

### API Response

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Machine learning is transforming", "max_tokens": 40}'
```

```json
{
  "generated_text": "Machine learning is transforming a way to create a better experience.",
  "prompt": "Machine learning is transforming",
  "tokens_generated": 40,
  "latency_ms": 1012.51,
  "model": "distilgpt2"
}
```

### Performance

| Metric | Value |
|--------|-------|
| Model | DistilGPT-2 (82M params) |
| Cold start | ~16s |
| Inference (40 tokens) | ~1000ms on CPU |
| Memory | ~500MB |

### Test Suite

```
tests/test_api.py::TestHealthEndpoint::test_health_returns_200 PASSED
tests/test_api.py::TestHealthEndpoint::test_health_response_schema PASSED
tests/test_api.py::TestGenerateEndpoint::test_generate_basic PASSED
tests/test_api.py::TestGenerateEndpoint::test_generate_empty_prompt_fails PASSED
tests/test_api.py::TestGenerateEndpoint::test_generate_invalid_temperature PASSED
tests/test_api.py::TestRootEndpoint::test_root_returns_info PASSED

6 passed in 2.69s
```

## Quick Start

### Local Development

```bash
git clone https://github.com/imadniz/llm-api.git
cd llm-api

python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for interactive Swagger UI.

### Docker

```bash
docker build -t llm-api .
docker run -p 8000:8000 llm-api
```

## API Reference

### `POST /generate`

Generate text continuation from a prompt.

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `prompt` | string | required | 1-1000 chars | Input text to continue |
| `max_tokens` | int | 50 | 1-200 | Maximum tokens to generate |
| `temperature` | float | 0.7 | 0.1-2.0 | Higher = more creative |
| `top_p` | float | 0.9 | 0.1-1.0 | Nucleus sampling threshold |

### `GET /health`

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "distilgpt2"
}
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Client                                │
└─────────────────────────┬───────────────────────────────────┘
                          │ HTTP POST /generate
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI                                 │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              Pydantic Validation                     │    │
│  │  • prompt: 1-1000 chars                             │    │
│  │  • temperature: 0.1-2.0                             │    │
│  │  • max_tokens: 1-200                                │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                   Model Service                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │            @lru_cache(maxsize=1)                    │    │
│  │  • Loads model once on first request                │    │
│  │  • Keeps in memory for subsequent requests          │    │
│  └─────────────────────────────────────────────────────┘    │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              DistilGPT-2 (82M params)               │    │
│  │  • Tokenize input                                   │    │
│  │  • Generate with temperature/top_p                  │    │
│  │  • Decode output                                    │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                     Response                                 │
│  {                                                          │
│    "generated_text": "...",                                 │
│    "tokens_generated": 40,                                  │
│    "latency_ms": 1012.51                                    │
│  }                                                          │
└─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
llm-api/
├── app/
│   ├── __init__.py
│   └── main.py           # FastAPI app, model loading, endpoints
├── tests/
│   └── test_api.py       # 6 test cases
├── .github/
│   └── workflows/
│       └── ci.yml        # GitHub Actions CI/CD
├── Dockerfile            # Container with pre-loaded model
├── requirements.txt
└── README.md
```

## Tech Stack

- **Python 3.11**
- **FastAPI** - Async web framework with automatic OpenAPI docs
- **Hugging Face Transformers** - Model loading and inference
- **PyTorch** - ML backend
- **Pydantic** - Request/response validation
- **Docker** - Containerization
- **GitHub Actions** - CI/CD

## Running Tests

```bash
set PYTHONPATH=.  # Windows
export PYTHONPATH=.  # Mac/Linux
pytest
```

## License

MIT
