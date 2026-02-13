\# LLM Text Generation API



Production-ready FastAPI service for text generation using Hugging Face models.



\## Features



\- FastAPI with automatic OpenAPI documentation

\- Hugging Face Transformers integration (DistilGPT-2)

\- Docker containerization with pre-loaded model

\- CI/CD with GitHub Actions



\## Quick Start



\### Local Development

```bash

python -m venv venv

venv\\Scripts\\activate  # Windows

pip install -r requirements.txt

uvicorn app.main:app --reload

```



API available at http://localhost:8000/docs



\### Docker

```bash

docker build -t llm-api .

docker run -p 8000:8000 llm-api

```



\## API Endpoints



\### POST /generate



Generate text from a prompt.



\*\*Request:\*\*

```json

{

&nbsp; "prompt": "The future of AI is",

&nbsp; "max\_tokens": 50,

&nbsp; "temperature": 0.7

}

```



\*\*Response:\*\*

```json

{

&nbsp; "generated\_text": "The future of AI is...",

&nbsp; "tokens\_generated": 50,

&nbsp; "latency\_ms": 85.23,

&nbsp; "model": "distilgpt2"

}

```



\### GET /health



Health check endpoint for container orchestration.



\## Testing

```bash

set PYTHONPATH=.

pytest

```



\## Performance



| Metric | Value |

|--------|-------|

| Model | DistilGPT-2 (82M params) |

| Inference (50 tokens) | ~500-900ms (CPU) |

| Memory | ~500MB |

