"""
LLM Text Generation API
Production-ready FastAPI service wrapping Hugging Face models
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from functools import lru_cache
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="LLM Text Generation API",
    description="Production-ready text generation service using Hugging Face models",
    version="1.0.0"
)

# Model configuration
MODEL_NAME = "distilgpt2"


class GenerateRequest(BaseModel):
    """Request schema for text generation"""
    prompt: str = Field(..., min_length=1, max_length=1000, description="Input text prompt")
    max_tokens: int = Field(default=50, ge=1, le=200, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, ge=0.1, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=0.9, ge=0.1, le=1.0, description="Nucleus sampling probability")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "The future of artificial intelligence is",
                    "max_tokens": 50,
                    "temperature": 0.7,
                    "top_p": 0.9
                }
            ]
        }
    }


class GenerateResponse(BaseModel):
    """Response schema for text generation"""
    generated_text: str
    prompt: str
    tokens_generated: int
    latency_ms: float
    model: str


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_name: str


@lru_cache(maxsize=1)
def get_model():
    """Load and cache the model and tokenizer."""
    logger.info(f"Loading model: {MODEL_NAME}")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    load_time = time.time() - start
    logger.info(f"Model loaded in {load_time:.2f}s on {device}")

    return model, tokenizer, device


@app.on_event("startup")
async def startup_event():
    """Pre-load model on startup"""
    logger.info("Starting up - preloading model...")
    get_model()
    logger.info("Model preloaded successfully")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model, tokenizer, device = get_model()
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=MODEL_NAME
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Model not available")


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Generate text from a prompt"""
    start_time = time.time()

    try:
        model, tokenizer, device = get_model()

        inputs = tokenizer(
            request.prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)

        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        tokens_generated = outputs.shape[1] - input_length

        latency_ms = (time.time() - start_time) * 1000

        logger.info(f"Generated {tokens_generated} tokens in {latency_ms:.1f}ms")

        return GenerateResponse(
            generated_text=generated_text,
            prompt=request.prompt,
            tokens_generated=tokens_generated,
            latency_ms=round(latency_ms, 2),
            model=MODEL_NAME
        )

    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "message": "LLM Text Generation API",
        "docs": "/docs",
        "health": "/health",
        "generate": "/generate"
    }