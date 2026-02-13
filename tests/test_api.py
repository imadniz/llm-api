"""
Tests for LLM Text Generation API
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client():
    """Create test client"""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for /health endpoint"""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_schema(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert data["status"] == "healthy"


class TestGenerateEndpoint:
    """Tests for /generate endpoint"""

    def test_generate_basic(self, client):
        response = client.post("/generate", json={
            "prompt": "Hello world",
            "max_tokens": 10
        })
        assert response.status_code == 200
        data = response.json()
        assert "generated_text" in data
        assert "latency_ms" in data

    def test_generate_empty_prompt_fails(self, client):
        response = client.post("/generate", json={
            "prompt": "",
            "max_tokens": 10
        })
        assert response.status_code == 422

    def test_generate_invalid_temperature(self, client):
        response = client.post("/generate", json={
            "prompt": "Test",
            "temperature": 5.0
        })
        assert response.status_code == 422


class TestRootEndpoint:
    """Tests for / endpoint"""

    def test_root_returns_info(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "docs" in data