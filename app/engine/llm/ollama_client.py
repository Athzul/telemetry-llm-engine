"""Production-oriented HTTP client for local LLM inference via Ollama.

Key reliability features:
  - Cached liveness & model-availability check (``/api/tags`` with TTL)
  - Incremental token streaming (``stream=True``) to prevent reverse-proxy timeouts
  - Stale-token watchdog that aborts stalled generations and returns partial output
  - Environment-configurable context window, max tokens, and timeouts
"""

import json
import logging
import os
import time
from typing import Optional, Tuple

import requests

logger = logging.getLogger(__name__)


class OllamaClient:
    """Resilient HTTP wrapper around the Ollama ``/api/generate`` REST API."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        stale_token_timeout: Optional[int] = None,
    ):
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "mistral:latest")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.num_ctx = num_ctx or int(os.getenv("OLLAMA_NUM_CTX", "4096"))
        self.num_predict = num_predict or int(os.getenv("OLLAMA_NUM_PREDICT", "768"))
        self.stale_token_timeout = stale_token_timeout or int(os.getenv("OLLAMA_STALE_TOKEN_TIMEOUT", "180"))

        self._tags_url = f"{self.base_url}/api/tags"
        self._generate_url = f"{self.base_url}/api/generate"

        self._connection_cache: Optional[bool] = None
        self._connection_cache_time: float = 0.0
        self._connection_cache_ttl: float = 30.0

    def test_connection(self, force_refresh: bool = False) -> bool:
        """Return True if Ollama is reachable and the target model is pulled."""
        now = time.monotonic()
        if (
            not force_refresh
            and self._connection_cache is not None
            and (now - self._connection_cache_time) < self._connection_cache_ttl
        ):
            return self._connection_cache

        try:
            resp = requests.get(self._tags_url, timeout=5)
            if resp.status_code != 200:
                self._connection_cache = False
                self._connection_cache_time = now
                return False

            models = [m.get("name", "") for m in resp.json().get("models", [])]
            available = any(self.model_name in m for m in models)
            if not available:
                logger.warning("Model '%s' not found in Ollama. Pulled models: %s", self.model_name, models)
            self._connection_cache = available
            self._connection_cache_time = now
            return available
        except Exception as exc:
            logger.debug("Ollama connection check failed: %s", exc)
            self._connection_cache = False
            self._connection_cache_time = now
            return False

    def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
    ) -> Tuple[Optional[str], str]:
        """Stream a completion from Ollama and return ``(text, status_reason)``.

        Status reasons:
            ``"ok"``, ``"stale_timeout"``, ``"http_error"``, ``"empty_response"``,
            ``"connection_error"``, ``"http_timeout"``, ``"exception"``.
        """
        effective_ctx = num_ctx if num_ctx is not None else self.num_ctx
        effective_predict = num_predict if num_predict is not None else self.num_predict

        try:
            resp = requests.post(
                self._generate_url,
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": True,
                    "options": {
                        "temperature": temperature,
                        "num_ctx": effective_ctx,
                        "num_predict": effective_predict,
                    },
                },
                timeout=(10, 600),
                stream=True,
            )
            if resp.status_code != 200:
                logger.error("Ollama HTTP %s: %s", resp.status_code, (resp.text or "")[:200])
                return None, "http_error"

            chunks: list[str] = []
            last_token_time = time.monotonic()
            stale_aborted = False

            for raw_line in resp.iter_lines():
                if time.monotonic() - last_token_time > self.stale_token_timeout:
                    logger.warning(
                        "OllamaClient: no token received for %ss — aborting and returning partial text",
                        self.stale_token_timeout,
                    )
                    stale_aborted = True
                    break
                if not raw_line:
                    continue
                try:
                    data = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                token = data.get("response", "")
                if token:
                    chunks.append(token)
                    last_token_time = time.monotonic()
                if data.get("done"):
                    break

            text = "".join(chunks).strip()
            if text:
                return text, "ok"
            if stale_aborted:
                return None, "stale_timeout"
            return None, "empty_response"

        except requests.exceptions.ConnectionError:
            logger.error("OllamaClient: connection refused at %s", self.base_url)
            return None, "connection_error"
        except requests.exceptions.Timeout:
            logger.error("OllamaClient: request timed out")
            return None, "http_timeout"
        except Exception as exc:
            logger.error("OllamaClient.generate unexpected error: %s", exc)
            return None, "exception"
