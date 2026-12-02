import base64
import json
import time
from typing import Any, AsyncIterator

import httpx

from .config import get_settings


class OllamaError(RuntimeError):
    pass


def b64(img: bytes) -> str:
    return base64.b64encode(img).decode()


class OllamaClient:
    # Ollama's qwen3-vl:8b ignores think=false and spends thousands of hidden tokens reasoning before answering.
    # Closing an empty thought block in an assistant prefill makes it answer directly.
    _EMPTY_THOUGHT = "<think>\n\n</think>\n\n"

    def __init__(self, model: str | None = None, require_vision: bool = True,
                 generation_options: dict[str, int] | None = None) -> None:
        self.s = get_settings()
        self.model = model or self.s.ollama_model
        self.model_version = "unresolved"
        self.require_vision = require_vision
        # Ollama reloads a model whenever num_ctx/num_thread differ from the loaded runner, so every vision
        # request shares the weapon analyzer's runner options instead of the model's huge default context.
        runner_options = ({"num_ctx": self.s.v2_weapon_vlm_context, "num_thread": self.s.v2_weapon_vlm_threads}
                          if require_vision else {})
        self._generation_options = {**runner_options, **(generation_options or {})}
        self._vision_checked_at = 0.0
        self._vision_error: str | None = None
        self._client = httpx.AsyncClient(
            base_url=self.s.ollama_url.rstrip("/"),
            timeout=httpx.Timeout(self.s.ollama_timeout, connect=5.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _is_qwen_vl(self) -> bool:
        return self.model.split(":")[0].split("/")[-1] == "qwen3-vl"

    def _payload(self, messages: list[dict], stream: bool, schema: dict | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "think": False,  # vision answers do not need long reasoning traces
            "keep_alive": "30m",
            "options": {"temperature": 0.1, **self._generation_options},
        }
        if schema:
            if self._is_qwen_vl():
                # These Qwen exports put schema-constrained output in thinking, not final content.
                instruction = "\nReturn only a JSON object matching this schema, with no Markdown:\n" + json.dumps(schema)
                prompted = [dict(message) for message in messages]
                for message in prompted:
                    if message.get("role") == "system":
                        message["content"] = message.get("content", "") + instruction
                        break
                else:
                    prompted.insert(0, {"role": "system", "content": instruction.strip()})
                prompted.append({"role": "assistant", "content": self._EMPTY_THOUGHT + "{"})
                payload["messages"] = prompted
            else:
                payload["format"] = schema
        elif self._is_qwen_vl():
            payload["messages"] = [*messages, {"role": "assistant", "content": self._EMPTY_THOUGHT}]
        return payload

    async def health(self) -> dict:
        report = {"reachable": False, "model": self.model, "model_available": False, "vision": False, "error": None}
        try:
            response = await self._client.get("/api/tags", timeout=4.0)
            response.raise_for_status()
            listing = response.json()
            if not isinstance(listing, dict) or not isinstance(listing.get("models"), list):
                raise ValueError("Invalid Ollama model listing")
            names = {model["name"] for model in listing["models"]
                     if isinstance(model, dict) and isinstance(model.get("name"), str)}
            want = self.model
            report["reachable"] = True
            report["model_available"] = want in names or (":" not in want and f"{want}:latest" in names)
            if report["model_available"]:
                self.model_version = next(
                    (item["digest"] for item in listing["models"]
                     if isinstance(item, dict) and item.get("name") in {want, f"{want}:latest"}
                     and isinstance(item.get("digest"), str)), "unresolved")
                show = await self._client.post("/api/show", json={"model": want}, timeout=6.0)
                show.raise_for_status()
                details = show.json()
                if not isinstance(details, dict):
                    raise ValueError("Invalid Ollama model details")
                report["vision"] = "vision" in (details.get("capabilities") or [])
                if want.split(":")[0].split("/")[-1] in ("glm-ocr", "deepseek-ocr"):
                    report["error"] = "This OCR-oriented model is not suitable for general scene monitoring. Configure a general vision model."
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
            report["error"] = f"{type(e).__name__}: {e}"
        return report

    async def _ensure_vision(self) -> None:
        if time.monotonic() - self._vision_checked_at >= 30 or not self._vision_checked_at:
            report = await self.health()
            self._vision_error = report["error"]
            if not report["reachable"]:
                self._vision_error = self._vision_error or "Ollama is unreachable"
            elif not report["model_available"]:
                self._vision_error = f"Configured model '{self.model}' is not installed on Ollama"
            elif not report["vision"]:
                self._vision_error = f"Configured model '{self.s.ollama_model}' does not report vision capability"
            self._vision_checked_at = time.monotonic()
        if self._vision_error:
            raise OllamaError(self._vision_error)

    async def chat(self, messages: list[dict], schema: dict | None = None) -> str:
        if self.require_vision:
            await self._ensure_vision()
        try:
            response = await self._client.post("/api/chat", json=self._payload(messages, False, schema))
        except httpx.ReadTimeout as e:
            raise OllamaError(f"Ollama did not respond for {self.s.ollama_timeout:g} seconds; "
                              "the model may be busy or slow.") from e
        except httpx.HTTPError as e:
            raise OllamaError(f"Cannot reach Ollama at {self.s.ollama_url}: {type(e).__name__}: {e}") from e
        if response.status_code != 200:
            raise OllamaError(f"Ollama returned {response.status_code}: {response.text[:300]}")
        try:
            body = response.json()
        except ValueError as e:
            raise OllamaError("Ollama returned invalid JSON") from e
        if not isinstance(body, dict) or body.get("error"):
            raise OllamaError(f"Ollama returned an invalid answer: {body}")
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise OllamaError("Ollama returned no valid answer text")
        if schema and self._is_qwen_vl() and not content.lstrip().startswith("{"):
            content = "{" + content
        return content

    async def chat_stream(self, messages: list[dict]) -> AsyncIterator[str]:
        if self.require_vision:
            await self._ensure_vision()
        try:
            async with self._client.stream("POST", "/api/chat", json=self._payload(messages, True, None)) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode(errors="replace")[:300]
                    raise OllamaError(f"Ollama returned {r.status_code}: {body}")
                completed = False
                has_text = False
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except ValueError as e:
                        raise OllamaError("Ollama returned invalid streaming JSON") from e
                    if not isinstance(chunk, dict):
                        raise OllamaError("Ollama returned an invalid streaming response")
                    if chunk.get("error"):
                        raise OllamaError(chunk["error"])
                    message = chunk.get("message", {})
                    delta = message.get("content", "") if isinstance(message, dict) else None
                    if not isinstance(delta, str):
                        raise OllamaError("Ollama returned invalid streaming answer text")
                    if delta:
                        has_text = has_text or bool(delta.strip())
                        yield delta
                    if chunk.get("done") is True:
                        completed = True
                        break
                if not completed:
                    raise OllamaError("Ollama stream ended before the answer was complete")
                if not has_text:
                    raise OllamaError("Ollama returned no answer text")
        except httpx.ReadTimeout as e:
            raise OllamaError(f"Ollama did not respond for {self.s.ollama_timeout:g} seconds; "
                              "the model may be busy or slow.") from e
        except httpx.HTTPError as e:
            raise OllamaError(f"Cannot reach Ollama at {self.s.ollama_url}: {type(e).__name__}: {e}") from e
