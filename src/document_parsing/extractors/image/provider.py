from __future__ import annotations

import base64
import json
import sys
import time
from typing import Literal, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib import request

from .models import VLM_RESPONSE_SCHEMA

_MAX_VLM_DIAGNOSTIC_LENGTH = 4000


class _FatalVLMError(RuntimeError):
    """Marks a VLM request error that retrying cannot fix."""


class VLMTruncatedError(ValueError):
    """Model hit the output token cap; retrying the same request cannot help."""


def _print_vlm_diagnostic(reason: str, text: str) -> None:
    print(
        f"[vlm] {reason}: "
        f"{text[:_MAX_VLM_DIAGNOSTIC_LENGTH]}"
        f"{'... [truncated]' if len(text) > _MAX_VLM_DIAGNOSTIC_LENGTH else ''}",
        file=sys.stderr,
        flush=True,
    )


class VLMProvider(Protocol):
    def describe(self, image: bytes, prompt: str) -> object: ...


class OpenAICompatibleVLMProvider:
    """Calls any provider implementing the OpenAI chat-completions shape."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        extra_body: dict[str, object] | None = None,
        response_format: Literal["json_schema", "json_object", "none"] = "json_schema",
        max_retries: int = 2,
        retry_backoff: float = 1.0,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be non-negative")
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.extra_body = extra_body or {}
        self.response_format = response_format
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    def describe(self, image: bytes, prompt: str) -> object:
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            try:
                return self._describe_once(image, prompt)
            except _FatalVLMError:
                raise
            except VLMTruncatedError:
                raise
            except (ValueError, RuntimeError) as exc:
                if attempt == attempts - 1:
                    raise
                delay = self.retry_backoff * (2**attempt)
                print(
                    f"[vlm] retry {attempt + 1}/{self.max_retries} in "
                    f"{delay:.0f}s after {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
        raise AssertionError("[vlm] unreachable")

    def _describe_once(self, image: bytes, prompt: str) -> object:
        http_request = self._build_request(image, prompt)
        body = self._post_json(http_request)
        return self._extract_message_json(body)

    def _build_request(self, image: bytes, prompt: str) -> request.Request:
        payload: dict[str, object] = {
            **self.extra_body,
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + base64.b64encode(image).decode("ascii"),
                            },
                        },
                    ],
                }
            ],
        }
        if self.response_format == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "vlm_objects",
                    "schema": VLM_RESPONSE_SCHEMA,
                },
            }
        elif self.response_format == "json_object":
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _post_json(self, http_request: request.Request) -> object:
        raw_response = ""
        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                raw_response = response.read().decode("utf-8", errors="replace")
                return json.loads(raw_response)
        except json.JSONDecodeError as exc:
            _print_vlm_diagnostic(
                "response is not valid JSON; raw response", repr(raw_response)
            )
            raise RuntimeError(f"VLM request failed: {self.endpoint}") from exc
        except HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            _print_vlm_diagnostic(
                f"HTTP {exc.code} from {self.endpoint}; body", body_text
            )
            hint = ""
            if self.response_format == "json_schema":
                hint = (
                    "; this endpoint may not support response_format=json_schema, "
                    "try parsing.image_vlm.response_format: json_object"
                )
            error_type = (
                _FatalVLMError if (exc.code != 429 and exc.code < 500) else RuntimeError
            )
            raise error_type(
                f"VLM request failed: {self.endpoint} (HTTP {exc.code}){hint}"
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"VLM request failed: {self.endpoint}") from exc

    def _extract_message_json(self, body: object) -> object:
        if not isinstance(body, dict):
            _print_vlm_diagnostic(
                "response has no message content; raw response", repr(body)
            )
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            )
        body_data = cast(dict[str, object], body)
        choices = body_data.get("choices")
        choice: object = (
            cast(list[object], choices)[0]
            if isinstance(choices, list) and choices
            else None
        )
        choice_data = (
            cast(dict[str, object], choice) if isinstance(choice, dict) else None
        )
        finish_reason = (
            choice_data.get("finish_reason") if choice_data is not None else None
        )
        if finish_reason == "length":
            raise VLMTruncatedError(
                "VLM output was truncated at the token limit; "
                "the object list did not fit in max_tokens"
            )
        missing = object()
        message = choice_data.get("message") if choice_data is not None else None
        message_data = (
            cast(dict[str, object], message) if isinstance(message, dict) else None
        )
        content: object = (
            message_data.get("content", missing)
            if message_data is not None
            else missing
        )
        if content is missing:
            _print_vlm_diagnostic(
                "response has no message content; raw response", repr(body_data)
            )
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            )
        if not isinstance(content, str):
            _print_vlm_diagnostic("message content is not a JSON string", repr(content))
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            )
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            _print_vlm_diagnostic("message content is not valid JSON", content)
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            ) from exc
