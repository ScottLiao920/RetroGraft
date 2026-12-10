"""OpenAI-compatible and Codex CLI chat clients with usage accounting."""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import requests


class ChatClient(Protocol):
    usages: list["UsageRecord"]

    def complete(self, messages: Sequence[dict[str, str]]) -> str: ...


@dataclass
class UsageRecord:
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0

    @property
    def effective_tokens(self) -> int:
        if self.total_tokens > 0:
            return self.total_tokens
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OpenAICompatibleChatClient:
    """Calls an OpenAI-compatible chat-completions endpoint.

    Endpoint URLs and API keys are always supplied by the caller or environment;
    no organization-specific proxy or credential name is embedded in the code.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_output_tokens: int = 32_000,
        token_parameter: str = "max_completion_tokens",
        timeout: float = 300.0,
        max_retries: int = 8,
    ):
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.token_parameter = token_parameter
        self.timeout = timeout
        self.max_retries = max_retries
        self.usages: list[UsageRecord] = []

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        error = "empty response"
        for attempt in range(self.max_retries):
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": list(messages),
                self.token_parameter: self.max_output_tokens,
            }
            try:
                response = requests.post(
                    self.base_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                body = response.json()
                choices = body.get("choices") if isinstance(body, dict) else None
                if choices:
                    message = choices[0].get("message", {})
                    content = message.get("content", "")
                    if content:
                        usage = body.get("usage", {}) or {}
                        details = usage.get("completion_tokens_details", {}) or {}
                        self.usages.append(
                            UsageRecord(
                                model=self.model,
                                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                                completion_tokens=int(
                                    usage.get("completion_tokens", 0) or 0
                                ),
                                reasoning_tokens=int(
                                    details.get("reasoning_tokens", 0) or 0
                                ),
                                total_tokens=int(usage.get("total_tokens", 0) or 0),
                            )
                        )
                        return str(content)
                error = "response contained no completion text"
            except (requests.RequestException, ValueError, TypeError) as exc:
                error = f"{type(exc).__name__}: {exc}"

            if attempt + 1 < self.max_retries:
                time.sleep(min(90, 8 * (2**attempt)))
        raise RuntimeError(f"chat completion failed after retries: {error}")


class CodexExecChatClient:
    """Runs the same message history through an ephemeral Codex CLI process.

    This optional provider mirrors the read-only interface used for the paper's
    OpenAI generator-sensitivity runs. It deliberately records call counts but
    not token usage because the CLI does not expose compatible usage fields.
    """

    def __init__(
        self,
        *,
        model: str,
        sandbox: str = "read-only",
        timeout: float = 900.0,
        max_retries: int = 8,
        command: str = "codex",
        extra_args: Sequence[str] = (),
    ):
        self.model = model
        self.sandbox = sandbox
        self.timeout = timeout
        self.max_retries = max_retries
        self.command = command
        self.extra_args = list(extra_args)
        self.usages: list[UsageRecord] = []

    @staticmethod
    def _render_messages(messages: Sequence[dict[str, str]]) -> str:
        parts = [
            "You are the route generator inside an automated retrosynthesis "
            "experiment.",
            "Follow the instructions below exactly. Return only the requested "
            "route payload; do not add commentary.",
        ]
        for message in messages:
            role = str(message.get("role", "user")).upper()
            content = str(message.get("content", ""))
            parts.append(f"\n[{role}]\n{content}")
        return "\n".join(parts)

    def complete(self, messages: Sequence[dict[str, str]]) -> str:
        prompt = self._render_messages(messages)
        error = "empty response"
        for attempt in range(self.max_retries):
            output_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    prefix="retrograft_codex_",
                    suffix=".txt",
                    delete=False,
                ) as handle:
                    output_path = Path(handle.name)
                command = [
                    self.command,
                    "exec",
                    "--ephemeral",
                    "--sandbox",
                    self.sandbox,
                    "--model",
                    self.model,
                    "--output-last-message",
                    str(output_path),
                    *self.extra_args,
                    prompt,
                ]
                completed = subprocess.run(
                    command,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout,
                    check=False,
                )
                content = output_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                ).strip()
                if completed.returncode == 0 and content:
                    self.usages.append(UsageRecord(model=self.model))
                    return content
                diagnostic = completed.stderr or completed.stdout
                error = diagnostic[-300:] or f"return code {completed.returncode}"
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                if output_path is not None:
                    output_path.unlink(missing_ok=True)

            if attempt + 1 < self.max_retries:
                time.sleep(min(90, 8 * (2**attempt)))
        raise RuntimeError(f"Codex execution failed after retries: {error}")
