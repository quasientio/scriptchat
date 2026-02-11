# Copyright 2024 ScriptChat contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Google Gemini chat client."""

import json
import logging
import os
from typing import Optional

import requests  # type: ignore[import-untyped]

from .config import Config, ProviderConfig
from .conversations import Conversation, Message
from .model_defaults import get_default_context_limit

logger = logging.getLogger(__name__)


def _resolve_api_key(provider: ProviderConfig) -> Optional[str]:
    """Resolve API key from config or environment variable.

    Checks in order:
    1. provider.api_key from config
    2. {PROVIDER_ID}_API_KEY env var (e.g., GEMINI_API_KEY)
    """
    if provider.api_key:
        return provider.api_key

    env_var = f"{provider.id.upper()}_API_KEY"
    env_key = os.environ.get(env_var)
    if env_key:
        logger.debug("Using API key from %s environment variable", env_var)
        return env_key

    return None


# Mapping from reasoning levels to thinking budget tokens
THINKING_BUDGET_PRESETS = {
    "low": 4096,
    "medium": 16384,
    "high": 32768,
    "max": 65536,
}


class GeminiChatClient:
    """Client for Google Gemini API."""

    def __init__(self, config: Config, provider: ProviderConfig, timeout: int):
        self.config = config
        self.provider = provider
        self.timeout = timeout
        self.session = requests.Session()
        headers = {
            "Content-Type": "application/json",
        }
        api_key = _resolve_api_key(provider)
        if api_key:
            headers["x-goog-api-key"] = api_key
        if provider.headers:
            headers.update(provider.headers)
        self.session.headers.update(headers)

    def chat(
        self,
        convo: Conversation,
        new_user_message: str,
        streaming: bool = False,
        on_chunk=None,
        expanded_history: list | None = None,
    ) -> str:
        if convo.provider_id != self.provider.id:
            raise ValueError(
                f"Provider mismatch: expected {self.provider.id} got {convo.provider_id}"
            )

        # Build contents array and extract system instruction
        contents = []
        system_text = None
        history = expanded_history if expanded_history is not None else convo.messages
        include_thinking = getattr(self.config, "include_thinking_in_history", False)

        for msg in history:
            if msg.role == "system":
                system_text = msg.content
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                content = msg.content
                if include_thinking and msg.thinking:
                    content = f"<thinking>\n{msg.thinking}\n</thinking>\n\n{content}"
                contents.append({"role": "model", "parts": [{"text": content}]})
            # Skip 'echo', 'note', 'status', and other non-chat roles

        contents.append({"role": "user", "parts": [{"text": new_user_message}]})

        # Use conversation's system_prompt if no system message in history
        if system_text is None and convo.system_prompt:
            system_text = convo.system_prompt

        # Build payload
        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": min(2.0, convo.temperature),
                "maxOutputTokens": 8192,
            },
        }

        # Add system instruction if present
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}

        # Add tools if defined and enabled
        function_declarations = []
        for tool_name, tool_data in convo.tool_definitions.items():
            if not tool_data.get("enabled", True):
                continue

            schema = tool_data.get("schema", {})
            if not schema:
                logger.warning(f"Tool '{tool_name}' has empty schema, skipping")
                continue

            tool_def_name = schema.get("name", tool_name)
            if not tool_def_name:
                logger.warning(f"Tool '{tool_name}' has no name in schema, skipping")
                continue

            func_decl: dict = {
                "name": tool_def_name,
                "description": schema.get("description", ""),
            }
            # Gemini uses 'parameters' directly
            if "parameters" in schema:
                func_decl["parameters"] = schema["parameters"]
            elif "input_schema" in schema:
                func_decl["parameters"] = schema["input_schema"]

            function_declarations.append(func_decl)

        if function_declarations:
            payload["tools"] = [{"functionDeclarations": function_declarations}]
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}

        # Handle thinking (Gemini 2.5 models)
        thinking_budget = self._get_thinking_budget(convo)
        if thinking_budget:
            payload["generationConfig"]["thinkingConfig"] = {
                "includeThoughts": True,
                "thinkingBudget": thinking_budget,
            }

        base_url = self.provider.api_url.rstrip("/")
        model = convo.model_name

        if streaming and self.provider.streaming:
            url = f"{base_url}/v1beta/models/{model}:streamGenerateContent?alt=sse"
            return self._chat_stream(url, payload, convo, on_chunk)

        url = f"{base_url}/v1beta/models/{model}:generateContent"
        return self._chat_single(url, payload, convo)

    def _get_thinking_budget(self, convo: Conversation) -> Optional[int]:
        """Get thinking budget from conversation settings."""
        thinking_budget = getattr(convo, "thinking_budget", None)
        if thinking_budget:
            return thinking_budget

        reasoning_level = getattr(convo, "reasoning_level", None)
        if reasoning_level and reasoning_level in THINKING_BUDGET_PRESETS:
            return THINKING_BUDGET_PRESETS[reasoning_level]

        return None

    def _http_error_with_body(
        self, resp: requests.Response, exc: requests.HTTPError
    ) -> RuntimeError:
        """Build informative error from HTTP response."""
        body = ""
        error_msg = None
        error_status = None
        try:
            body = resp.text
            data = resp.json()
            err = data.get("error", {})
            error_msg = err.get("message")
            error_status = err.get("status")
        except Exception:
            pass

        msg_parts = [f"HTTP error {resp.status_code}: {resp.reason}"]
        if error_msg:
            msg_parts.append(f"Message: {error_msg}")
        if error_status:
            msg_parts.append(f"Status: {error_status}")
        if body and not error_msg:
            msg_parts.append(f"Body: {body[:500]}")

        err = RuntimeError("; ".join(msg_parts))
        try:
            err.__cause__ = exc
        except Exception:
            pass
        return err

    def _log_response_metadata(self, resp, data: dict, usage: dict) -> None:
        """Log response metadata without message content."""
        metadata = {
            "status": getattr(resp, "status_code", None),
            "model": data.get("modelVersion"),
            "usage": usage,
        }
        metadata = {k: v for k, v in metadata.items() if v}
        logger.debug("Response metadata: %s", metadata)

    def _chat_single(self, url: str, payload: dict, convo: Conversation) -> str:
        """Non-streaming chat request."""
        timeout = getattr(self.config, "timeout", None) or self.timeout
        resp = None

        try:
            logger.debug(
                "POST %s model=%s contents=%d thinking=%s temp=%s",
                url,
                convo.model_name,
                len(payload.get("contents", [])),
                payload.get("generationConfig", {}).get("thinkingConfig"),
                payload.get("generationConfig", {}).get("temperature"),
            )
            resp = self.session.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
        except requests.Timeout as e:
            raise TimeoutError(
                f"Request timed out after {timeout} seconds. "
                "Increase the timeout in config.toml or with /timeout."
            ) from e
        except requests.ConnectionError as e:
            raise ConnectionError(
                f"Failed to connect to Gemini API at {self.provider.api_url}. "
                "Check your network or API URL."
            ) from e
        except requests.HTTPError as e:
            assert resp is not None
            raise self._http_error_with_body(resp, e)

        data = resp.json()

        # Extract content from Gemini response
        content, thinking_content = self._extract_content(data)
        if thinking_content:
            logger.debug("Captured %d chars of thinking content", len(thinking_content))

        # Track tokens
        usage = data.get("usageMetadata", {})

        self._log_response_metadata(resp, data, usage)

        # Update conversation
        input_tokens = usage.get("promptTokenCount", 0)
        output_tokens = usage.get("candidatesTokenCount", 0)
        msg_meta = {
            "output_tokens": output_tokens,
            "input_tokens": input_tokens,
            "model": convo.model_name,
            "provider_id": convo.provider_id,
        }
        convo.messages.append(
            Message(
                role="assistant",
                content=content,
                thinking=thinking_content,
                meta=msg_meta,
            )
        )
        convo.tokens_in += input_tokens
        convo.tokens_out += output_tokens

        # Update context tracking
        model_cfg = self.config.get_model(convo.provider_id, convo.model_name)
        context_length = model_cfg.context or get_default_context_limit(
            convo.model_name
        )
        if context_length:
            convo.context_length_configured = context_length
            convo.context_length_used = usage.get("promptTokenCount", 0)

        return content

    def _chat_stream(
        self, url: str, payload: dict, convo: Conversation, on_chunk=None
    ) -> str:
        """Streaming chat request with SSE parsing."""
        timeout = getattr(self.config, "timeout", None) or self.timeout
        resp = None

        try:
            logger.debug(
                "POST %s model=%s contents=%d thinking=%s temp=%s stream=True",
                url,
                convo.model_name,
                len(payload.get("contents", [])),
                payload.get("generationConfig", {}).get("thinkingConfig"),
                payload.get("generationConfig", {}).get("temperature"),
            )
            resp = self.session.post(url, json=payload, timeout=timeout, stream=True)
            resp.raise_for_status()
        except requests.Timeout as e:
            raise TimeoutError(
                f"Request timed out after {timeout} seconds. "
                "Increase the timeout in config.toml or with /timeout."
            ) from e
        except requests.ConnectionError as e:
            raise ConnectionError(
                f"Failed to connect to Gemini API at {self.provider.api_url}. "
                "Check your network or API URL."
            ) from e
        except requests.HTTPError as e:
            assert resp is not None
            raise self._http_error_with_body(resp, e)

        assistant_msg = Message(role="assistant", content="")
        convo.messages.append(assistant_msg)

        total_prompt_tokens = 0
        total_candidates_tokens = 0
        thinking_content = ""

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue

            if not line.startswith("data: "):
                continue

            data_str = line[6:]
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Extract parts from candidates
            candidates = data.get("candidates", [])
            if candidates:
                candidate = candidates[0]
                parts = candidate.get("content", {}).get("parts", [])
                for part in parts:
                    if part.get("thought", False):
                        # Thinking part
                        text = part.get("text", "")
                        if text:
                            thinking_content += text
                            assistant_msg.thinking = thinking_content
                            if on_chunk:
                                try:
                                    on_chunk(assistant_msg.content)
                                except Exception:
                                    pass
                    elif "text" in part:
                        text = part["text"]
                        if text:
                            assistant_msg.content += text
                            if on_chunk:
                                try:
                                    on_chunk(assistant_msg.content)
                                except Exception:
                                    pass
                    elif "functionCall" in part:
                        fc = part["functionCall"]
                        name = fc.get("name", "")
                        args = fc.get("args", {})
                        tool_call_text = f"[Calling tool: {name}"
                        if args:
                            try:
                                tool_call_text += f" with arguments: {json.dumps(args)}"
                            except Exception:
                                tool_call_text += f" with arguments: {args}"
                        tool_call_text += "]\n"
                        assistant_msg.content += tool_call_text
                        if on_chunk:
                            try:
                                on_chunk(assistant_msg.content)
                            except Exception:
                                pass

            # Track usage from each chunk (Gemini sends cumulative usage)
            usage = data.get("usageMetadata", {})
            if usage:
                total_prompt_tokens = usage.get("promptTokenCount", total_prompt_tokens)
                total_candidates_tokens = usage.get(
                    "candidatesTokenCount", total_candidates_tokens
                )

        convo.tokens_in += total_prompt_tokens
        convo.tokens_out += total_candidates_tokens

        if thinking_content:
            assistant_msg.thinking = thinking_content
            logger.debug("Captured %d chars of thinking content", len(thinking_content))

        # Set per-message metadata
        assistant_msg.meta = {
            "output_tokens": total_candidates_tokens,
            "input_tokens": total_prompt_tokens,
            "model": convo.model_name,
            "provider_id": convo.provider_id,
        }

        # Update context tracking
        model_cfg = self.config.get_model(convo.provider_id, convo.model_name)
        context_length = model_cfg.context or get_default_context_limit(
            convo.model_name
        )
        if context_length:
            convo.context_length_configured = context_length
            convo.context_length_used = total_prompt_tokens

        # Log response metadata from streaming
        final_usage = {
            "promptTokenCount": total_prompt_tokens,
            "candidatesTokenCount": total_candidates_tokens,
        }
        self._log_response_metadata(resp, {}, final_usage)

        return assistant_msg.content

    def _extract_content(self, data: dict) -> tuple[str, str | None]:
        """Extract text and thinking content from Gemini response.

        Returns:
            Tuple of (text_content, thinking_content or None)
        """
        candidates = data.get("candidates", [])
        if not candidates:
            return "", None

        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts = []
        thinking_parts = []

        for part in parts:
            if part.get("thought", False):
                thinking_parts.append(part.get("text", ""))
            elif "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                name = fc.get("name", "")
                args = fc.get("args", {})
                tool_call_text = f"[Calling tool: {name}"
                if args:
                    try:
                        tool_call_text += f" with arguments: {json.dumps(args)}"
                    except Exception:
                        tool_call_text += f" with arguments: {args}"
                tool_call_text += "]"
                text_parts.append(tool_call_text)

        thinking = "".join(thinking_parts) if thinking_parts else None
        return "".join(text_parts), thinking
