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

"""Anthropic Claude chat client."""

import json
import logging
import os
import re
from typing import Optional

import requests  # type: ignore[import-untyped]

from .config import Config, ProviderConfig
from .conversations import Conversation, Message
from .http_retry import post_with_retry
from .model_defaults import get_default_context_limit

logger = logging.getLogger(__name__)


def _resolve_api_key(provider: ProviderConfig) -> Optional[str]:
    """Resolve API key from config or environment variable.

    Checks in order:
    1. provider.api_key from config
    2. {PROVIDER_ID}_API_KEY env var (e.g., ANTHROPIC_API_KEY)
    """
    if provider.api_key:
        return provider.api_key

    env_var = f"{provider.id.upper()}_API_KEY"
    env_key = os.environ.get(env_var)
    if env_key:
        logger.debug("Using API key from %s environment variable", env_var)
        return env_key

    return None


# Mapping from reasoning levels to thinking budget tokens (legacy thinking API)
# Values chosen to fit within Claude Sonnet 4.5's 64000 max_tokens limit
# (thinking budget + output tokens must not exceed model's max_tokens)
THINKING_BUDGET_PRESETS = {
    "low": 4000,
    "medium": 16000,
    "high": 32000,
    "max": 55000,
}

# Default max output tokens when the model entry doesn't set max_tokens
DEFAULT_MAX_TOKENS = 8192

# Above this, Anthropic recommends streaming to avoid long-request timeouts
STREAMING_MAX_TOKENS_THRESHOLD = 16000

# Claude 4.7+ models (and every 5.x model: Opus, Sonnet, Haiku, Fable, Mythos)
# require adaptive thinking + output_config.effort and reject `thinking.type=enabled`,
# `budget_tokens`, and sampling params (temperature/top_p/top_k). Opus 4.6 and
# Sonnet 4.6 still accept budget_tokens and temperature, so they keep the legacy path.
ADAPTIVE_THINKING_MIN_VERSION = (4, 7)

# Effort levels accepted by output_config.effort
ADAPTIVE_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# Matches the version in model IDs such as:
#   claude-opus-5-5, claude-fable-5-2, claude-sonnet-5, claude-opus-4-7,
#   claude-sonnet-4-20250514 (minor absent; date suffix ignored),
#   claude-3-7-sonnet-20250219 (legacy naming), anthropic.claude-opus-5-5 (Bedrock)
_CLAUDE_VERSION_RE = re.compile(
    r"claude-(?:[a-z]+-)?(\d{1,2})(?:-(\d{1,2}))?(?=-|$|@|:)"
)


def _claude_version(model_name: str) -> Optional[tuple[int, int]]:
    """Extract (major, minor) from a Claude model ID, or None if unrecognized."""
    match = _CLAUDE_VERSION_RE.search(model_name.lower())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _uses_adaptive_thinking(model_name: str) -> bool:
    version = _claude_version(model_name)
    return version is not None and version >= ADAPTIVE_THINKING_MIN_VERSION


class AnthropicChatClient:
    """Client for Anthropic Claude API."""

    def __init__(self, config: Config, provider: ProviderConfig, timeout: int):
        self.config = config
        self.provider = provider
        self.timeout = timeout
        self.session = requests.Session()
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        api_key = _resolve_api_key(provider)
        if api_key:
            headers["x-api-key"] = api_key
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

        # Build messages array - system prompt handled separately in Anthropic
        messages_payload = []
        system_text = None
        history = expanded_history if expanded_history is not None else convo.messages
        include_thinking = getattr(self.config, "include_thinking_in_history", False)

        for msg in history:
            if msg.role == "system":
                # Capture system prompt, don't add to messages
                system_text = msg.content
            elif msg.role in ("user", "assistant"):
                content = msg.content
                # Optionally include thinking content in history (disabled by default)
                if include_thinking and msg.thinking:
                    content = f"<thinking>\n{msg.thinking}\n</thinking>\n\n{content}"
                messages_payload.append({"role": msg.role, "content": content})
            # Skip 'echo', 'note', 'status', and other non-chat roles

        messages_payload.append({"role": "user", "content": new_user_message})

        # Use conversation's system_prompt if no system message in history
        if system_text is None and convo.system_prompt:
            system_text = convo.system_prompt

        # Build payload
        # Max output tokens: model config if set, otherwise default
        model_cfg = self.config.get_model(convo.provider_id, convo.model_name)
        max_tokens = model_cfg.max_tokens or DEFAULT_MAX_TOKENS
        payload: dict = {
            "model": convo.model_name,
            "max_tokens": max_tokens,
            "messages": messages_payload,
        }

        # Add system prompt if present
        if system_text:
            payload["system"] = system_text

        # Add tools if defined and enabled
        enabled_tools = []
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

            # Convert to Anthropic format: parameters -> input_schema
            tool_def = {
                "name": tool_def_name,
                "description": schema.get("description", ""),
            }
            # Anthropic uses 'input_schema' instead of 'parameters'
            if "parameters" in schema:
                tool_def["input_schema"] = schema["parameters"]
            elif "input_schema" in schema:
                tool_def["input_schema"] = schema["input_schema"]
            else:
                # Default empty schema
                tool_def["input_schema"] = {"type": "object", "properties": {}}

            enabled_tools.append(tool_def)

        if enabled_tools:
            payload["tools"] = enabled_tools

        # Handle extended thinking. Claude 4.7+ uses adaptive thinking with
        # output_config.effort and rejects budget_tokens / temperature / top_p / top_k.
        if _uses_adaptive_thinking(convo.model_name):
            reasoning_level = getattr(convo, "reasoning_level", None)
            if reasoning_level:
                payload["thinking"] = {"type": "adaptive"}
                if reasoning_level in ADAPTIVE_EFFORT_LEVELS:
                    payload["output_config"] = {"effort": reasoning_level}
        else:
            thinking_budget = self._get_thinking_budget(convo)
            if thinking_budget:
                payload["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": thinking_budget,
                }
                # When thinking is enabled, max_tokens must be > budget_tokens
                payload["max_tokens"] = max(max_tokens, thinking_budget + 4096)
                # Anthropic requires temperature=1 when thinking is enabled
                payload["temperature"] = 1.0
            else:
                # Add temperature (Anthropic supports 0.0-1.0, we clamp if needed)
                payload["temperature"] = min(1.0, convo.temperature)

        url = f"{self.provider.api_url.rstrip('/')}/v1/messages"

        if (
            not streaming
            and self.provider.streaming
            and payload["max_tokens"] > STREAMING_MAX_TOKENS_THRESHOLD
        ):
            streaming = True
            logger.debug("Forcing streaming due to max_tokens > 16000")

        if streaming and self.provider.streaming:
            payload["stream"] = True
            return self._chat_stream(url, payload, convo, on_chunk)
        return self._chat_single(url, payload, convo)

    def _get_thinking_budget(self, convo: Conversation) -> Optional[int]:
        """Get thinking budget from conversation settings."""
        # Check for explicit thinking_budget first
        thinking_budget = getattr(convo, "thinking_budget", None)
        if thinking_budget:
            return thinking_budget

        # Map reasoning_level to preset budget
        reasoning_level = getattr(convo, "reasoning_level", None)
        if reasoning_level and reasoning_level in THINKING_BUDGET_PRESETS:
            return THINKING_BUDGET_PRESETS[reasoning_level]

        return None

    def _log_response_metadata(self, resp, data: dict, usage: dict) -> None:
        """Log response metadata without message content."""
        headers = getattr(resp, "headers", None) or {}
        interesting_headers = {
            k: v
            for k, v in headers.items()
            if any(
                x in k.lower() for x in ["x-request", "anthropic", "cf-ray", "retry"]
            )
        }
        metadata = {
            "status": getattr(resp, "status_code", None),
            "model": data.get("model"),
            "id": data.get("id"),
            "type": data.get("type"),
            "usage": usage,
            "stop_reason": data.get("stop_reason"),
            "headers": interesting_headers,
        }
        metadata = {k: v for k, v in metadata.items() if v}
        logger.debug("Response metadata: %s", metadata)

    def _chat_single(self, url: str, payload: dict, convo: Conversation) -> str:
        """Non-streaming chat request."""
        timeout = getattr(self.config, "timeout", None) or self.timeout

        logger.debug(
            "POST %s model=%s messages=%d thinking=%s temp=%s",
            url,
            payload.get("model"),
            len(payload.get("messages", [])),
            payload.get("thinking"),
            payload.get("temperature"),
        )
        resp = post_with_retry(
            self.session,
            url,
            payload,
            timeout=timeout,
            max_retries=getattr(self.config, "retry_max_attempts", 8),
            base_delay=getattr(self.config, "retry_base_delay", 4.0),
            provider_name=f"Anthropic API at {self.provider.api_url}",
        )

        data = resp.json()

        # Extract content from Anthropic response format
        content, thinking_content = self._extract_content(data)
        if thinking_content:
            logger.debug("Captured %d chars of thinking content", len(thinking_content))

        # Track tokens
        usage = data.get("usage", {})

        self._log_response_metadata(resp, data, usage)

        # Update conversation
        output_tokens = usage.get("output_tokens", 0)
        input_tokens = usage.get("input_tokens", 0)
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

        # Update context tracking (config override > built-in defaults)
        model_cfg = self.config.get_model(convo.provider_id, convo.model_name)
        context_length = model_cfg.context or get_default_context_limit(
            convo.model_name
        )
        if context_length:
            convo.context_length_configured = context_length
            convo.context_length_used = usage.get("input_tokens", 0)

        return content

    def _chat_stream(
        self, url: str, payload: dict, convo: Conversation, on_chunk=None
    ) -> str:
        """Streaming chat request with SSE parsing."""
        timeout = getattr(self.config, "timeout", None) or self.timeout

        logger.debug(
            "POST %s model=%s messages=%d thinking=%s temp=%s stream=True",
            url,
            payload.get("model"),
            len(payload.get("messages", [])),
            payload.get("thinking"),
            payload.get("temperature"),
        )
        resp = post_with_retry(
            self.session,
            url,
            payload,
            timeout=timeout,
            max_retries=getattr(self.config, "retry_max_attempts", 8),
            base_delay=getattr(self.config, "retry_base_delay", 4.0),
            provider_name=f"Anthropic API at {self.provider.api_url}",
            stream=True,
        )

        assistant_msg = Message(role="assistant", content="")
        convo.messages.append(assistant_msg)

        total_input_tokens = 0
        total_output_tokens = 0
        current_event = None
        thinking_content = ""  # Accumulate thinking blocks
        current_tool_use = None  # Track current tool use block being built

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue

            # Parse SSE format
            if line.startswith("event: "):
                current_event = line[7:]
                continue

            if not line.startswith("data: "):
                continue

            data_str = line[6:]
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            event_type = data.get("type", current_event)

            if event_type == "message_start":
                # Initial message with usage info
                message = data.get("message", {})
                usage = message.get("usage", {})
                total_input_tokens = usage.get("input_tokens", 0)

            elif event_type == "content_block_start":
                # Log content block starts to identify thinking blocks
                block = data.get("content_block", {})
                block_type = block.get("type")
                logger.debug("content_block_start type=%s", block_type)

                # Start tracking tool use block
                if block_type == "tool_use":
                    current_tool_use = {
                        "name": block.get("name"),
                        "id": block.get("id"),
                        "input": "",  # Will accumulate JSON deltas
                    }

            elif event_type == "content_block_delta":
                # Text content delta
                delta = data.get("delta", {})
                delta_type = delta.get("type")
                # Log all delta types to help debug thinking capture
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "content_block_delta type=%s keys=%s",
                        delta_type,
                        list(delta.keys()),
                    )
                if delta_type == "text_delta":
                    text = delta.get("text", "")
                    if text:
                        assistant_msg.content += text
                        if on_chunk:
                            try:
                                on_chunk(assistant_msg.content)
                            except Exception:
                                pass
                # Handle thinking blocks (extended thinking)
                elif delta_type == "thinking_delta":
                    thinking_text = delta.get("thinking", "")
                    if thinking_text:
                        thinking_content += thinking_text
                        # Update message thinking in real-time for streaming display
                        assistant_msg.thinking = thinking_content
                        if on_chunk:
                            try:
                                on_chunk(assistant_msg.content)
                            except Exception:
                                pass
                # Handle tool use input deltas
                elif delta_type == "input_json_delta":
                    if current_tool_use is not None:
                        partial_json = delta.get("partial_json", "")
                        current_tool_use["input"] += partial_json

            elif event_type == "content_block_stop":
                # Finalize tool use block if we were building one
                if current_tool_use is not None:
                    name = current_tool_use.get("name")
                    input_json = current_tool_use.get("input", "")
                    if name:
                        tool_call_text = f"[Calling tool: {name}"
                        if input_json:
                            try:
                                # Parse and re-serialize for clean formatting
                                tool_input = json.loads(input_json)
                                tool_call_text += (
                                    f" with arguments: {json.dumps(tool_input)}"
                                )
                            except Exception:
                                tool_call_text += f" with arguments: {input_json}"
                        tool_call_text += "]\n"
                        assistant_msg.content += tool_call_text
                        if on_chunk:
                            try:
                                on_chunk(assistant_msg.content)
                            except Exception:
                                pass
                    current_tool_use = None

            elif event_type == "message_delta":
                # Final usage stats
                usage = data.get("usage", {})
                total_output_tokens = usage.get("output_tokens", 0)

            elif event_type == "message_stop":
                # Stream complete
                break

            elif event_type == "error":
                error = data.get("error", {})
                raise RuntimeError(
                    f"Anthropic API error: {error.get('message', 'Unknown error')}"
                )

        convo.tokens_in += total_input_tokens
        convo.tokens_out += total_output_tokens

        # Set thinking content if captured
        if thinking_content:
            assistant_msg.thinking = thinking_content
            logger.debug("Captured %d chars of thinking content", len(thinking_content))

        # Set per-message metadata
        assistant_msg.meta = {
            "output_tokens": total_output_tokens,
            "input_tokens": total_input_tokens,
            "model": convo.model_name,
            "provider_id": convo.provider_id,
        }

        # Update context tracking (config override > built-in defaults)
        model_cfg = self.config.get_model(convo.provider_id, convo.model_name)
        context_length = model_cfg.context or get_default_context_limit(
            convo.model_name
        )
        if context_length:
            convo.context_length_configured = context_length
            convo.context_length_used = total_input_tokens

        # Log response metadata from streaming
        final_usage = {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
        }
        self._log_response_metadata(resp, {}, final_usage)

        return assistant_msg.content

    def _extract_content(self, data: dict) -> tuple[str, str | None]:
        """Extract text and thinking content from Anthropic response.

        Returns:
            Tuple of (text_content, thinking_content or None)
        """
        content_blocks = data.get("content", [])
        text_parts = []
        thinking_parts = []

        for block in content_blocks:
            block_type = block.get("type")

            if block_type == "text":
                text_parts.append(block.get("text", ""))
            elif block_type == "thinking":
                thinking_parts.append(block.get("thinking", ""))
            elif block_type == "tool_use":
                # Handle tool calls
                name = block.get("name")
                tool_input = block.get("input", {})
                if name:
                    tool_call_text = f"[Calling tool: {name}"
                    if tool_input:
                        try:
                            tool_call_text += (
                                f" with arguments: {json.dumps(tool_input)}"
                            )
                        except Exception:
                            tool_call_text += f" with arguments: {tool_input}"
                    tool_call_text += "]"
                    text_parts.append(tool_call_text)

        thinking = "".join(thinking_parts) if thinking_parts else None
        return "".join(text_parts), thinking
