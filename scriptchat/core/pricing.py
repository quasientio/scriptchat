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

"""Pricing data for cloud LLM providers.

Prices are in USD per million tokens (input/output).
Last updated: December 2024
"""

from typing import Optional

# Pricing data: model_name_pattern -> (input_price_per_1M, output_price_per_1M)
# Prices are approximate and may change. Users should verify current pricing.
PRICING_DATA = {
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.150, 0.600),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4": (30.00, 60.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1": (15.00, 60.00),
    "o1-mini": (3.00, 12.00),
    "o1-preview": (15.00, 60.00),
    "o3-mini": (1.10, 4.40),
    # Anthropic Claude
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-opus": (15.00, 75.00),
    "claude-3-sonnet": (3.00, 15.00),
    "claude-3-haiku": (0.25, 1.25),
    "claude-2.1": (8.00, 24.00),
    "claude-2": (8.00, 24.00),
    # DeepSeek
    "deepseek-chat": (0.14, 0.28),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-v3": (0.27, 1.10),
    # Google Gemini
    "gemini-2.0-flash-exp": (0.00, 0.00),  # Free tier
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.0-pro": (0.50, 1.50),
}


def get_pricing(
    model_name: str, provider_id: Optional[str] = None
) -> Optional[tuple[float, float]]:
    """Get pricing for a model.

    Args:
        model_name: Model name to look up
        provider_id: Optional provider ID for disambiguation

    Returns:
        Tuple of (input_price_per_1M_tokens, output_price_per_1M_tokens) or None
    """
    if not model_name:
        return None

    model_lower = model_name.lower()

    # Try exact match first
    if model_lower in PRICING_DATA:
        return PRICING_DATA[model_lower]

    # Try prefix match (e.g., "gpt-4o-2024-11-20" matches "gpt-4o")
    for pattern, pricing in PRICING_DATA.items():
        if model_lower.startswith(pattern):
            return pricing

    # No pricing data available
    return None


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model_name: str,
    provider_id: Optional[str] = None,
) -> Optional[float]:
    """Estimate cost for token usage.

    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        model_name: Model name
        provider_id: Optional provider ID for disambiguation

    Returns:
        Estimated cost in USD, or None if pricing unavailable
    """
    pricing = get_pricing(model_name, provider_id)
    if not pricing:
        return None

    input_price_per_1m, output_price_per_1m = pricing

    # Calculate cost (convert tokens to millions)
    input_cost = (input_tokens / 1_000_000) * input_price_per_1m
    output_cost = (output_tokens / 1_000_000) * output_price_per_1m

    return input_cost + output_cost


def format_cost(cost: Optional[float]) -> str:
    """Format cost as currency string.

    Args:
        cost: Cost in USD or None

    Returns:
        Formatted string like "$0.0023" or "N/A"
    """
    if cost is None:
        return "N/A"

    if cost < 0.0001:
        return f"${cost:.6f}"
    elif cost < 0.01:
        return f"${cost:.4f}"
    else:
        return f"${cost:.2f}"
