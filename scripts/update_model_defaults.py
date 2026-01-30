#!/usr/bin/env python3
"""Update model_defaults.py and pricing.py from LiteLLM's pricing data.

Fetches model context limits and pricing from:
https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json

Usage:
    python scripts/update_model_defaults.py
"""

import json
import re
import urllib.request
from pathlib import Path

LITELLM_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
DEFAULTS_FILE = (
    Path(__file__).parent.parent / "scriptchat" / "core" / "model_defaults.py"
)
PRICING_FILE = Path(__file__).parent.parent / "scriptchat" / "core" / "pricing.py"

# Providers we care about (direct API access, not routers like bedrock/azure)
PROVIDERS_OF_INTEREST = {
    "openai",
    "anthropic",
    "deepseek",
    "gemini",
    "mistral",
    "xai",
    "cohere_chat",
    "fireworks_ai",
}


def fetch_litellm_data() -> dict:
    """Fetch and parse LiteLLM model data."""
    print(f"Fetching {LITELLM_URL}...")

    with urllib.request.urlopen(LITELLM_URL, timeout=30) as response:  # nosec B310
        return json.loads(response.read().decode("utf-8"))


def simplify_model_name(name: str, provider: str = "") -> str | None:
    """Simplify model name for prefix matching.

    Examples:
        gpt-4o-2024-08-06 -> gpt-4o
        claude-3-5-sonnet-20241022 -> claude-3-5-sonnet
        deepseek/deepseek-chat -> deepseek-chat
        fireworks_ai/accounts/fireworks/models/deepseek-v3 -> accounts/fireworks/models/deepseek-v3
    """
    # Handle Fireworks AI - keep the accounts/fireworks/models/... path
    if provider == "fireworks_ai" and name.startswith("fireworks_ai/"):
        name = name[len("fireworks_ai/") :]
        # Don't simplify Fireworks model names further - users need the full path
        return name.lower()

    # Remove provider prefix if present (e.g., "deepseek/deepseek-chat", "gemini/gemini-pro")
    if "/" in name and not name.startswith("ft:") and not name.startswith("accounts/"):
        name = name.split("/")[-1]

    # Remove fine-tuned prefixes
    if name.startswith("ft:"):
        return None

    # Remove date suffixes (YYYY-MM-DD or YYYYMMDD)
    name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name)
    name = re.sub(r"-\d{8}$", "", name)

    # Remove version suffixes like -001, -002, -v1, -v2
    name = re.sub(r"-\d{3}$", "", name)
    name = re.sub(r"-v\d+$", "", name)

    # Remove -latest suffix
    name = re.sub(r"-latest$", "", name)

    return name.lower()


def categorize_by_provider(model_name: str, provider: str) -> str:
    """Map litellm_provider to our display categories."""
    provider_map = {
        "openai": "OpenAI",
        "anthropic": "Anthropic",
        "deepseek": "DeepSeek",
        "gemini": "Google Gemini",
        "mistral": "Mistral",
        "xai": "xAI",
        "cohere_chat": "Cohere",
        "fireworks_ai": "Fireworks AI",
    }
    return provider_map.get(provider, "Other")


def process_models(data: dict) -> tuple[dict[str, int], dict[str, tuple[float, float]]]:
    """Process LiteLLM data into context limits and pricing dicts.

    Returns:
        (context_limits, pricing_data) where:
        - context_limits: {simplified_name: max_input_tokens}
        - pricing_data: {simplified_name: (input_per_1M, output_per_1M)}
    """
    context_limits: dict[str, int] = {}
    pricing_data: dict[str, tuple[float, float]] = {}

    for model_name, info in data.items():
        provider = info.get("litellm_provider", "")

        # Only process providers we care about
        if provider not in PROVIDERS_OF_INTEREST:
            continue

        # Only process chat models
        if info.get("mode") != "chat":
            continue

        # Simplify the model name
        simple_name = simplify_model_name(model_name, provider)
        if not simple_name:
            continue

        # Extract context limit
        max_tokens = info.get("max_input_tokens")
        if max_tokens and isinstance(max_tokens, int):
            # Keep the larger value if we've seen this model before
            if (
                simple_name not in context_limits
                or max_tokens > context_limits[simple_name]
            ):
                context_limits[simple_name] = max_tokens

        # Extract pricing (convert from per-token to per-million)
        input_cost = info.get("input_cost_per_token")
        output_cost = info.get("output_cost_per_token")
        if input_cost is not None and output_cost is not None:
            input_per_1m = round(input_cost * 1_000_000, 4)
            output_per_1m = round(output_cost * 1_000_000, 4)

            # Only add if we have actual pricing (not both zero unless it's free)
            if (
                input_per_1m > 0
                or output_per_1m > 0
                or (input_per_1m == 0 and output_per_1m == 0)
            ):
                # Keep the entry if new or overwrite with a canonical name pattern
                if simple_name not in pricing_data:
                    pricing_data[simple_name] = (input_per_1m, output_per_1m)

    return context_limits, pricing_data


def group_by_provider_category(
    models: dict, data: dict
) -> dict[str, list[tuple[str, int | tuple[float, float]]]]:
    """Group models by provider category for organized output."""
    # Build a lookup from simple name to original info
    name_to_provider: dict[str, str] = {}
    for model_name, info in data.items():
        provider = info.get("litellm_provider", "")
        if provider in PROVIDERS_OF_INTEREST:
            simple = simplify_model_name(model_name, provider)
            if simple:
                name_to_provider[simple] = provider

    groups: dict[str, list[tuple[str, int | tuple[float, float]]]] = {
        "OpenAI": [],
        "Anthropic": [],
        "DeepSeek": [],
        "Google Gemini": [],
        "Mistral": [],
        "xAI": [],
        "Cohere": [],
        "Fireworks AI": [],
        "Other": [],
    }

    for name, value in sorted(models.items()):
        provider = name_to_provider.get(name, "")
        category = categorize_by_provider(name, provider)
        groups[category].append((name, value))

    return groups


def generate_model_defaults(context_limits: dict[str, int], data: dict) -> str:
    """Generate model_defaults.py content."""
    groups = group_by_provider_category(context_limits, data)

    lines = [
        '"""Default context window limits for well-known LLM models.',
        "",
        "This module provides built-in context limits for common models so that",
        "context usage % can be displayed in the status bar without requiring",
        "explicit configuration.",
        "",
        "Data sourced from: https://github.com/BerriAI/litellm",
        "",
        "To update these defaults from upstream, run:",
        "    python scripts/update_model_defaults.py",
        "",
        "For models not in upstream, add them to model_defaults_extra.py instead.",
        "That file is never overwritten by the update script.",
        "",
        "Precedence: User config > model_defaults_extra > this file",
        '"""',
        "",
        "from .model_defaults_extra import MODEL_CONTEXT_LIMITS_EXTRA",
        "",
        "# Model name -> context window size in tokens",
        "# Use lowercase keys for case-insensitive matching",
        "MODEL_CONTEXT_LIMITS: dict[str, int] = {",
    ]

    for category, model_list in groups.items():
        if not model_list:
            continue
        lines.append(f"    # {category} models")
        for model, context in sorted(model_list):
            lines.append(f'    "{model}": {context},')

    lines.append("}")
    lines.append("")
    lines.append("")
    lines.append("def get_default_context_limit(model_name: str) -> int | None:")
    lines.append('    """Get the default context limit for a model.')
    lines.append("")
    lines.append("    Checks model_defaults_extra first, then this file's defaults.")
    lines.append("    Uses fuzzy matching: first tries exact match, then prefix match.")
    lines.append("    For example, 'gpt-4o-2024-08-06' will match 'gpt-4o'.")
    lines.append("")
    lines.append("    Args:")
    lines.append("        model_name: The model name to look up")
    lines.append("")
    lines.append("    Returns:")
    lines.append("        Context limit in tokens, or None if unknown")
    lines.append('    """')
    lines.append("    name_lower = model_name.lower()")
    lines.append("")
    lines.append(
        "    # Check both dicts: extras first (higher priority), then upstream defaults"
    )
    lines.append(
        "    for limits_dict in (MODEL_CONTEXT_LIMITS_EXTRA, MODEL_CONTEXT_LIMITS):"
    )
    lines.append("        # Try exact match first")
    lines.append("        if name_lower in limits_dict:")
    lines.append("            return limits_dict[name_lower]")
    lines.append("")
    lines.append("    # Try prefix match across both dicts (longest match wins)")
    lines.append("    best_match = None")
    lines.append("    best_length = 0")
    lines.append("")
    lines.append(
        "    for limits_dict in (MODEL_CONTEXT_LIMITS_EXTRA, MODEL_CONTEXT_LIMITS):"
    )
    lines.append("        for known_model, limit in limits_dict.items():")
    lines.append(
        "            if name_lower.startswith(known_model) and len(known_model) > best_length:"
    )
    lines.append("                best_match = limit")
    lines.append("                best_length = len(known_model)")
    lines.append("")
    lines.append("    return best_match")
    lines.append("")

    return "\n".join(lines)


def generate_pricing(pricing_data: dict[str, tuple[float, float]], data: dict) -> str:
    """Generate pricing.py content."""
    groups = group_by_provider_category(pricing_data, data)

    lines = [
        "# Copyright 2024 ScriptChat contributors",
        "#",
        '# Licensed under the Apache License, Version 2.0 (the "License");',
        "# you may not use this file except in compliance with the License.",
        "# You may obtain a copy of the License at",
        "#",
        "#     http://www.apache.org/licenses/LICENSE-2.0",
        "#",
        "# Unless required by applicable law or agreed to in writing, software",
        '# distributed under the License is distributed on an "AS IS" BASIS,',
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
        "# See the License for the specific language governing permissions and",
        "# limitations under the License.",
        "",
        '"""Pricing data for cloud LLM providers.',
        "",
        "Prices are in USD per million tokens (input/output).",
        "Data sourced from: https://github.com/BerriAI/litellm",
        "",
        "To update pricing, run:",
        "    python scripts/update_model_defaults.py",
        '"""',
        "",
        "",
        "# Pricing data: model_name_pattern -> (input_price_per_1M, output_price_per_1M)",
        "# Prices are approximate and may change. Users should verify current pricing.",
        "PRICING_DATA: dict[str, tuple[float, float]] = {",
    ]

    for category, model_list in groups.items():
        if not model_list:
            continue
        lines.append(f"    # {category}")
        for model, pricing in sorted(model_list):
            if isinstance(pricing, tuple):
                input_price, output_price = pricing
                lines.append(f'    "{model}": ({input_price}, {output_price}),')

    lines.append("}")
    lines.append("")
    lines.append("")
    lines.append("def get_pricing(")
    lines.append("    model_name: str, provider_id: str | None = None")
    lines.append(") -> tuple[float, float] | None:")
    lines.append('    """Get pricing for a model.')
    lines.append("")
    lines.append("    Args:")
    lines.append("        model_name: Model name to look up")
    lines.append("        provider_id: Optional provider ID for disambiguation")
    lines.append("")
    lines.append("    Returns:")
    lines.append(
        "        Tuple of (input_price_per_1M_tokens, output_price_per_1M_tokens) or None"
    )
    lines.append('    """')
    lines.append("    if not model_name:")
    lines.append("        return None")
    lines.append("")
    lines.append("    model_lower = model_name.lower()")
    lines.append("")
    lines.append("    # Try exact match first")
    lines.append("    if model_lower in PRICING_DATA:")
    lines.append("        return PRICING_DATA[model_lower]")
    lines.append("")
    lines.append('    # Try prefix match (e.g., "gpt-4o-2024-11-20" matches "gpt-4o")')
    lines.append("    # Use longest match to avoid 'gpt-4' matching before 'gpt-4o'")
    lines.append("    best_match = None")
    lines.append("    best_length = 0")
    lines.append("")
    lines.append("    for pattern, pricing in PRICING_DATA.items():")
    lines.append(
        "        if model_lower.startswith(pattern) and len(pattern) > best_length:"
    )
    lines.append("            best_match = pricing")
    lines.append("            best_length = len(pattern)")
    lines.append("")
    lines.append("    return best_match")
    lines.append("")
    lines.append("")
    lines.append("def estimate_cost(")
    lines.append("    input_tokens: int,")
    lines.append("    output_tokens: int,")
    lines.append("    model_name: str,")
    lines.append("    provider_id: str | None = None,")
    lines.append(") -> float | None:")
    lines.append('    """Estimate cost for token usage.')
    lines.append("")
    lines.append("    Args:")
    lines.append("        input_tokens: Number of input tokens")
    lines.append("        output_tokens: Number of output tokens")
    lines.append("        model_name: Model name")
    lines.append("        provider_id: Optional provider ID for disambiguation")
    lines.append("")
    lines.append("    Returns:")
    lines.append("        Estimated cost in USD, or None if pricing unavailable")
    lines.append('    """')
    lines.append("    pricing = get_pricing(model_name, provider_id)")
    lines.append("    if not pricing:")
    lines.append("        return None")
    lines.append("")
    lines.append("    input_price_per_1m, output_price_per_1m = pricing")
    lines.append("")
    lines.append("    # Calculate cost (convert tokens to millions)")
    lines.append("    input_cost = (input_tokens / 1_000_000) * input_price_per_1m")
    lines.append("    output_cost = (output_tokens / 1_000_000) * output_price_per_1m")
    lines.append("")
    lines.append("    return input_cost + output_cost")
    lines.append("")
    lines.append("")
    lines.append("def format_cost(cost: float | None) -> str:")
    lines.append('    """Format cost as currency string.')
    lines.append("")
    lines.append("    Args:")
    lines.append("        cost: Cost in USD or None")
    lines.append("")
    lines.append("    Returns:")
    lines.append('        Formatted string like "$0.0023" or "N/A"')
    lines.append('    """')
    lines.append("    if cost is None:")
    lines.append('        return "N/A"')
    lines.append("")
    lines.append("    if cost < 0.0001:")
    lines.append('        return f"${cost:.6f}"')
    lines.append("    elif cost < 0.01:")
    lines.append('        return f"${cost:.4f}"')
    lines.append("    else:")
    lines.append('        return f"${cost:.2f}"')
    lines.append("")

    return "\n".join(lines)


def load_existing_dict(file_path: Path, var_name: str) -> dict:
    """Load an existing dictionary from a Python file."""
    if not file_path.exists():
        return {}

    import importlib.util

    spec = importlib.util.spec_from_file_location("module", file_path)
    if spec is None or spec.loader is None:
        return {}
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        return getattr(module, var_name, {})
    except Exception:
        return {}


def print_diff_summary(name: str, old: dict, new: dict):
    """Print a summary of changes."""
    old_keys = set(old.keys())
    new_keys = set(new.keys())

    added = new_keys - old_keys
    removed = old_keys - new_keys
    changed = {k for k in old_keys & new_keys if old[k] != new[k]}

    if added:
        print(f"  Added ({len(added)}): {', '.join(sorted(list(added)[:10]))}")
        if len(added) > 10:
            print(f"    ... and {len(added) - 10} more")
    if removed:
        print(f"  Removed ({len(removed)}): {', '.join(sorted(list(removed)[:10]))}")
        if len(removed) > 10:
            print(f"    ... and {len(removed) - 10} more")
    if changed:
        print(f"  Changed ({len(changed)}): {', '.join(sorted(list(changed)[:10]))}")
        if len(changed) > 10:
            print(f"    ... and {len(changed) - 10} more")
    if not (added or removed or changed):
        print("  No changes")


def main():
    """Main entry point."""
    try:
        # Fetch data
        data = fetch_litellm_data()
        print(f"Fetched {len(data)} model entries")

        # Process into context limits and pricing
        context_limits, pricing_data = process_models(data)
        print(
            f"Extracted {len(context_limits)} context limits, {len(pricing_data)} pricing entries"
        )

        if not context_limits and not pricing_data:
            print("Warning: No data extracted. Keeping existing files.")
            return

        # Load existing data for comparison
        existing_contexts = load_existing_dict(DEFAULTS_FILE, "MODEL_CONTEXT_LIMITS")
        existing_pricing = load_existing_dict(PRICING_FILE, "PRICING_DATA")

        # Generate and write model_defaults.py
        defaults_content = generate_model_defaults(context_limits, data)
        DEFAULTS_FILE.write_text(defaults_content)
        print(f"\nUpdated {DEFAULTS_FILE}")
        print_diff_summary("context limits", existing_contexts, context_limits)

        # Generate and write pricing.py
        pricing_content = generate_pricing(pricing_data, data)
        PRICING_FILE.write_text(pricing_content)
        print(f"\nUpdated {PRICING_FILE}")
        print_diff_summary("pricing", existing_pricing, pricing_data)

    except urllib.error.URLError as e:
        print(f"Error fetching data: {e}")
        raise SystemExit(1)
    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
