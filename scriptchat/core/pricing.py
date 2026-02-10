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
Data sourced from: https://github.com/BerriAI/litellm

To update pricing, run:
    python scripts/update_model_defaults.py
"""

# Pricing data: model_name_pattern -> (input_price_per_1M, output_price_per_1M)
# Prices are approximate and may change. Users should verify current pricing.
PRICING_DATA: dict[str, tuple[float, float]] = {
    # OpenAI
    "chatgpt-4o": (5.0, 15.0),
    "gpt-3.5-turbo": (0.5, 1.5),
    "gpt-3.5-turbo-0125": (0.5, 1.5),
    "gpt-3.5-turbo-0301": (1.5, 2.0),
    "gpt-3.5-turbo-0613": (1.5, 2.0),
    "gpt-3.5-turbo-1106": (1.0, 2.0),
    "gpt-3.5-turbo-16k": (3.0, 4.0),
    "gpt-3.5-turbo-16k-0613": (3.0, 4.0),
    "gpt-4": (30.0, 60.0),
    "gpt-4-0125-preview": (10.0, 30.0),
    "gpt-4-0314": (30.0, 60.0),
    "gpt-4-0613": (30.0, 60.0),
    "gpt-4-1106-preview": (10.0, 30.0),
    "gpt-4-1106-vision-preview": (10.0, 30.0),
    "gpt-4-32k": (60.0, 120.0),
    "gpt-4-32k-0314": (60.0, 120.0),
    "gpt-4-32k-0613": (60.0, 120.0),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4-turbo-preview": (10.0, 30.0),
    "gpt-4-vision-preview": (10.0, 30.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "gpt-4.5-preview": (75.0, 150.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-audio-preview": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4o-mini-audio-preview": (0.15, 0.6),
    "gpt-4o-mini-realtime-preview": (0.6, 2.4),
    "gpt-4o-mini-search-preview": (0.15, 0.6),
    "gpt-4o-realtime-preview": (5.0, 20.0),
    "gpt-4o-search-preview": (2.5, 10.0),
    "gpt-5": (1.25, 10.0),
    "gpt-5-chat": (1.25, 10.0),
    "gpt-5-mini": (0.25, 2.0),
    "gpt-5-nano": (0.05, 0.4),
    "gpt-5.1": (1.25, 10.0),
    "gpt-5.1-chat": (1.25, 10.0),
    "gpt-5.2": (1.75, 14.0),
    "gpt-5.2-chat": (1.75, 14.0),
    "gpt-audio": (2.5, 10.0),
    "gpt-audio-mini": (0.6, 2.4),
    "gpt-realtime": (4.0, 16.0),
    "gpt-realtime-mini": (0.6, 2.4),
    "o1": (15.0, 60.0),
    "o1-mini": (1.1, 4.4),
    "o1-preview": (15.0, 60.0),
    "o3": (2.0, 8.0),
    "o3-mini": (1.1, 4.4),
    "o4-mini": (1.1, 4.4),
    # Anthropic
    "claude-3-5-haiku": (0.8, 4.0),
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-3-7-sonnet": (3.0, 15.0),
    "claude-3-haiku": (0.25, 1.25),
    "claude-3-opus": (15.0, 75.0),
    "claude-4-opus": (15.0, 75.0),
    "claude-4-sonnet": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-opus-4": (15.0, 75.0),
    "claude-opus-4-1": (15.0, 75.0),
    "claude-opus-4-5": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    # DeepSeek
    "deepseek": (0.27, 1.1),
    "deepseek-chat": (0.28, 0.42),
    "deepseek-coder": (0.14, 0.28),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-reasoner": (0.28, 0.42),
    "deepseek-v3.2": (0.28, 0.4),
    # Google Gemini
    "gemini-1.5-flash": (0.075, 0.3),
    "gemini-1.5-flash-8b": (0, 0),
    "gemini-1.5-flash-8b-exp-0827": (0, 0),
    "gemini-1.5-flash-8b-exp-0924": (0, 0),
    "gemini-1.5-flash-exp-0827": (0, 0),
    "gemini-1.5-pro": (3.5, 10.5),
    "gemini-1.5-pro-exp-0801": (3.5, 10.5),
    "gemini-1.5-pro-exp-0827": (0, 0),
    "gemini-2.0-flash": (0.1, 0.4),
    "gemini-2.0-flash-exp": (0, 0),
    "gemini-2.0-flash-lite": (0.075, 0.3),
    "gemini-2.0-flash-lite-preview-02-05": (0.075, 0.3),
    "gemini-2.0-flash-live": (0.35, 1.5),
    "gemini-2.0-flash-preview-image-generation": (0.1, 0.4),
    "gemini-2.0-flash-thinking-exp": (0, 0),
    "gemini-2.0-flash-thinking-exp-01-21": (0, 0),
    "gemini-2.0-pro-exp-02-05": (0, 0),
    "gemini-2.5-computer-use-preview-10-2025": (1.25, 10.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-2.5-flash-lite": (0.1, 0.4),
    "gemini-2.5-flash-lite-preview-06-17": (0.1, 0.4),
    "gemini-2.5-flash-lite-preview-09-2025": (0.1, 0.4),
    "gemini-2.5-flash-preview-04-17": (0.15, 0.6),
    "gemini-2.5-flash-preview-05-20": (0.3, 2.5),
    "gemini-2.5-flash-preview-09-2025": (0.3, 2.5),
    "gemini-2.5-flash-preview-tts": (0.15, 0.6),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-pro-exp-03-25": (0.0, 0.0),
    "gemini-2.5-pro-preview-03-25": (1.25, 10.0),
    "gemini-2.5-pro-preview-05-06": (1.25, 10.0),
    "gemini-2.5-pro-preview-06-05": (1.25, 10.0),
    "gemini-2.5-pro-preview-tts": (1.25, 10.0),
    "gemini-3-flash-preview": (0.5, 3.0),
    "gemini-3-pro-preview": (2.0, 12.0),
    "gemini-exp-1114": (0, 0),
    "gemini-exp-1206": (0, 0),
    "gemini-flash": (0.3, 2.5),
    "gemini-flash-lite": (0.1, 0.4),
    "gemini-gemma-2-27b-it": (0.35, 1.05),
    "gemini-gemma-2-9b-it": (0.35, 1.05),
    "gemini-live-2.5-flash-preview-native-audio-09-2025": (0.3, 2.0),
    "gemini-pro": (0.35, 1.05),
    "gemini-pro-vision": (0.35, 1.05),
    "gemini-robotics-er-1.5-preview": (0.3, 2.5),
    "gemma-3-27b-it": (0, 0),
    "learnlm-1.5-pro-experimental": (0, 0),
    # Mistral
    "codestral": (1.0, 3.0),
    "codestral-2405": (1.0, 3.0),
    "codestral-2508": (0.3, 0.9),
    "codestral-mamba": (0.25, 0.25),
    "devstral-2512": (0.4, 2.0),
    "devstral-medium-2507": (0.4, 2.0),
    "devstral-small-2505": (0.1, 0.3),
    "devstral-small-2507": (0.1, 0.3),
    "labs-devstral-small-2512": (0.1, 0.3),
    "magistral-medium": (2.0, 5.0),
    "magistral-medium-2506": (2.0, 5.0),
    "magistral-medium-2509": (2.0, 5.0),
    "magistral-small": (0.5, 1.5),
    "magistral-small-2506": (0.5, 1.5),
    "mistral-large": (2.0, 6.0),
    "mistral-large-2402": (4.0, 12.0),
    "mistral-large-2407": (3.0, 9.0),
    "mistral-large-2411": (2.0, 6.0),
    "mistral-large-3": (0.5, 1.5),
    "mistral-medium": (2.7, 8.1),
    "mistral-medium-2312": (2.7, 8.1),
    "mistral-medium-2505": (0.4, 2.0),
    "mistral-small": (0.1, 0.3),
    "mistral-tiny": (0.25, 0.25),
    "open-codestral-mamba": (0.25, 0.25),
    "open-mistral-7b": (0.25, 0.25),
    "open-mistral-nemo": (0.3, 0.3),
    "open-mistral-nemo-2407": (0.3, 0.3),
    "open-mixtral-8x22b": (2.0, 6.0),
    "open-mixtral-8x7b": (0.7, 0.7),
    "pixtral-12b-2409": (0.15, 0.15),
    "pixtral-large": (2.0, 6.0),
    "pixtral-large-2411": (2.0, 6.0),
    # xAI
    "grok-2": (2.0, 10.0),
    "grok-2-1212": (2.0, 10.0),
    "grok-2-vision": (2.0, 10.0),
    "grok-2-vision-1212": (2.0, 10.0),
    "grok-3": (3.0, 15.0),
    "grok-3-beta": (3.0, 15.0),
    "grok-3-fast": (5.0, 25.0),
    "grok-3-fast-beta": (5.0, 25.0),
    "grok-3-mini": (0.3, 0.5),
    "grok-3-mini-beta": (0.3, 0.5),
    "grok-3-mini-fast": (0.6, 4.0),
    "grok-3-mini-fast-beta": (0.6, 4.0),
    "grok-4": (3.0, 15.0),
    "grok-4-0709": (3.0, 15.0),
    "grok-4-1-fast": (0.2, 0.5),
    "grok-4-1-fast-non-reasoning": (0.2, 0.5),
    "grok-4-1-fast-reasoning": (0.2, 0.5),
    "grok-4-fast-non-reasoning": (0.2, 0.5),
    "grok-4-fast-reasoning": (0.2, 0.5),
    "grok-beta": (5.0, 15.0),
    "grok-code-fast": (0.2, 1.5),
    "grok-code-fast-1": (0.2, 1.5),
    "grok-code-fast-1-0825": (0.2, 1.5),
    "grok-vision-beta": (5.0, 15.0),
    # Cohere
    "command-a-03-2025": (2.5, 10.0),
    "command-light": (0.3, 0.6),
    "command-r": (0.15, 0.6),
    "command-r-08-2024": (0.15, 0.6),
    "command-r-plus": (2.5, 10.0),
    "command-r-plus-08-2024": (2.5, 10.0),
    "command-r7b-12-2024": (0.15, 0.0375),
    # Fireworks AI
    "accounts/fireworks/models/chronos-hermes-13b-v2": (0.2, 0.2),
    "accounts/fireworks/models/code-llama-13b": (0.2, 0.2),
    "accounts/fireworks/models/code-llama-13b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/code-llama-13b-python": (0.2, 0.2),
    "accounts/fireworks/models/code-llama-34b": (0.9, 0.9),
    "accounts/fireworks/models/code-llama-34b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/code-llama-34b-python": (0.9, 0.9),
    "accounts/fireworks/models/code-llama-70b": (0.9, 0.9),
    "accounts/fireworks/models/code-llama-70b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/code-llama-70b-python": (0.9, 0.9),
    "accounts/fireworks/models/code-llama-7b": (0.2, 0.2),
    "accounts/fireworks/models/code-llama-7b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/code-llama-7b-python": (0.2, 0.2),
    "accounts/fireworks/models/code-qwen-1p5-7b": (0.2, 0.2),
    "accounts/fireworks/models/codegemma-2b": (0.1, 0.1),
    "accounts/fireworks/models/codegemma-7b": (0.2, 0.2),
    "accounts/fireworks/models/cogito-671b-v2-p1": (1.2, 1.2),
    "accounts/fireworks/models/cogito-v1-preview-llama-3b": (0.1, 0.1),
    "accounts/fireworks/models/cogito-v1-preview-llama-70b": (0.9, 0.9),
    "accounts/fireworks/models/cogito-v1-preview-llama-8b": (0.2, 0.2),
    "accounts/fireworks/models/cogito-v1-preview-qwen-14b": (0.2, 0.2),
    "accounts/fireworks/models/cogito-v1-preview-qwen-32b": (0.9, 0.9),
    "accounts/fireworks/models/dbrx-instruct": (1.2, 1.2),
    "accounts/fireworks/models/deepseek-coder-1b-base": (0.1, 0.1),
    "accounts/fireworks/models/deepseek-coder-33b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/deepseek-coder-7b-base": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-coder-7b-base-v1p5": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-coder-7b-instruct-v1p5": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-coder-v2-instruct": (1.2, 1.2),
    "accounts/fireworks/models/deepseek-coder-v2-lite-base": (0.5, 0.5),
    "accounts/fireworks/models/deepseek-coder-v2-lite-instruct": (0.5, 0.5),
    "accounts/fireworks/models/deepseek-prover-v2": (1.2, 1.2),
    "accounts/fireworks/models/deepseek-r1": (3.0, 8.0),
    "accounts/fireworks/models/deepseek-r1-0528": (3.0, 8.0),
    "accounts/fireworks/models/deepseek-r1-0528-distill-qwen3-8b": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-r1-basic": (0.55, 2.19),
    "accounts/fireworks/models/deepseek-r1-distill-llama-70b": (0.9, 0.9),
    "accounts/fireworks/models/deepseek-r1-distill-llama-8b": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-r1-distill-qwen-14b": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-r1-distill-qwen-1p5b": (0.1, 0.1),
    "accounts/fireworks/models/deepseek-r1-distill-qwen-32b": (0.9, 0.9),
    "accounts/fireworks/models/deepseek-r1-distill-qwen-7b": (0.2, 0.2),
    "accounts/fireworks/models/deepseek-v2-lite-chat": (0.5, 0.5),
    "accounts/fireworks/models/deepseek-v2p5": (1.2, 1.2),
    "accounts/fireworks/models/deepseek-v3": (0.9, 0.9),
    "accounts/fireworks/models/deepseek-v3-0324": (0.9, 0.9),
    "accounts/fireworks/models/deepseek-v3p1": (0.56, 1.68),
    "accounts/fireworks/models/deepseek-v3p1-terminus": (0.56, 1.68),
    "accounts/fireworks/models/deepseek-v3p2": (0.56, 1.68),
    "accounts/fireworks/models/devstral-small-2505": (0.9, 0.9),
    "accounts/fireworks/models/dobby-mini-unhinged-plus-llama-3-1-8b": (0.2, 0.2),
    "accounts/fireworks/models/dobby-unhinged-llama-3-3-70b-new": (0.9, 0.9),
    "accounts/fireworks/models/dolphin-2-9-2-qwen2-72b": (0.9, 0.9),
    "accounts/fireworks/models/dolphin-2p6-mixtral-8x7b": (0.5, 0.5),
    "accounts/fireworks/models/ernie-4p5-21b-a3b-pt": (0.1, 0.1),
    "accounts/fireworks/models/ernie-4p5-300b-a47b-pt": (0.1, 0.1),
    "accounts/fireworks/models/fare-20b": (0.9, 0.9),
    "accounts/fireworks/models/firefunction-v1": (0.5, 0.5),
    "accounts/fireworks/models/firefunction-v2": (0.9, 0.9),
    "accounts/fireworks/models/firellava-13b": (0.2, 0.2),
    "accounts/fireworks/models/firesearch-ocr-v6": (0.2, 0.2),
    "accounts/fireworks/models/flux-1-dev": (0.1, 0.1),
    "accounts/fireworks/models/flux-1-dev-controlnet-union": (0.001, 0.001),
    "accounts/fireworks/models/flux-1-schnell": (0.1, 0.1),
    "accounts/fireworks/models/gemma-2b-it": (0.1, 0.1),
    "accounts/fireworks/models/gemma-3-27b-it": (0.9, 0.9),
    "accounts/fireworks/models/gemma-7b": (0.2, 0.2),
    "accounts/fireworks/models/gemma-7b-it": (0.2, 0.2),
    "accounts/fireworks/models/gemma2-9b-it": (0.2, 0.2),
    "accounts/fireworks/models/glm-4p5": (0.55, 2.19),
    "accounts/fireworks/models/glm-4p5-air": (0.22, 0.88),
    "accounts/fireworks/models/glm-4p5v": (1.2, 1.2),
    "accounts/fireworks/models/glm-4p6": (0.55, 2.19),
    "accounts/fireworks/models/gpt-oss-120b": (0.15, 0.6),
    "accounts/fireworks/models/gpt-oss-20b": (0.05, 0.2),
    "accounts/fireworks/models/gpt-oss-safeguard-120b": (1.2, 1.2),
    "accounts/fireworks/models/gpt-oss-safeguard-20b": (0.5, 0.5),
    "accounts/fireworks/models/hermes-2-pro-mistral-7b": (0.2, 0.2),
    "accounts/fireworks/models/internvl3-38b": (0.9, 0.9),
    "accounts/fireworks/models/internvl3-78b": (0.9, 0.9),
    "accounts/fireworks/models/internvl3-8b": (0.2, 0.2),
    "accounts/fireworks/models/kat-coder": (0.9, 0.9),
    "accounts/fireworks/models/kat-dev-32b": (0.9, 0.9),
    "accounts/fireworks/models/kat-dev-72b-exp": (0.9, 0.9),
    "accounts/fireworks/models/kimi-k2-instruct": (0.6, 2.5),
    "accounts/fireworks/models/kimi-k2-instruct-0905": (0.6, 2.5),
    "accounts/fireworks/models/kimi-k2-thinking": (0.6, 2.5),
    "accounts/fireworks/models/llama-guard-2-8b": (0.2, 0.2),
    "accounts/fireworks/models/llama-guard-3-1b": (0.1, 0.1),
    "accounts/fireworks/models/llama-guard-3-8b": (0.2, 0.2),
    "accounts/fireworks/models/llama-v2-13b": (0.2, 0.2),
    "accounts/fireworks/models/llama-v2-13b-chat": (0.2, 0.2),
    "accounts/fireworks/models/llama-v2-70b": (0.1, 0.1),
    "accounts/fireworks/models/llama-v2-70b-chat": (0.9, 0.9),
    "accounts/fireworks/models/llama-v2-7b": (0.2, 0.2),
    "accounts/fireworks/models/llama-v2-7b-chat": (0.2, 0.2),
    "accounts/fireworks/models/llama-v3-70b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/llama-v3-70b-instruct-hf": (0.9, 0.9),
    "accounts/fireworks/models/llama-v3-8b": (0.2, 0.2),
    "accounts/fireworks/models/llama-v3-8b-instruct-hf": (0.2, 0.2),
    "accounts/fireworks/models/llama-v3p1-405b-instruct": (3.0, 3.0),
    "accounts/fireworks/models/llama-v3p1-405b-instruct-long": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p1-70b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/llama-v3p1-70b-instruct-1b": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p1-8b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p1-nemotron-70b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/llama-v3p2-11b-vision-instruct": (0.2, 0.2),
    "accounts/fireworks/models/llama-v3p2-1b": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p2-1b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p2-3b": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p2-3b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/llama-v3p2-90b-vision-instruct": (0.9, 0.9),
    "accounts/fireworks/models/llama-v3p3-70b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/llama4-maverick-instruct-basic": (0.22, 0.88),
    "accounts/fireworks/models/llama4-scout-instruct-basic": (0.15, 0.6),
    "accounts/fireworks/models/llamaguard-7b": (0.2, 0.2),
    "accounts/fireworks/models/llava-yi-34b": (0.9, 0.9),
    "accounts/fireworks/models/minimax-m1-80k": (0.1, 0.1),
    "accounts/fireworks/models/minimax-m2": (0.3, 1.2),
    "accounts/fireworks/models/ministral-3-14b-instruct-2512": (0.2, 0.2),
    "accounts/fireworks/models/ministral-3-3b-instruct-2512": (0.1, 0.1),
    "accounts/fireworks/models/ministral-3-8b-instruct-2512": (0.2, 0.2),
    "accounts/fireworks/models/mistral-7b": (0.2, 0.2),
    "accounts/fireworks/models/mistral-7b-instruct-4k": (0.2, 0.2),
    "accounts/fireworks/models/mistral-7b-instruct-v0p2": (0.2, 0.2),
    "accounts/fireworks/models/mistral-7b-instruct-v3": (0.2, 0.2),
    "accounts/fireworks/models/mistral-7b-v0p2": (0.2, 0.2),
    "accounts/fireworks/models/mistral-large-3-fp8": (1.2, 1.2),
    "accounts/fireworks/models/mistral-nemo-base-2407": (0.2, 0.2),
    "accounts/fireworks/models/mistral-nemo-instruct-2407": (0.2, 0.2),
    "accounts/fireworks/models/mistral-small-24b-instruct-2501": (0.9, 0.9),
    "accounts/fireworks/models/mixtral-8x22b": (1.2, 1.2),
    "accounts/fireworks/models/mixtral-8x22b-instruct": (1.2, 1.2),
    "accounts/fireworks/models/mixtral-8x22b-instruct-hf": (1.2, 1.2),
    "accounts/fireworks/models/mixtral-8x7b": (0.5, 0.5),
    "accounts/fireworks/models/mixtral-8x7b-instruct": (0.5, 0.5),
    "accounts/fireworks/models/mixtral-8x7b-instruct-hf": (0.5, 0.5),
    "accounts/fireworks/models/mythomax-l2-13b": (0.2, 0.2),
    "accounts/fireworks/models/nemotron-nano-v2-12b-vl": (0.1, 0.1),
    "accounts/fireworks/models/nous-capybara-7b-v1p9": (0.2, 0.2),
    "accounts/fireworks/models/nous-hermes-2-mixtral-8x7b-dpo": (0.5, 0.5),
    "accounts/fireworks/models/nous-hermes-2-yi-34b": (0.9, 0.9),
    "accounts/fireworks/models/nous-hermes-llama2-13b": (0.2, 0.2),
    "accounts/fireworks/models/nous-hermes-llama2-70b": (0.9, 0.9),
    "accounts/fireworks/models/nous-hermes-llama2-7b": (0.2, 0.2),
    "accounts/fireworks/models/nvidia-nemotron-nano-12b-v2": (0.2, 0.2),
    "accounts/fireworks/models/nvidia-nemotron-nano-9b-v2": (0.2, 0.2),
    "accounts/fireworks/models/openchat-3p5-0106-7b": (0.2, 0.2),
    "accounts/fireworks/models/openhermes-2-mistral-7b": (0.2, 0.2),
    "accounts/fireworks/models/openhermes-2p5-mistral-7b": (0.2, 0.2),
    "accounts/fireworks/models/openorca-7b": (0.2, 0.2),
    "accounts/fireworks/models/phi-2-3b": (0.1, 0.1),
    "accounts/fireworks/models/phi-3-mini-128k-instruct": (0.1, 0.1),
    "accounts/fireworks/models/phi-3-vision-128k-instruct": (0.2, 0.2),
    "accounts/fireworks/models/phind-code-llama-34b-python-v1": (0.9, 0.9),
    "accounts/fireworks/models/phind-code-llama-34b-v1": (0.9, 0.9),
    "accounts/fireworks/models/phind-code-llama-34b-v2": (0.9, 0.9),
    "accounts/fireworks/models/pythia-12b": (0.2, 0.2),
    "accounts/fireworks/models/qwen-qwq-32b-preview": (0.9, 0.9),
    "accounts/fireworks/models/qwen-v2p5-14b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen-v2p5-7b": (0.2, 0.2),
    "accounts/fireworks/models/qwen1p5-72b-chat": (0.9, 0.9),
    "accounts/fireworks/models/qwen2-72b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2-7b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen2-vl-2b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/qwen2-vl-72b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2-vl-7b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-0p5b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-14b": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-1p5b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-32b": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-32b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-72b": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-72b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-7b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-coder-0p5b": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-coder-0p5b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-coder-14b": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-coder-14b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-coder-1p5b": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-coder-1p5b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-coder-32b": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-coder-32b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-coder-32b-instruct-128k": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-coder-32b-instruct-32k-rope": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-coder-32b-instruct-64k": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-coder-3b": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-coder-3b-instruct": (0.1, 0.1),
    "accounts/fireworks/models/qwen2p5-coder-7b": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-coder-7b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-math-72b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-vl-32b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-vl-3b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen2p5-vl-72b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen2p5-vl-7b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwen3-0p6b": (0.1, 0.1),
    "accounts/fireworks/models/qwen3-14b": (0.2, 0.2),
    "accounts/fireworks/models/qwen3-1p7b": (0.1, 0.1),
    "accounts/fireworks/models/qwen3-1p7b-fp8-draft": (0.1, 0.1),
    "accounts/fireworks/models/qwen3-1p7b-fp8-draft-131072": (0.1, 0.1),
    "accounts/fireworks/models/qwen3-1p7b-fp8-draft-40960": (0.1, 0.1),
    "accounts/fireworks/models/qwen3-235b-a22b": (0.22, 0.88),
    "accounts/fireworks/models/qwen3-235b-a22b-instruct-2507": (0.22, 0.88),
    "accounts/fireworks/models/qwen3-235b-a22b-thinking-2507": (0.22, 0.88),
    "accounts/fireworks/models/qwen3-30b-a3b": (0.15, 0.6),
    "accounts/fireworks/models/qwen3-30b-a3b-instruct-2507": (0.5, 0.5),
    "accounts/fireworks/models/qwen3-30b-a3b-thinking-2507": (0.9, 0.9),
    "accounts/fireworks/models/qwen3-32b": (0.9, 0.9),
    "accounts/fireworks/models/qwen3-4b": (0.2, 0.2),
    "accounts/fireworks/models/qwen3-4b-instruct-2507": (0.2, 0.2),
    "accounts/fireworks/models/qwen3-8b": (0.2, 0.2),
    "accounts/fireworks/models/qwen3-coder-30b-a3b-instruct": (0.15, 0.6),
    "accounts/fireworks/models/qwen3-coder-480b-a35b-instruct": (0.45, 1.8),
    "accounts/fireworks/models/qwen3-coder-480b-instruct-bf16": (0.9, 0.9),
    "accounts/fireworks/models/qwen3-next-80b-a3b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen3-next-80b-a3b-thinking": (0.9, 0.9),
    "accounts/fireworks/models/qwen3-vl-235b-a22b-instruct": (0.22, 0.88),
    "accounts/fireworks/models/qwen3-vl-235b-a22b-thinking": (0.22, 0.88),
    "accounts/fireworks/models/qwen3-vl-30b-a3b-instruct": (0.15, 0.6),
    "accounts/fireworks/models/qwen3-vl-30b-a3b-thinking": (0.15, 0.6),
    "accounts/fireworks/models/qwen3-vl-32b-instruct": (0.9, 0.9),
    "accounts/fireworks/models/qwen3-vl-8b-instruct": (0.2, 0.2),
    "accounts/fireworks/models/qwq-32b": (0.9, 0.9),
    "accounts/fireworks/models/rolm-ocr": (0.2, 0.2),
    "accounts/fireworks/models/snorkel-mistral-7b-pairrm-dpo": (0.2, 0.2),
    "accounts/fireworks/models/stablecode-3b": (0.1, 0.1),
    "accounts/fireworks/models/starcoder-16b": (0.2, 0.2),
    "accounts/fireworks/models/starcoder-7b": (0.2, 0.2),
    "accounts/fireworks/models/starcoder2-15b": (0.2, 0.2),
    "accounts/fireworks/models/starcoder2-3b": (0.1, 0.1),
    "accounts/fireworks/models/starcoder2-7b": (0.2, 0.2),
    "accounts/fireworks/models/toppy-m-7b": (0.2, 0.2),
    "accounts/fireworks/models/yi-34b": (0.9, 0.9),
    "accounts/fireworks/models/yi-34b-200k-capybara": (0.9, 0.9),
    "accounts/fireworks/models/yi-34b-chat": (0.9, 0.9),
    "accounts/fireworks/models/yi-6b": (0.2, 0.2),
    "accounts/fireworks/models/yi-large": (3.0, 3.0),
    "accounts/fireworks/models/zephyr-7b-beta": (0.2, 0.2),
}


def get_pricing(
    model_name: str, provider_id: str | None = None
) -> tuple[float, float] | None:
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
    # Use longest match to avoid 'gpt-4' matching before 'gpt-4o'
    best_match = None
    best_length = 0

    for pattern, pricing in PRICING_DATA.items():
        if model_lower.startswith(pattern) and len(pattern) > best_length:
            best_match = pricing
            best_length = len(pattern)

    return best_match


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model_name: str,
    provider_id: str | None = None,
) -> float | None:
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


def format_cost(cost: float | None) -> str:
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
