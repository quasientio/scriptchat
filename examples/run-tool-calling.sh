#!/bin/bash
#
# Run tool-calling.sc across multiple providers and models.
#
# Usage:
#   ./examples/run-tool-calling.sh
#   ./examples/run-tool-calling.sh --continue-on-error

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPT_DIR/tool-calling.sc"

# Pass through any arguments (like --continue-on-error)
EXTRA_ARGS="$@"

# Models to test (must exist in config.toml)
MODELS=(
    "openai/gpt-5-mini"
    "deepseek/deepseek-chat"
    "anthropic/claude-haiku-4-5"
    "gemini/gemini-2.5-flash"
    "fireworks/accounts/fireworks/models/kimi-k2-thinking"
)


echo "========================================"
echo "Running batch tests"
echo "Models: ${MODELS[*]}"
echo "========================================"
echo ""

PASS=0
FAIL=0
PASSED_MODELS=()
FAILED_MODELS=()

for model in "${MODELS[@]}"; do
  echo "----------------------------------------"
  echo "Testing: $model"
  echo "----------------------------------------"

  if MODEL="$model" scriptchat --run "$SCRIPT" $EXTRA_ARGS; then
      PASS=$((PASS + 1))
      PASSED_MODELS+=("$model")
  else
      FAIL=$((FAIL + 1))
      FAILED_MODELS+=("$model")
  fi

  echo ""
done

echo "========================================"
echo "Results: $PASS passed, $FAIL failed"
echo "========================================"
echo ""

if [ ${#PASSED_MODELS[@]} -gt 0 ]; then
  echo "✓ Passed models:"
  for model in "${PASSED_MODELS[@]}"; do
    echo "  - $model"
  done
  echo ""
fi

if [ ${#FAILED_MODELS[@]} -gt 0 ]; then
  echo "✗ Failed models:"
  for model in "${FAILED_MODELS[@]}"; do
    echo "  - $model"
  done
  echo ""
fi

# Exit with error if any tests failed
[ "$FAIL" -eq 0 ]
