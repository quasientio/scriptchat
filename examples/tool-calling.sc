# Title: Tool Calling Demonstration
# Mode: batch
# Commands: /tool, /system, /assert, /echo
#
# Demonstrates tool calling functionality:
# - Loading tool definitions from JSON files
# - Setting system prompt with tool guidance
# - Sending messages that trigger tool usage
# - Verifying model responds with tool calls
#
# Run with:
#   scriptchat --run examples/tool-calling.sc
#
# Note: This script verifies the model REQUESTS tool calls.
# ScriptChat does not automatically execute the tools.

/log-level DEBUG
/echo Model: ${MODEL}

# Select model and set temperature for reproducibility
/model ${MODEL}
/temp 0.2

/echo === Tool Calling Example ===
/echo

# ===========================================
# Setup: Load tool definitions
# ===========================================
/echo Loading tool definitions...

# Load tools from JSON files
/tool add --file examples/tools/get_weather.json
/tool add --file examples/tools/calculate.json

# Verify tools are loaded
/tool list

# Assert both tools are present and enabled
/assert-output get_weather.*\(enabled\)
/assert-output calculate.*\(enabled\)

/echo
/echo === Tools loaded successfully ===
/echo

# ===========================================
# Setup: Configure system prompt
# ===========================================
/prompt """You are a helpful assistant with access to tools.

When users ask about weather or need calculations, you should use the available tools:
- get_weather: For weather information about cities
- calculate: For mathematical operations

Always use tools when appropriate rather than making up information.
When you need to use a tool, indicate clearly which tool you're calling and with what parameters.
"""

/echo System prompt configured with tool guidance
/echo

# ===========================================
# Test 1: Weather query (should trigger get_weather)
# ===========================================
/echo === Test 1: Weather Query ===
/echo

What's the weather like in Tokyo right now? I need it in celsius.

# Assert the response mentions the weather tool or indicates tool usage
# Different providers format tool calls differently, so we check for common patterns:
# - Tool names: get_weather, GetWeather, etc.
# - Tool-related keywords: tool, function, call
/assert get_weather|weather.*tool|tool.*weather|function.*weather

/echo ✓ Model indicated tool usage for weather query
/echo

# ===========================================
# Test 2: Calculation query (should trigger calculate)
# ===========================================
/echo === Test 2: Calculation Query ===
/echo

I need to calculate 147 * 28. What's the result?

# Assert the response mentions the calculate tool or shows calculation intent
/assert calculate|calculation.*tool|tool.*calculat|function.*calculat|multiply

/echo ✓ Model indicated tool usage for calculation
/echo

# ===========================================
# Test 3: Multiple tool scenario
# ===========================================
/echo === Test 3: Multiple Tool Scenario ===
/echo

What's the weather in Paris, and also calculate what 15 to the power of 3 equals?

# Assert response mentions both tools or both operations
/assert weather|get_weather
/assert calculat|power

/echo ✓ Model handled multi-tool request
/echo

# ===========================================
# Test 4: Verify tools can be disabled
# ===========================================
/echo === Test 4: Disable Tools Test ===
/echo

# Disable calculator tool
/tool disable calculate

/tool list

# Assert get_weather is still enabled, calculate is disabled
/assert-output get_weather.*\(enabled\)
/assert-output calculate.*\(disabled\)
/assert-output-not calculate.*\(enabled\)

# Re-enable for cleanup
/tool enable calculate

# ===========================================
# Test 5: Tool removal
# ===========================================
/echo === Test 5: Tool Removal ===
/echo

# Remove all tools
/tool remove *
/tool list

# Assert no tools remain
/assert-output No tools defined
/assert-output-not get_weather
/assert-output-not calculate

# Verify no tools remain
/echo All tools removed successfully
/echo

# ===========================================
# Summary
# ===========================================
/echo ===================================
/echo ✓ All tool calling tests passed!
/echo ===================================
/echo
/echo "This example demonstrated:"
/echo "  - Loading tools from JSON files"
/echo "  - Configuring system prompt for tool usage"
/echo "  - Verifying model requests appropriate tools"
/echo "  - Enabling/disabling tools"
/echo "  - Removing tools"
/echo
/echo "Note: ScriptChat sends tool definitions to the model"
/echo "but does not execute them automatically."
