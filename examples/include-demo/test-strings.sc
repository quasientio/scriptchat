# Title: String Test with Shared Setup
# Mode: batch
# Description: Another script using the shared setup via /include
# Run with: scriptchat --run examples/include-demo/test-strings.sc

/echo "=== String Test ==="

# Reuse the same setup as main.sc
/include examples/include-demo/setup.sc

# Test string manipulation
/echo "Testing string operations..."
Reverse the word "hello" (just give the reversed word, nothing else)
/assert olleh

/echo ""
/echo "=== String Test Complete ==="
