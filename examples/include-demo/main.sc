# Title: Include Demo
# Mode: batch
# Description: Demonstrates using /include for modular scripts
# Run with: scriptchat --run examples/include-demo/main.sc

/echo "=== Include Demo ==="
/echo "This script demonstrates the /include command for modular scripts."
/echo ""

# Include the shared setup script
# This sets temperature, defines variables, and echoes status
/include examples/include-demo/setup.sc

# Use variables defined in setup.sc
/echo "Using project: ${PROJECT_NAME}"

# Now run a simple test
/echo ""
/echo "Running a simple math test..."
What is 7 multiplied by 8?
/assert 56

/echo ""
/echo "=== Demo Complete ==="
