# Title: Shared Setup
# Description: Reusable setup script for include-demo examples
# This script is meant to be included by other scripts, not run directly

# Configure the model for consistent testing
/temp 0

# Set up variables that can be used by including scripts
/set PROJECT_NAME=IncludeDemo
/set VERSION=1.0

# Echo setup status
/echo "Setup complete: ${PROJECT_NAME} v${VERSION}"
