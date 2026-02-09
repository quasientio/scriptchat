# Title: Continue on Error Demo
# Mode: batch (requires --continue-on-error flag)
# Commands: /echo, /save, /assert-output
#
# Demonstrates that --continue-on-error allows scripts to continue
# after chat failures (timeouts, connection errors, etc.), enabling
# cleanup commands like /save to run.
#
# Run with:
#   scriptchat --run examples/continue-on-error.sc --continue-on-error
#
# Without --continue-on-error, the script stops on first error.
# With --continue-on-error, all lines run and exit code is 1 if any failed.

/echo === Continue on Error Demo ===
/echo
/echo This script demonstrates error recovery in batch mode.
/echo With --continue-on-error, scripts can save state after failures.
/echo

# Send a message (may fail with timeout in real usage)
What is 2+2?

# Verify we got a response
/assert 4

/echo
/echo Response received and verified.
/echo

# Demonstrate that commands after a successful chat still run
/echo === Script completed successfully ===
