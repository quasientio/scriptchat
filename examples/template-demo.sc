# Title: Template Demo
# Mode: batch
# Description: Demonstrates /template commands for reusable prompts
# Run with: scriptchat --run examples/template-demo.sc

/echo "=== Template Demo ==="
/echo "Templates let you save and reuse common prompt patterns."
/echo ""

/echo "=== Part 1: Create a reusable code review template ==="
/echo ""

# Send a code review prompt that we'll want to reuse
/echo "Step 1: Sending a code review prompt..."
Review the following code for bugs, edge cases, and improvements:

# Save the prompt pattern as a template
/echo ""
/echo "Step 2: Saving as template 'code-review'..."
/template save code-review
/assert-output saved

# Verify it's in the list
/echo ""
/echo "Step 3: Listing templates..."
/template list
/assert-output code-review

# Show what's stored
/echo ""
/echo "Step 4: Viewing template content..."
/template insert code-review
/assert-output Review the following code

/echo ""
/echo "=== Part 2: Use the template with code snippets ==="
/echo ""

# In interactive mode, /template insert puts text in your input buffer.
# In batch mode, we send the template pattern followed by code.

/set CODE="def calculate_discount(price, pct): return price - (price * pct / 100)"
/echo "Step 5: First code review..."
"""
Review the following code for bugs, edge cases, and improvements:
${CODE}
"""
/assert discount

/set CODE="def is_valid_email(email): return '@' in email"
/echo ""
/echo "Step 6: Second code review with same pattern..."
"""
Review the following code for bugs, edge cases, and improvements:
${CODE}
"""
/assert email

# Clean up
/echo ""
/echo "=== Part 3: Cleanup ==="
/echo ""
/echo "Step 7: Removing template..."
/template rm code-review
/assert-output removed

/echo ""
/echo "=== Template Demo Complete ==="
/echo "Templates are stored in ~/.scriptchat/templates/ as .txt files."
/echo "In interactive mode, /template insert adds the text to your input for editing."
