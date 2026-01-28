# Title: JSON Response Validation with JSONPath
# Mode: batch
# Commands: /echo, /temp, /assert-json
#
# Automated tests for /assert-json command with full JSONPath support.
# Demonstrates querying and asserting JSON responses from LLMs.
#
# Run with: scriptchat --run examples/json-assertions.sc

# Set low temperature for consistent outputs
/temp 0.1

# ===========================================
# Test 1: Basic JSON validation
# ===========================================
/echo === Test 1: Basic JSON Validation ===

Generate JSON with a single object: {"status": "success", "code": 200}

# Validate it's valid JSON (no JSONPath argument)
/assert-json

# ===========================================
# Test 2: Array operations - Query mode
# ===========================================
/echo === Test 2: Array Operations (Query Mode) ===

Generate a JSON array of 3 monthly sales records with fields: Month, Product_A, Product_B, Total. Use months Jan, Feb, Mar. Make Product_A values 120, 135, 150.

# Query all items in array
/assert-json $[*]

# Query all months
/assert-json $[*].Month

# Query first item
/assert-json $[0]

# ===========================================
# Test 3: Array operations - Assertion mode
# ===========================================
/echo === Test 3: Array Operations (Assertion Mode) ===

# Assert first month is Jan
/assert-json $[0].Month="Jan"

# Assert Product_A in first item is 120
/assert-json $[0].Product_A=120

# Assert at least one month equals "Feb"
/assert-json $[*].Month="Feb"

# ===========================================
# Test 4: Nested object paths
# ===========================================
/echo === Test 4: Nested Object Paths ===

Generate JSON: {"user": {"name": "Alice", "profile": {"age": 30, "city": "Boston"}}}

# Query nested path
/assert-json $.user.name

# Assert nested value
/assert-json $.user.name="Alice"

# Assert deeply nested value
/assert-json $.user.profile.age=30

# ===========================================
# Test 5: Mixed data types
# ===========================================
/echo === Test 5: Mixed Data Types ===

Generate JSON: {"active": true, "count": 42, "message": "test", "value": 3.14}

# Assert boolean
/assert-json $.active=true

# Assert integer
/assert-json $.count=42

# Assert string
/assert-json $.message="test"

# Assert float
/assert-json $.value=3.14

/echo === All JSON assertion tests completed ===
