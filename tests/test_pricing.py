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

"""Tests for pricing module."""

import unittest

from scriptchat.core.pricing import estimate_cost, format_cost, get_pricing


class TestPricing(unittest.TestCase):
    def test_get_pricing_exact_match(self):
        """Test get_pricing with exact model name match."""
        pricing = get_pricing("gpt-4o")
        self.assertIsNotNone(pricing)
        self.assertEqual(len(pricing), 2)
        input_price, output_price = pricing
        self.assertGreater(input_price, 0)
        self.assertGreater(output_price, 0)

    def test_get_pricing_prefix_match(self):
        """Test get_pricing with model name prefix match."""
        # "gpt-4o-2024-11-20" should match "gpt-4o"
        pricing = get_pricing("gpt-4o-2024-11-20")
        self.assertIsNotNone(pricing)
        expected = get_pricing("gpt-4o")
        self.assertEqual(pricing, expected)

    def test_get_pricing_anthropic_models(self):
        """Test get_pricing for Anthropic Claude models."""
        pricing = get_pricing("claude-3-5-sonnet-20241022")
        self.assertIsNotNone(pricing)
        input_price, output_price = pricing
        self.assertGreater(input_price, 0)
        self.assertGreater(output_price, 0)

    def test_get_pricing_deepseek_models(self):
        """Test get_pricing for DeepSeek models."""
        pricing = get_pricing("deepseek-chat")
        self.assertIsNotNone(pricing)
        input_price, output_price = pricing
        self.assertGreater(input_price, 0)
        self.assertGreater(output_price, 0)

    def test_get_pricing_unknown_model(self):
        """Test get_pricing returns None for unknown model."""
        pricing = get_pricing("unknown-model-xyz")
        self.assertIsNone(pricing)

    def test_get_pricing_case_insensitive(self):
        """Test get_pricing is case-insensitive."""
        pricing_lower = get_pricing("gpt-4o")
        pricing_upper = get_pricing("GPT-4O")
        pricing_mixed = get_pricing("Gpt-4o")
        self.assertEqual(pricing_lower, pricing_upper)
        self.assertEqual(pricing_lower, pricing_mixed)

    def test_estimate_cost_basic(self):
        """Test estimate_cost with basic usage."""
        cost = estimate_cost(
            input_tokens=1_000_000,  # 1M tokens
            output_tokens=1_000_000,  # 1M tokens
            model_name="gpt-4o",
        )
        self.assertIsNotNone(cost)
        self.assertGreater(cost, 0)
        # For gpt-4o: $2.50/1M input + $10.00/1M output = $12.50
        self.assertAlmostEqual(cost, 12.50, places=2)

    def test_estimate_cost_fractional_tokens(self):
        """Test estimate_cost with fractional token counts."""
        cost = estimate_cost(
            input_tokens=500_000,  # 0.5M tokens
            output_tokens=250_000,  # 0.25M tokens
            model_name="gpt-4o",
        )
        self.assertIsNotNone(cost)
        # For gpt-4o: $2.50/1M * 0.5 + $10.00/1M * 0.25 = $1.25 + $2.50 = $3.75
        self.assertAlmostEqual(cost, 3.75, places=2)

    def test_estimate_cost_small_tokens(self):
        """Test estimate_cost with small token counts."""
        cost = estimate_cost(input_tokens=100, output_tokens=50, model_name="gpt-4o")
        self.assertIsNotNone(cost)
        self.assertGreater(cost, 0)
        # Should be a very small amount
        self.assertLess(cost, 0.01)

    def test_estimate_cost_unknown_model(self):
        """Test estimate_cost returns None for unknown model."""
        cost = estimate_cost(
            input_tokens=1000, output_tokens=500, model_name="unknown-model"
        )
        self.assertIsNone(cost)

    def test_format_cost_none(self):
        """Test format_cost with None."""
        formatted = format_cost(None)
        self.assertEqual(formatted, "N/A")

    def test_format_cost_small_amounts(self):
        """Test format_cost with very small amounts."""
        # Very small amounts should show more decimals
        formatted = format_cost(0.00001)
        self.assertIn("$", formatted)
        self.assertIn("0.00001", formatted)

        formatted = format_cost(0.0023)
        self.assertIn("$", formatted)
        self.assertIn("0.0023", formatted)

    def test_format_cost_medium_amounts(self):
        """Test format_cost with medium amounts."""
        formatted = format_cost(0.15)
        self.assertEqual(formatted, "$0.15")

        formatted = format_cost(1.50)
        self.assertEqual(formatted, "$1.50")

    def test_format_cost_large_amounts(self):
        """Test format_cost with large amounts."""
        formatted = format_cost(15.75)
        self.assertEqual(formatted, "$15.75")

        formatted = format_cost(123.45)
        self.assertEqual(formatted, "$123.45")

    def test_pricing_data_consistency(self):
        """Test that pricing data has consistent format."""
        from scriptchat.core.pricing import PRICING_DATA

        for model_name, pricing in PRICING_DATA.items():
            self.assertIsInstance(pricing, tuple)
            self.assertEqual(len(pricing), 2)
            input_price, output_price = pricing
            # Allow 0 for free tier models
            self.assertGreaterEqual(
                input_price, 0, f"{model_name} has invalid input price"
            )
            self.assertGreaterEqual(
                output_price, 0, f"{model_name} has invalid output price"
            )
            # Output price should generally be higher than or equal to input price
            self.assertGreaterEqual(
                output_price, input_price, f"{model_name} has output < input price"
            )


if __name__ == "__main__":
    unittest.main()
