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

"""Pytest configuration and fixtures for ScriptChat tests."""

import pytest


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--browser",
        action="store_true",
        default=False,
        help="Run tests that open a browser window",
    )


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "browser: mark test as requiring browser (skipped unless --browser is passed)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip browser tests unless --browser flag is passed."""
    if config.getoption("--browser"):
        # --browser passed: run all tests
        return

    skip_browser = pytest.mark.skip(reason="need --browser option to run")
    for item in items:
        if "browser" in item.keywords:
            item.add_marker(skip_browser)
