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

"""Shared HTTP retry logic for transient API errors."""

import logging
import time

import requests  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# HTTP status codes that indicate transient server issues worth retrying
RETRYABLE_STATUS_CODES = {429, 503, 529}


def post_with_retry(
    session: requests.Session,
    url: str,
    payload: dict,
    *,
    timeout: int | float | None,
    max_retries: int = 8,
    base_delay: float = 4.0,
    provider_name: str = "API",
    on_http_error=None,
    **kwargs,
) -> requests.Response:
    """POST with automatic retry on transient errors (429/503/529).

    Uses exponential backoff with configurable attempts and base delay.
    Respects the Retry-After header when present.

    Args:
        session: requests.Session to use for the POST.
        url: Target URL.
        payload: JSON payload.
        timeout: Request timeout in seconds.
        max_retries: Maximum number of retry attempts.
        base_delay: Base delay in seconds (doubles each attempt).
        provider_name: Provider name for error messages.
        on_http_error: Optional callback(resp, exc) -> Response for
            provider-specific error handling (e.g. temperature retry).
            If it returns a Response, that response is used instead of retrying.
            If it returns None or raises, normal retry/raise logic applies.
        **kwargs: Additional kwargs passed to session.post (e.g. stream=True).
    """
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        resp = None
        try:
            if attempt > 0:
                logger.info(
                    "Retry %d/%d for %s after transient error",
                    attempt,
                    max_retries,
                    url,
                )
            resp = session.post(url, json=payload, timeout=timeout, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.Timeout as e:
            raise TimeoutError(
                f"Request timed out after {timeout} seconds. "
                "Increase the timeout in config.toml or with /timeout."
            ) from e
        except requests.ConnectionError as e:
            raise ConnectionError(
                f"Failed to connect to {provider_name}. "
                "Check your network or API URL, or increase the timeout with /timeout."
            ) from e
        except requests.HTTPError as e:
            assert resp is not None
            # Let provider handle non-retryable errors first
            if on_http_error is not None:
                result = on_http_error(resp, e)
                if result is not None:
                    return result
            if resp.status_code not in RETRYABLE_STATUS_CODES:
                raise _http_error_with_body(resp, e)
            last_exc = _http_error_with_body(resp, e)
            if attempt < max_retries:
                # Use Retry-After header if present, otherwise exponential backoff
                retry_after = resp.headers.get("retry-after")
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = base_delay * (2**attempt)
                else:
                    delay = base_delay * (2**attempt)
                logger.warning(
                    "Transient HTTP %d, retrying in %.1fs (%d/%d)",
                    resp.status_code,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)

    # All retries exhausted
    assert last_exc is not None
    raise last_exc


def _http_error_with_body(
    resp: requests.Response, exc: requests.HTTPError
) -> RuntimeError:
    """Build informative error from HTTP response."""
    body = ""
    error_type = None
    error_msg = None
    try:
        body = resp.text
        data = resp.json()
        err = data.get("error", {})
        error_type = err.get("type")
        error_msg = err.get("message")
    except Exception:
        pass

    msg_parts = [f"HTTP error {resp.status_code}: {resp.reason}"]
    if error_msg:
        msg_parts.append(f"Message: {error_msg}")
    if error_type:
        msg_parts.append(f"Type: {error_type}")
    if body and not error_msg:
        msg_parts.append(f"Body: {body[:500]}")

    err_out = RuntimeError("; ".join(msg_parts))
    try:
        err_out.__cause__ = exc
    except Exception:
        pass
    return err_out
