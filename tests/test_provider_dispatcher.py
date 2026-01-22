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

import unittest

from scriptchat.core.conversations import Conversation
from scriptchat.core.provider_dispatcher import ProviderDispatcher


class DummyClient:
    def __init__(
        self,
        response: str = "ok",
        raise_on_unload: bool = False,
        raise_error: Exception | None = None,
    ):
        self.response = response
        self.calls: list[tuple[str | None, str, bool, list[dict[str, str]] | None]] = []
        self.unload_called = False
        self.raise_on_unload = raise_on_unload
        self.raise_error = raise_error
        self.server_manager = self
        self.stop_called = False

    def chat(
        self, convo, message, streaming=False, on_chunk=None, expanded_history=None
    ):
        if self.raise_error:
            raise self.raise_error
        self.calls.append((convo.id, message, streaming, expanded_history))
        return self.response

    def unload_model(self):
        self.unload_called = True
        if self.raise_on_unload:
            raise RuntimeError("boom")

    def stop(self):
        self.stop_called = True


class ProviderDispatcherTests(unittest.TestCase):
    def test_dispatches_to_matching_client(self):
        convo = Conversation(
            id=None,
            provider_id="p1",
            model_name="m",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )
        client = DummyClient(response="answer")
        dispatcher = ProviderDispatcher(clients={"p1": client})

        result = dispatcher.chat(convo, "hi")
        self.assertEqual(result, "answer")
        self.assertEqual(client.calls[0][1], "hi")

    def test_missing_client_raises(self):
        convo = Conversation(
            id=None,
            provider_id="unknown",
            model_name="m",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )
        dispatcher = ProviderDispatcher(clients={})
        with self.assertRaises(ValueError):
            dispatcher.chat(convo, "hi")

    def test_cleanup_calls_unload_and_stop_even_on_error(self):
        good = DummyClient()
        flaky = DummyClient(raise_on_unload=True)
        dispatcher = ProviderDispatcher(clients={"good": good, "flaky": flaky})

        dispatcher.cleanup()

        self.assertTrue(good.unload_called)
        self.assertTrue(good.stop_called)
        self.assertTrue(flaky.unload_called)
        self.assertTrue(flaky.stop_called)

    def test_exception_includes_provider_and_model_context(self):
        """Exceptions from client.chat should include provider and model in error message."""
        convo = Conversation(
            id=None,
            provider_id="fireworks",
            model_name="gpt-oss",
            temperature=0.7,
            messages=[],
            tokens_in=0,
            tokens_out=0,
        )
        # Client that raises an IndexError
        client = DummyClient(raise_error=IndexError("list index out of range"))
        dispatcher = ProviderDispatcher(clients={"fireworks": client})

        with self.assertRaises(IndexError) as ctx:
            dispatcher.chat(convo, "hi")

        error_msg = str(ctx.exception)
        self.assertIn("provider fireworks", error_msg)
        self.assertIn("model gpt-oss", error_msg)
        self.assertIn("list index out of range", error_msg)


if __name__ == "__main__":
    unittest.main()
