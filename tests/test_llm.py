"""The LLM client against a local HTTP server that speaks the OpenAI protocol."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.generation.generator import ExtractiveGenerator, GenerationError, LLMGenerator
from app.models import Chunk
from tests.conftest import FakeEncoders

CHUNK = Chunk(id="1", doc_id="d", source="handbook.md", index=0, text="Leave is 25 days.")


@pytest.fixture
def llm(settings):
    received, reply = [], {"status": 200, "content": ""}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            message = {"role": "assistant", "content": reply["content"]}
            body = json.dumps(
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                }
            ).encode()
            self.send_response(reply["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    settings.openai_api_key = "test"
    settings.openai_base_url = f"http://127.0.0.1:{server.server_port}/v1"
    yield LLMGenerator(settings), received, reply
    server.shutdown()
    server.server_close()


def test_request_uses_a_strict_schema_and_reply_is_parsed(llm):
    generator, received, reply = llm
    claim = {"text": "25 days", "citations": [{"source_id": 1, "quote": "Leave is 25 days."}]}
    reply["content"] = json.dumps({"answerable": True, "claims": [claim]})
    draft = generator.generate("How much leave?", [CHUNK])
    assert draft.claims[0].citations[0].quote == "Leave is 25 days."
    assert received[0]["response_format"]["json_schema"]["strict"] is True
    assert "Leave is 25 days." in received[0]["messages"][1]["content"]


def test_malformed_reply_becomes_a_clear_error(llm):
    generator, _, reply = llm
    reply["content"] = "Sure! Here is your answer"
    with pytest.raises(GenerationError):
        generator.generate("How much leave?", [CHUNK])


def test_provider_error_becomes_a_clear_error(llm):
    generator, _, reply = llm
    reply["status"] = 401
    with pytest.raises(GenerationError):
        generator.generate("How much leave?", [CHUNK])


def test_offline_mode_quotes_one_passage_in_reading_order(settings):
    first = CHUNK.model_copy(
        update={"text": "Leave needs approval first. Lunch is free today. Annual leave is 25 days."}
    )
    other = CHUNK.model_copy(update={"id": "2", "text": "Annual leave forms are green."})
    generator = ExtractiveGenerator(FakeEncoders(), settings)
    generator.MARGIN = 1.0
    draft = generator.generate("annual leave days", [first, other])
    assert [c.text for c in draft.claims] == ["Annual leave is 25 days."]
    generator.MARGIN = 2.0
    draft = generator.generate("annual leave days", [first, other])
    assert [c.text for c in draft.claims] == [
        "Leave needs approval first.",
        "Annual leave is 25 days.",
    ]
