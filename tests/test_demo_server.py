"""HTTP-layer tests for demo.serve, using the fake engine from test_demo_runtime."""

import json

from fastapi.testclient import TestClient

from demo.serve import create_app
from test_demo_runtime import FakeEngine, FakeTokenizer


def _client():
    app = create_app(lambda: (FakeEngine(max_batch_size=4), FakeTokenizer(), "cpu"))
    return TestClient(app)


def _sse_events(lines, stop_types=("request_done",), limit=600):
    events = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        event = json.loads(line[len("data: "):])
        events.append(event)
        if event.get("type") in stop_types:
            break
        if len(events) >= limit:
            break
    return events


def test_health_reports_engine_geometry():
    with _client() as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["device"] == "cpu"
        assert health["max_batch_size"] == 4
        assert health["num_blocks"] == 64
        assert health["block_size"] == 16


def test_index_and_static_assets_are_served():
    with _client() as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Engine HUD" in page.text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200


def test_request_endpoint_streams_tokens_over_multiplexed_events():
    with _client() as client:
        with client.stream("GET", "/api/events") as response:
            assert response.status_code == 200
            created = client.post("/api/requests", json={"prompt": "hello", "max_new_tokens": 3})
            assert created.status_code == 200
            request_id = created.json()["id"]

            events = _sse_events(response.iter_lines())

        types = [e["type"] for e in events]
        assert "request_started" in types
        assert "token" in types
        assert "metrics" in types
        assert "request_done" in types

        done = [e for e in events if e["type"] == "request_done"][0]
        assert done["id"] == request_id
        text = "".join(e["text"] for e in events if e["type"] == "token" and e["id"] == request_id)
        assert len(text) == 3

        metrics = [e for e in events if e["type"] == "metrics"]
        assert any(m["total_blocks"] == 64 for m in metrics)


def test_burst_endpoint_queues_requests():
    with _client() as client:
        response = client.post("/api/burst", json={"n": 5, "max_new_tokens": 4})
        assert response.status_code == 200
        body = response.json()
        assert body["submitted"] == 5
        assert len(set(body["ids"])) == 5


def test_single_stream_endpoint_only_carries_its_own_tokens():
    with _client() as client:
        with client.stream("GET", "/api/stream", params={"prompt": "hi", "max_new_tokens": 4}) as response:
            assert response.status_code == 200
            events = _sse_events(response.iter_lines())

        top = events[0]
        assert top["type"] == "request_started"
        request_id = top["id"]
        assert all(e.get("id") == request_id for e in events if e["type"] != "metrics")
        assert [e["type"] for e in events].count("request_done") == 1
        text = "".join(e["text"] for e in events if e["type"] == "token")
        assert len(text) == 4


def test_blank_prompt_is_rejected():
    with _client() as client:
        assert client.post("/api/requests", json={"prompt": "   ", "max_new_tokens": 4}).status_code == 422
        assert client.post("/api/requests", json={"prompt": "", "max_new_tokens": 4}).status_code == 422
