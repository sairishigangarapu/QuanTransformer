"""End-to-end integration test for the QuatBook x StoikovKV pipeline."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quatbook.stoikov_bridge import HybridRiskRouter, build_http_server


def _start_mock_stoikov() -> ThreadingHTTPServer:
    class MockStoikov(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok", "model": "Qwen2.5-7B-StoikovKV"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode())
            body = json.dumps(
                {
                    "id": "stoikov-mock-1",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"[StoikovKV-Escalated:{req.get('policy_mode')}] Grounded reply.",
                            }
                        }
                    ],
                    "telemetry": {
                        "kv_compression_ratio": 4.2,
                        "speculative_accept_rate": 0.87,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockStoikov)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read().decode("utf-8")


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def test_end_to_end_quatbook_stoikov_pipeline() -> None:
    bundle = Path(__file__).resolve().parents[1] / "checkpoints" / "quatbook_bpe4k"
    mock_stoikov = _start_mock_stoikov()
    stoikov_port = mock_stoikov.server_address[1]

    router = HybridRiskRouter.from_bundle(
        bundle,
        device="cpu",
        stoikov_url=f"http://127.0.0.1:{stoikov_port}",
    )
    qb_srv = build_http_server(router, host="127.0.0.1", port=0)
    qb_port = qb_srv.server_address[1]
    threading.Thread(target=qb_srv.serve_forever, daemon=True).start()

    try:
        base = f"http://127.0.0.1:{qb_port}"

        # 1. Health check
        health = json.loads(_get(f"{base}/health"))
        assert health["status"] == "ok"
        assert health["stoikov_upstream"] == f"http://127.0.0.1:{stoikov_port}"
        print(f"[PASS] /health ok | upstream={health['stoikov_upstream']}")

        # 2. Local O(1) QuatBook fast-path decode
        local_res = _post_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "ROMEO:\n"}],
                "max_tokens": 12,
                "temperature": 0.0,
                "allow_escalation": False,
            },
        )
        assert local_res["routed_to"] == "quatbook-local"
        assert local_res["escalated"] is False
        assert local_res["telemetry"]["kv_state_kb"] > 0
        print(
            f"[PASS] Local O(1) decode | tokens={local_res['telemetry']['tokens_generated']}, "
            f"kv={local_res['telemetry']['kv_state_kb']} KB, c_t={local_res['telemetry']['mean_confidence_c']}"
        )

        # 3. Risk-Gated Escalation to StoikovKV (conservative policy -> thin book triggers escalation)
        esc_res = _post_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "What is the live price of AAPL today?"}],
                "max_tokens": 32,
                "policy_mode": "conservative",
                "speculative": True,
                "allow_escalation": True,
            },
        )
        assert esc_res["routed_to"] == "stoikov-kv"
        assert esc_res["risk_halted"] is True
        assert esc_res["escalated"] is True
        assert "StoikovKV-Escalated:conservative" in esc_res["choices"][0]["message"]["content"]
        assert esc_res["telemetry"]["upstream_telemetry"]["kv_compression_ratio"] == 4.2
        print(
            f"[PASS] Risk-Gated Escalation -> StoikovKV | c_t={esc_res['telemetry']['mean_confidence_c']}, "
            f"upstream_kv_ratio={esc_res['telemetry']['upstream_telemetry']['kv_compression_ratio']}x"
        )

        # 3b. 3-way Failover: StoikovKV offline -> auto-route to PolyStrata/Strata MoE tier
        router_ps = HybridRiskRouter.from_bundle(
            bundle,
            device="cpu",
            stoikov_url="http://127.0.0.1:1",  # unreachable port
            polystrata_url=f"http://127.0.0.1:{stoikov_port}",
        )
        ps_res = router_ps.generate(
            prompt="Analyze this 100k repo using a giant MoE model.",
            policy_mode="conservative",
            allow_escalation=True,
        )
        assert ps_res["routed_to"] == "polystrata"
        assert ps_res["escalated"] is True
        assert router_ps.telemetry.snapshot()["polystrata_escalations_total"] == 1
        assert "quatbook_polystrata_escalations_total 1" in router_ps.telemetry.prometheus_text()
        print("[PASS] 3-way Failover -> PolyStrata/Strata MoE tier verified")

        # 4. Telemetry JSON + Prometheus /metrics scrape
        tel = json.loads(_get(f"{base}/telemetry"))
        assert tel["requests_total"] == 2 and tel["escalations_total"] == 1
        prom = _get(f"{base}/metrics")
        assert "quatbook_requests_total 2" in prom
        assert "quatbook_stoikov_escalations_total 1" in prom
        assert "quatbook_kv_state_bytes" in prom
        print(f"[PASS] /telemetry & /metrics Prometheus scrape verified")
    finally:
        qb_srv.shutdown()
        mock_stoikov.shutdown()

    print("\nALL QUATBOOK x STOIKOVKV PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    test_end_to_end_quatbook_stoikov_pipeline()
