"""Launch the QuatBook x StoikovKV OpenAI-compatible serving & telemetry endpoint.

Usage:
    python3 serve.py --bundle checkpoints/quatbook_bpe4k --port 8001 --stoikov-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
from quatbook.stoikov_bridge import HybridRiskRouter, build_http_server


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=str, default="checkpoints/quatbook_bpe4k")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--stoikov-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Upstream StoikovKV URL for risk-gated escalation (pass '' to disable).",
    )
    p.add_argument(
        "--polystrata-url",
        type=str,
        default="",
        help="Optional PolyStrata/Strata MoE fallback URL (used if StoikovKV is offline).",
    )
    args = p.parse_args()

    router = HybridRiskRouter.from_bundle(
        args.bundle,
        device=args.device,
        stoikov_url=args.stoikov_url or None,
        polystrata_url=args.polystrata_url or None,
    )
    server = build_http_server(router, host=args.host, port=args.port)
    print(f"QuatBook x StoikovKV x PolyStrata server listening on http://{args.host}:{args.port}")
    print(f"  Endpoints: /health | /v1/chat/completions | /telemetry | /metrics")
    print(f"  Upstream StoikovKV: {args.stoikov_url or 'disabled'}")
    print(f"  Upstream PolyStrata: {args.polystrata_url or 'disabled'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
