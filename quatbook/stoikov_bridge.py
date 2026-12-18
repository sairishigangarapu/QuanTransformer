"""End-to-End QuatBook x StoikovKV Bridge, Risk-Gated Router & Prometheus Telemetry.

Connects QuatBook's O(1)-state Q-DeltaLOB engine with a StoikovKV serving cluster:
1. StoikovKVClient: Talks directly to StoikovKV (/health, /v1/chat/completions, /telemetry).
2. HybridRiskRouter: Runs fast O(1)-memory QuatBook locally; when QuatBook's Risk Engine
   flags a thin book (c_t < c_min), automatically escalates to StoikovKV (policy_mode='hybrid',
   speculative=True) or abstains cleanly.
3. QuatBookServer: OpenAI + StoikovKV-compatible HTTP server (/health, /v1/chat/completions,
   /telemetry, /metrics in Prometheus exposition format for StoikovKV's Grafana stack).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import torch
import torch.nn.functional as F

from .checkpoint import load_safetensors_bundle
from .data import QuatBookTokenizer
from .model import QuatBookConfig, QuatBookLM


POLICY_RISK_THRESHOLDS = {
    "aggressive": 0.15,   # Allow more local QuatBook execution
    "hybrid": 0.45,       # Balanced risk-gated escalation to StoikovKV
    "conservative": 0.75, # Strict: escalate unless QuatBook book is very liquid
}


def _state_bytes(states) -> int:
    total = 0
    for st in states:
        for t in (st.S_state, st.Z_state, st.local_a_rot, st.local_a, st.local_v, st.prev_xbar):
            total += t.numel() * t.element_size()
    return total


@dataclass
class QuatBookTelemetry:
    """Thread-safe live metrics + Prometheus exposition exporter."""

    requests_total: int = 0
    tokens_generated: int = 0
    risk_halts_total: int = 0
    escalations_total: int = 0
    polystrata_escalations_total: int = 0
    last_ttft_ms: float = 0.0
    last_tpot_ms: float = 0.0
    last_tok_per_sec: float = 0.0
    last_kv_state_bytes: int = 0
    last_mean_confidence: float = 0.0
    last_mean_unfilled_mu: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        tokens: int,
        ttft_ms: float,
        tpot_ms: float,
        kv_bytes: int,
        mean_c: float,
        mean_mu: float,
        risk_halted: bool,
        escalated: bool,
        escalated_target: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.requests_total += 1
            self.tokens_generated += tokens
            if risk_halted:
                self.risk_halts_total += 1
            if escalated:
                self.escalations_total += 1
                if escalated_target == "polystrata":
                    self.polystrata_escalations_total += 1
            self.last_ttft_ms = ttft_ms
            self.last_tpot_ms = tpot_ms
            self.last_tok_per_sec = (1000.0 / tpot_ms) if tpot_ms > 0 else 0.0
            self.last_kv_state_bytes = kv_bytes
            self.last_mean_confidence = mean_c
            self.last_mean_unfilled_mu = mean_mu

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            gpu_mem_mb = (
                torch.cuda.memory_allocated() / (1024 * 1024)
                if torch.cuda.is_available()
                else 0.0
            )
            return {
                "requests_total": self.requests_total,
                "tokens_generated": self.tokens_generated,
                "risk_halts_total": self.risk_halts_total,
                "escalations_total": self.escalations_total,
                "polystrata_escalations_total": self.polystrata_escalations_total,
                "last_ttft_ms": round(self.last_ttft_ms, 3),
                "last_tpot_ms": round(self.last_tpot_ms, 3),
                "last_tok_per_sec": round(self.last_tok_per_sec, 1),
                "kv_state_kb": round(self.last_kv_state_bytes / 1024.0, 2),
                "last_mean_confidence_c": round(self.last_mean_confidence, 4),
                "last_mean_unfilled_mu": round(self.last_mean_unfilled_mu, 4),
                "gpu_mem_allocated_mb": round(gpu_mem_mb, 2),
            }

    def prometheus_text(self) -> str:
        snap = self.snapshot()
        lines = [
            "# HELP quatbook_requests_total Total chat completion requests served.",
            "# TYPE quatbook_requests_total counter",
            f"quatbook_requests_total {snap['requests_total']}",
            "# HELP quatbook_tokens_generated_total Total tokens decoded.",
            "# TYPE quatbook_tokens_generated_total counter",
            f"quatbook_tokens_generated_total {snap['tokens_generated']}",
            "# HELP quatbook_risk_halts_total Total requests where Risk Engine flagged thin book.",
            "# TYPE quatbook_risk_halts_total counter",
            f"quatbook_risk_halts_total {snap['risk_halts_total']}",
            "# HELP quatbook_stoikov_escalations_total Total requests escalated to StoikovKV or PolyStrata.",
            "# TYPE quatbook_stoikov_escalations_total counter",
            f"quatbook_stoikov_escalations_total {snap['escalations_total']}",
            "# HELP quatbook_polystrata_escalations_total Total requests escalated to PolyStrata/Strata.",
            "# TYPE quatbook_polystrata_escalations_total counter",
            f"quatbook_polystrata_escalations_total {snap['polystrata_escalations_total']}",
            "# HELP quatbook_kv_state_bytes Constant O(1) Q-DeltaLOB decode state size in bytes.",
            "# TYPE quatbook_kv_state_bytes gauge",
            f"quatbook_kv_state_bytes {self.last_kv_state_bytes}",
            "# HELP quatbook_tok_per_sec Latest streaming decode throughput.",
            "# TYPE quatbook_tok_per_sec gauge",
            f"quatbook_tok_per_sec {snap['last_tok_per_sec']}",
            "# HELP quatbook_mean_confidence Latest Risk Engine execution confidence c_t.",
            "# TYPE quatbook_mean_confidence gauge",
            f"quatbook_mean_confidence {snap['last_mean_confidence_c']}",
            "# HELP quatbook_mean_unfilled_mu Latest Q-DeltaLOB unfilled order ratio mu_t.",
            "# TYPE quatbook_mean_unfilled_mu gauge",
            f"quatbook_mean_unfilled_mu {snap['last_mean_unfilled_mu']}",
            "# HELP quatbook_gpu_mem_allocated_mb Live GPU VRAM allocated in MB.",
            "# TYPE quatbook_gpu_mem_allocated_mb gauge",
            f"quatbook_gpu_mem_allocated_mb {snap['gpu_mem_allocated_mb']}",
        ]
        return "\n".join(lines) + "\n"


class StoikovKVClient:
    """Lightweight stdlib HTTP client for a live StoikovKV inference server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 128,
        temperature: float = 0.7,
        policy_mode: str = "hybrid",
        speculative: bool = True,
    ) -> Dict[str, Any]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "policy_mode": policy_mode,
                "speculative": speculative,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


class HybridRiskRouter:
    """3-way inference router: QuatBook O(1) local -> StoikovKV -> PolyStrata/Strata."""

    def __init__(
        self,
        model: QuatBookLM,
        cfg: QuatBookConfig,
        tokenizer: QuatBookTokenizer,
        device: torch.device,
        stoikov_url: Optional[str] = None,
        polystrata_url: Optional[str] = None,
    ) -> None:
        self.model = model.eval()
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.device = device
        self.stoikov = StoikovKVClient(stoikov_url) if stoikov_url else None
        self.polystrata = StoikovKVClient(polystrata_url) if polystrata_url else None
        self.telemetry = QuatBookTelemetry()

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        device: Optional[str] = None,
        stoikov_url: Optional[str] = None,
        polystrata_url: Optional[str] = None,
    ) -> "HybridRiskRouter":
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model, cfg = load_safetensors_bundle(bundle_dir, device=dev)
        tok = QuatBookTokenizer.load(Path(bundle_dir) / "tokenizer.json")
        return cls(
            model,
            cfg,
            tok,
            dev,
            stoikov_url=stoikov_url,
            polystrata_url=polystrata_url,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 64,
        temperature: float = 0.7,
        policy_mode: str = "hybrid",
        speculative: bool = True,
        allow_escalation: bool = True,
    ) -> Dict[str, Any]:
        c_min = POLICY_RISK_THRESHOLDS.get(policy_mode, 0.45)
        full_prompt = f"{system_prompt}\n{prompt}" if system_prompt else prompt
        ids = self.tokenizer.encode(full_prompt)
        if not ids:
            ids = [self.tokenizer.bos_id or 0]

        prompt_t = torch.tensor([ids], dtype=torch.long, device=self.device)

        # 1. Parallel Prefill (Fused Triton on CUDA, Chunkwise WY on CPU)
        t0 = time.perf_counter()
        pre = self.model(prompt_t, return_state=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        states = pre["states"]
        kv_bytes = _state_bytes(states)
        prompt_conf = pre["confidence"][0, -1].item()
        prompt_mu = pre["mu"][0, :, -1].mean().item()

        # 2. Risk-Gated Escalation: StoikovKV first, then PolyStrata/Strata MoE fallback
        if allow_escalation and prompt_conf < c_min:
            upstreams = [
                ("stoikov-kv", self.stoikov),
                ("polystrata", self.polystrata),
            ]
            for route_name, client in upstreams:
                if client is None:
                    continue
                try:
                    up_resp = client.chat(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        policy_mode=policy_mode,
                        speculative=speculative,
                    )
                    reply_text = (
                        up_resp.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    self.telemetry.record(
                        tokens=0,
                        ttft_ms=ttft_ms,
                        tpot_ms=0.0,
                        kv_bytes=kv_bytes,
                        mean_c=prompt_conf,
                        mean_mu=prompt_mu,
                        risk_halted=True,
                        escalated=True,
                        escalated_target=route_name,
                    )
                    return {
                        "content": reply_text,
                        "routed_to": route_name,
                        "risk_halted": True,
                        "escalated": True,
                        "telemetry": {
                            "ttft_ms": round(ttft_ms, 3),
                            "tpot_ms": 0.0,
                            "kv_state_kb": round(kv_bytes / 1024.0, 2),
                            "mean_confidence_c": round(prompt_conf, 4),
                            "mean_unfilled_mu": round(prompt_mu, 4),
                            "policy_mode": policy_mode,
                            "c_min": c_min,
                            "upstream_telemetry": up_resp.get("telemetry", {}),
                        },
                    }
                except (urllib.error.URLError, TimeoutError, OSError):
                    continue  # Try next upstream tier (or fall through to local O(1))

        # 3. Local O(1) Streaming Decode
        logits_t = pre["logits"][:, -1]
        gen_ids: List[int] = []
        confs: List[float] = [prompt_conf]
        mus: List[float] = [prompt_mu]

        t_dec0 = time.perf_counter()
        for _ in range(max_tokens):
            if temperature <= 1e-5:
                next_tok = logits_t.argmax(dim=-1)
            else:
                probs = F.softmax(logits_t / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            tok_id = next_tok.item()
            if self.tokenizer.eos_id is not None and tok_id == self.tokenizer.eos_id:
                break
            gen_ids.append(tok_id)

            step_out = self.model.decode_step(next_tok, states)
            states = step_out["states"]
            logits_t = step_out["logits"]
            confs.append(step_out["confidence"][0].item())
            mus.append(step_out["mu"][0].mean().item())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        tpot_ms = dec_ms / max(1, len(gen_ids))
        mean_c = sum(confs) / len(confs)
        mean_mu = sum(mus) / len(mus)
        risk_halted = mean_c < c_min

        self.telemetry.record(
            tokens=len(gen_ids),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            kv_bytes=kv_bytes,
            mean_c=mean_c,
            mean_mu=mean_mu,
            risk_halted=risk_halted,
            escalated=False,
        )

        return {
            "content": self.tokenizer.decode(gen_ids, skip_special_tokens=True),
            "routed_to": "quatbook-local",
            "risk_halted": risk_halted,
            "escalated": False,
            "telemetry": {
                "ttft_ms": round(ttft_ms, 3),
                "tpot_ms": round(tpot_ms, 3),
                "tok_per_sec": round((1000.0 / tpot_ms) if tpot_ms > 0 else 0.0, 1),
                "tokens_generated": len(gen_ids),
                "kv_state_kb": round(kv_bytes / 1024.0, 2),
                "mean_confidence_c": round(mean_c, 4),
                "mean_unfilled_mu": round(mean_mu, 4),
                "policy_mode": policy_mode,
                "c_min": c_min,
            },
        }


def build_http_server(
    router: HybridRiskRouter, host: str = "127.0.0.1", port: int = 8001
) -> ThreadingHTTPServer:
    """Create an OpenAI + StoikovKV-compatible HTTP server with Prometheus /metrics."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep stdout clean (SSD-guard friendly)

        def _send_json(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "QuatBookLM (Q-DeltaLOB + StoikovKV Bridge)",
                        "device": str(router.device),
                        "vocab_size": router.cfg.vocab_size,
                        "d_quat": router.cfg.d_quat,
                        "n_layers": router.cfg.n_layers,
                        "n_heads": router.cfg.n_heads,
                        "n_kv_heads": router.cfg.n_kv_heads or router.cfg.n_heads,
                        "stoikov_upstream": router.stoikov.base_url if router.stoikov else None,
                        "polystrata_upstream": router.polystrata.base_url if router.polystrata else None,
                    },
                )
            elif self.path == "/telemetry":
                self._send_json(200, router.telemetry.snapshot())
            elif self.path == "/metrics":
                txt = router.telemetry.prometheus_text().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))

            messages = req.get("messages", [])
            system_prompt = ""
            user_parts = []
            for m in messages:
                if m.get("role") == "system":
                    system_prompt = m.get("content", "")
                else:
                    user_parts.append(m.get("content", ""))
            prompt = req.get("prompt", "\n".join(user_parts))

            res = router.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=int(req.get("max_tokens", 64)),
                temperature=float(req.get("temperature", 0.7)),
                policy_mode=str(req.get("policy_mode", "hybrid")),
                speculative=bool(req.get("speculative", True)),
                allow_escalation=bool(req.get("allow_escalation", True)),
            )
            self._send_json(
                200,
                {
                    "id": f"quatbook-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "model": "quatbook-qdeltalob",
                    "routed_to": res["routed_to"],
                    "risk_halted": res["risk_halted"],
                    "escalated": res["escalated"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": res["content"]},
                            "finish_reason": "stop",
                        }
                    ],
                    "telemetry": res["telemetry"],
                },
            )

    return ThreadingHTTPServer((host, port), Handler)
