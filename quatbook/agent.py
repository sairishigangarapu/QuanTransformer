"""Risk-Gated Long-Horizon Agent Harness for QuatBook (Q-DeltaLOB / 3:1 Hybrid).

Unifies three architectural primitives for coding, web search, and skill usage:
1. Progressive Skill Loading (SkillRegistry): Only 1-line summaries enter turn 0;
   full instructions are injected via <|tool_result|> only when requested.
2. Dual Tool Triggers:
   - Model-initiated: emits <|tool_call|>{"name": ..., "args": {...}}<|/tool_call|>
   - Risk-Engine safety net: when execution confidence c_t < c_low for k consecutive
     tokens, pauses generation and signals a thin-book verification hook.
3. Microsecond Hidden-State Checkpointing (snapshot / rollback):
   Clone and restore QuatBookLM layer states (S_t, Z_t, window, hybrid KV) around
   speculative edits or failed tool branches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .data import QuatBookTokenizer
from .model import LayerState, QuatBookLM


ToolFn = Callable[..., str]


@dataclass
class SkillSpec:
    name: str
    description: str
    instructions: str


class SkillRegistry:
    """Progressive-disclosure skill store (summaries at turn 0, full text on demand)."""

    def __init__(self) -> None:
        self._skills: Dict[str, SkillSpec] = {}

    def register(self, name: str, description: str, instructions: str) -> None:
        self._skills[name] = SkillSpec(
            name=name, description=description, instructions=instructions
        )

    def list_summaries(self) -> str:
        if not self._skills:
            return "(no skills registered)"
        return "\n".join(f"- {s.name}: {s.description}" for s in self._skills.values())

    def load(self, name: str) -> str:
        if name not in self._skills:
            available = ", ".join(sorted(self._skills.keys())) or "none"
            return f"ERROR: Unknown skill '{name}'. Available: {available}"
        s = self._skills[name]
        return f"<|skill|>\n# {s.name}\n{s.instructions}\n<|/skill|>"


class ToolRegistry:
    """Safe, extensible tool dispatcher for coding, web search, and skills."""

    def __init__(self, skills: Optional[SkillRegistry] = None) -> None:
        self._tools: Dict[str, ToolFn] = {}
        self.skills = skills or SkillRegistry()
        self.register("load_skill", self._load_skill)

    def register(self, name: str, fn: ToolFn) -> None:
        self._tools[name] = fn

    def _load_skill(self, name: str) -> str:
        return self.skills.load(name)

    def register_workspace_reader(self, root_dir: str | Path, max_bytes: int = 16384) -> None:
        """Register a sandboxed read_file tool restricted to root_dir."""
        root = Path(root_dir).resolve()

        def read_file(path: str) -> str:
            target = (root / path).resolve()
            if root not in target.parents and target != root:
                return f"ERROR: Path escapes workspace root: {path}"
            if not target.is_file():
                return f"ERROR: File not found: {path}"
            raw = target.read_bytes()[:max_bytes]
            return raw.decode("utf-8", errors="replace")

        self.register("read_file", read_file)

    def dispatch(self, name: str, args: Dict[str, Any]) -> str:
        if name not in self._tools:
            return f"ERROR: Unknown tool '{name}'. Available: {', '.join(sorted(self._tools))}"
        try:
            return str(self._tools[name](**args))
        except Exception as exc:
            return f"ERROR running tool '{name}': {type(exc).__name__}: {exc}"


def parse_tool_call(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse JSON payload inside <|tool_call|>...<|/tool_call|>."""
    start_tag, end_tag = "<|tool_call|>", "<|/tool_call|>"
    if start_tag not in text or end_tag not in text:
        return None
    inner = text.split(start_tag, 1)[1].split(end_tag, 1)[0].strip()
    try:
        obj = json.loads(inner)
        name = str(obj["name"])
        args = obj.get("args", {})
        if not isinstance(args, dict):
            return None
        return name, args
    except Exception:
        return None


@dataclass
class AgentSnapshot:
    states: List[LayerState]
    last_logits: torch.Tensor
    last_conf: float
    last_mu: float
    transcript_len: int


@dataclass
class AgentRunResult:
    output: str
    tool_events: List[Dict[str, Any]] = field(default_factory=list)
    mean_confidence: float = 0.0
    mean_unfilled_mu: float = 0.0
    risk_triggered: bool = False
    snapshots_taken: int = 0


class QuatBookAgent:
    """Stateful long-horizon agent session backed by QuatBookLM."""

    def __init__(
        self,
        model: QuatBookLM,
        tokenizer: QuatBookTokenizer,
        tools: Optional[ToolRegistry] = None,
        device: Optional[torch.device] = None,
        c_low: float = 0.25,
        risk_streak: int = 3,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.tools = tools or ToolRegistry()
        self.device = device or next(model.parameters()).device
        self.c_low = c_low
        self.risk_streak = risk_streak

        self._states: List[LayerState] = []
        self._last_logits: Optional[torch.Tensor] = None
        self._last_conf: float = 1.0
        self._last_mu: float = 0.0
        self._transcript: List[int] = []
        self._snapshots: Dict[str, AgentSnapshot] = {}

    @torch.no_grad()
    def ingest(self, text: str) -> Tuple[float, float]:
        """Feed text (system prompt, user message, or <|tool_result|>) into live state."""
        ids = self.tokenizer.encode(text)
        if not ids:
            return self._last_conf, self._last_mu

        if not self._states:
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model(x, return_state=True)
            self._states = out["states"]
            self._last_logits = out["logits"][:, -1]
            self._last_conf = float(out["confidence"][0, -1].item())
            self._last_mu = float(out["mu"][0, :, -1].mean().item())
        else:
            for tid in ids:
                tok = torch.tensor([tid], dtype=torch.long, device=self.device)
                out = self.model.decode_step(tok, self._states)
                self._states = out["states"]
                self._last_logits = out["logits"]
                self._last_conf = float(out["confidence"][0].item())
                self._last_mu = float(out["mu"][0].mean().item())

        self._transcript.extend(ids)
        return self._last_conf, self._last_mu

    def snapshot(self, label: str) -> None:
        """Save exact hidden state before a risky tool call or code edit attempt."""
        assert self._last_logits is not None, "Call ingest() before snapshot()"
        self._snapshots[label] = AgentSnapshot(
            states=self.model.clone_states(self._states),
            last_logits=self._last_logits.clone(),
            last_conf=self._last_conf,
            last_mu=self._last_mu,
            transcript_len=len(self._transcript),
        )

    def rollback(self, label: str) -> None:
        """Restore exact hidden state & transcript position from a saved snapshot."""
        snap = self._snapshots[label]
        self._states = self.model.clone_states(snap.states)
        self._last_logits = snap.last_logits.clone()
        self._last_conf = snap.last_conf
        self._last_mu = snap.last_mu
        self._transcript = self._transcript[: snap.transcript_len]

    def call_tool_and_observe(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tool, wrap output in <|tool_result|>, and update Order Book state."""
        result_text = self.tools.dispatch(name, args)
        wrapped = f"\n<|tool_result|>\n{result_text}\n<|/tool_result|>\n"
        conf_before = self._last_conf
        conf_after, mu_after = self.ingest(wrapped)
        return {
            "tool": name,
            "args": args,
            "result": result_text,
            "conf_before": round(conf_before, 4),
            "conf_after": round(conf_after, 4),
            "mu_after": round(mu_after, 4),
        }

    @torch.no_grad()
    def run(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        risk_fallback_tool: Optional[Tuple[str, Dict[str, Any]]] = None,
    ) -> AgentRunResult:
        """Run one agent turn with dual tool triggers (model <|tool_call|> or low c_t)."""
        system_header = (
            "<|system|>\nAvailable skills:\n"
            f"{self.tools.skills.list_summaries()}\n"
            f"<|user|>\n{prompt}\n<|assistant|>\n"
        )
        self.ingest(system_header)
        self.snapshot("turn_start")

        generated_ids: List[int] = []
        confs: List[float] = [self._last_conf]
        mus: List[float] = [self._last_mu]
        tool_events: List[Dict[str, Any]] = []
        low_conf_streak = 0
        risk_triggered = False

        for _ in range(max_new_tokens):
            assert self._last_logits is not None
            if temperature <= 1e-5:
                next_tok = self._last_logits.argmax(dim=-1)
            else:
                probs = F.softmax(self._last_logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            tid = int(next_tok.item())
            if self.tokenizer.eos_id is not None and tid == self.tokenizer.eos_id:
                break

            out = self.model.decode_step(next_tok, self._states)
            self._states = out["states"]
            self._last_logits = out["logits"]
            self._last_conf = float(out["confidence"][0].item())
            self._last_mu = float(out["mu"][0].mean().item())
            self._transcript.append(tid)

            generated_ids.append(tid)
            confs.append(self._last_conf)
            mus.append(self._last_mu)

            # Check Trigger 1: Model emitted complete <|tool_call|>...<|/tool_call|>
            decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            parsed = parse_tool_call(decoded)
            if parsed is not None:
                name, args = parsed
                tool_events.append(self.call_tool_and_observe(name, args))
                break

            # Check Trigger 2: Risk Engine thin-book override (c_t < c_low for k tokens)
            if self._last_conf < self.c_low:
                low_conf_streak += 1
            else:
                low_conf_streak = 0

            if low_conf_streak >= self.risk_streak:
                risk_triggered = True
                if risk_fallback_tool is not None:
                    name, args = risk_fallback_tool
                    tool_events.append(self.call_tool_and_observe(name, args))
                break

        return AgentRunResult(
            output=self.tokenizer.decode(generated_ids, skip_special_tokens=False),
            tool_events=tool_events,
            mean_confidence=sum(confs) / max(1, len(confs)),
            mean_unfilled_mu=sum(mus) / max(1, len(mus)),
            risk_triggered=risk_triggered,
            snapshots_taken=len(self._snapshots),
        )
