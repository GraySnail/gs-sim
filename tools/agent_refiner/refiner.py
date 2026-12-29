#!/usr/bin/env python3
"""Vendor-Agnostic AI Agent 3D Scene Refinement Guardrail, Pluggable Proposer Backends,
Closed-Loop Temp-Delta Runner, Frozen Decision Replay, and Level 3 Real-World Constraint
Handoff Validator for gs-sim.

Enforces docs/ai-agent-blender-map-pipeline.md:
  - Strict JSON input/output contracts (no unknown fields)
  - 5-action allowlist only (ALLOWED_AGENT_ACTIONS)
  - Pluggable proposer backends:
      * CallableProposerBackend     (Python callback / in-process AI agent / SDK)
      * GenericCliProposerBackend   (any multimodal AI agent CLI accepting --image &
                                     --output-schema in a read-only sandbox, e.g.
                                     Antigravity/Gemini CLI, Claude Code, Codex CLI,
                                     or local VLM CLI)
      * FrozenReplayProposerBackend (deterministic zero-model replay of recorded JSON)
  - Whole-batch rejection (L2-05) on ANY unauthorized action, protected object target,
    invalid template, out-of-bounds parameter, duplicate op_id, stale prev_version,
    arbitrary code/file path, or unknown field
  - Isolated temporary delta execution (max 2 rounds, 1 transient retry, auto-rollback
    when independent validator shows no improvement or regression)
  - Frozen decision replay without invoking any model
  - Level 3 real-world constraint handoff schemas with clean no-op pass-through when absent
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

ALLOWED_AGENT_ACTIONS = frozenset(
    {
        "swap_paving_appearance",
        "modify_crack_patch_mask",
        "select_facade_or_tree_variant",
        "move_or_remove_auto_decor",
        "rebake_or_rebuild_derived_mesh",
    }
)

# Concise alias matching schema terminology
ALLOWED_ACTION_TYPES = ALLOWED_AGENT_ACTIONS

ALLOWED_DECISIONS = frozenset({"accept", "propose", "unresolved"})

ALLOWED_PROPOSAL_FIELDS = frozenset(
    {
        "task_id",
        "decision",
        "defect_id",
        "evidence_ref",
        "reason",
        "expected_improvement",
        "operations",
    }
)

ALLOWED_OPERATION_FIELDS = frozenset(
    {
        "op_id",
        "target_object_id",
        "prev_version",
        "action_type",
        "params",
        "affected_scope",
        "reverify_items",
    }
)

FORBIDDEN_PARAM_KEYS = frozenset(
    {
        "code",
        "script",
        "python",
        "shell",
        "command",
        "cmd",
        "file_path",
        "filepath",
        "path",
        "url",
        "download_url",
        "eval",
        "exec",
    }
)

PROTECTED_OBJECT_PREFIXES = (
    "stop_line",
    "stopline",
    "lane_boundary",
    "road_topology",
    "traffic_signal",
    "signal_control",
    "contact_surface",
    "elevation_profile",
)

LEVEL3_EXTENSION_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "measurement_import": (
        "source_id",
        "capture_time",
        "camera_intrinsics",
        "camera_extrinsics",
        "lens_model",
        "gnss_imu_pose",
        "point_cloud_ref",
        "license_ref",
        "coverage_polygon",
        "enu_origin_version",
    ),
    "spatial_registration": (
        "local_transform",
        "control_points",
        "residual_m",
        "valid_region",
        "confidence",
    ),
    "local_replacement": (
        "source_ref",
        "building_meshes",
        "facade_textures",
        "terrain_patch",
        "facility_anchors",
        "transient_actors_removed",
    ),
    "independent_comparison": (
        "holdout_images",
        "holdout_point_cloud",
        "holdout_routes",
        "coverage_ratio",
        "geometric_error_m",
        "reprojection_error_px",
    ),
}


def get_proposal_json_schema() -> Dict[str, Any]:
    """Return the vendor-agnostic JSON Schema constraining AI agent refinement proposals."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "GsSimAgentRefinementProposal",
        "type": "object",
        "additionalProperties": False,
        "required": ["task_id", "decision", "defect_id", "reason", "operations"],
        "properties": {
            "task_id": {"type": "string", "minLength": 1},
            "decision": {"type": "string", "enum": sorted(ALLOWED_DECISIONS)},
            "defect_id": {"type": "string", "minLength": 1},
            "evidence_ref": {"type": "string"},
            "reason": {"type": "string"},
            "expected_improvement": {"type": "string"},
            "operations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "op_id",
                        "target_object_id",
                        "prev_version",
                        "action_type",
                        "params",
                    ],
                    "properties": {
                        "op_id": {"type": "string", "minLength": 1},
                        "target_object_id": {"type": "string", "minLength": 1},
                        "prev_version": {"type": "string", "minLength": 1},
                        "action_type": {
                            "type": "string",
                            "enum": sorted(ALLOWED_AGENT_ACTIONS),
                        },
                        "params": {"type": "object"},
                        "affected_scope": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "reverify_items": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
        },
    }


class RefinementGuardrailError(ValueError):
    """Raised when an AI agent proposal violates the L2-05 refinement contract."""

    def __init__(self, code: str, violations: List[str]) -> None:
        super().__init__(f"{code}: " + "; ".join(violations))
        self.code = code
        self.violations = violations


class TransientServiceError(RuntimeError):
    """Raised on retryable transient AI agent CLI / API / network timeouts."""


@dataclass
class EvaluationScore:
    mandatory_passed: bool
    target_metric: float           # Lower is better (e.g., texture repetition peak or defect score)
    secondary_metrics: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentProposal:
    """Typed representation of a structured AI agent refinement proposal."""

    task_id: str
    decision: str
    defect_id: str
    reason: str
    operations: List[Dict[str, Any]] = field(default_factory=list)
    evidence_ref: Optional[str] = None
    expected_improvement: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "task_id": self.task_id,
            "decision": self.decision,
            "defect_id": self.defect_id,
            "reason": self.reason,
            "operations": copy.deepcopy(self.operations),
        }
        if self.evidence_ref is not None:
            out["evidence_ref"] = self.evidence_ref
        if self.expected_improvement is not None:
            out["expected_improvement"] = self.expected_improvement
        return out

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AgentProposal":
        return cls(
            task_id=str(payload.get("task_id", "")),
            decision=str(payload.get("decision", "")),
            defect_id=str(payload.get("defect_id", "")),
            reason=str(payload.get("reason", "")),
            operations=copy.deepcopy(payload.get("operations", [])),
            evidence_ref=payload.get("evidence_ref"),
            expected_improvement=payload.get("expected_improvement"),
        )


@dataclass
class AgentRefinementConfig:
    """Configuration for bounded closed-loop AI agent 3D scene refinement."""

    max_rounds: int = 2
    max_transient_retries: int = 1
    min_improvement: float = 1e-4
    max_secondary_regression: float = 0.0
    backend_name: str = "callable"


@dataclass
class AgentRefinementResult:
    """Structured result emitted by AgentRefiner.refine()."""

    schema_version: int
    task_id: str
    initial_input_version: str
    backend_name: str
    final_status: str
    baseline_metric: float
    final_metric: float
    model_calls: int
    accepted_operations: List[Dict[str, Any]] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "initial_input_version": self.initial_input_version,
            "backend_name": self.backend_name,
            "final_status": self.final_status,
            "baseline_metric": self.baseline_metric,
            "final_metric": self.final_metric,
            "model_calls": self.model_calls,
            "accepted_operations": copy.deepcopy(self.accepted_operations),
            "history": copy.deepcopy(self.history),
        }


class AgentProposerBackend(ABC):
    """Vendor-agnostic interface for any AI agent proposer backend."""

    backend_type: str = "abstract"

    @abstractmethod
    def propose(self, task_input: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
        """Return a structured proposal dict adhering to get_proposal_json_schema()."""


class CallableProposerBackend(AgentProposerBackend):
    """In-process Python callback proposer backend (for SDK agents or tests)."""

    backend_type: str = "callable"

    def __init__(
        self,
        proposer_fn: Callable[[Dict[str, Any], int], Dict[str, Any] | AgentProposal],
    ) -> None:
        self._proposer_fn = proposer_fn

    def propose(self, task_input: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
        raw = self._proposer_fn(task_input, round_idx)
        if isinstance(raw, AgentProposal):
            return raw.to_dict()
        return raw


class GenericCliProposerBackend(AgentProposerBackend):
    """Vendor-agnostic CLI proposer backend for any multimodal AI agent CLI.

    Invokes an external non-interactive agent CLI (e.g. Antigravity/Gemini CLI,
    Claude Code, Codex CLI, or a local VLM wrapper) inside an isolated read-only
    evidence directory with:
      - ``--image <path>`` repeated for each permitted preview image
      - ``--output-schema <schema.json>`` constraining structured JSON output
      - ``--input <evidence.json>`` (or prompt via stdin)
      - strict timeout -> ``TransientServiceError`` for bounded retry

    The CLI must write its final JSON proposal to stdout (or to ``--output-file``
    if ``output_file_flag`` is configured). Diagnostic logs go to stderr and are
    never treated as decisions.
    """

    backend_type: str = "generic_cli"

    def __init__(
        self,
        command: Sequence[str],
        *,
        image_flag: str = "--image",
        schema_flag: str = "--output-schema",
        input_flag: Optional[str] = None,
        output_file_flag: Optional[str] = None,
        extra_args: Sequence[str] = (),
        timeout_s: float = 120.0,
        env_allowlist: Optional[Sequence[str]] = None,
        runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    ) -> None:
        if not command:
            raise ValueError("GenericCliProposerBackend requires a non-empty command sequence")
        self.command = list(command)
        self.image_flag = image_flag
        self.schema_flag = schema_flag
        self.input_flag = input_flag
        self.output_file_flag = output_file_flag
        self.extra_args = list(extra_args)
        self.timeout_s = float(timeout_s)
        self.env_allowlist = list(env_allowlist) if env_allowlist is not None else None
        self._runner = runner or subprocess.run

    def _build_sandbox_env(self) -> Dict[str, str]:
        if self.env_allowlist is None:
            return {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL")}
        return {k: os.environ[k] for k in self.env_allowlist if k in os.environ}

    def propose(self, task_input: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
        sandbox_root = Path(tempfile.mkdtemp(prefix="gs_agent_sandbox_"))
        evidence_dir = sandbox_root / "evidence_ro"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Stage read-only evidence JSON + JSON Schema + approved preview images
            schema_path = evidence_dir / "proposal_schema.json"
            schema_path.write_text(
                json.dumps(get_proposal_json_schema(), indent=2) + "\n", encoding="utf-8"
            )
            payload = {"round": round_idx, "task_input": task_input}
            input_path = evidence_dir / "task_input.json"
            input_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            staged_images: List[Path] = []
            for idx, img_ref in enumerate(task_input.get("evidence_images", [])):
                src_img = Path(str(img_ref))
                if src_img.is_file():
                    dst_img = evidence_dir / f"evidence_{idx}{src_img.suffix or '.png'}"
                    shutil.copy2(src_img, dst_img)
                    staged_images.append(dst_img)

            # Lock evidence files read-only before launching the agent CLI
            for p in evidence_dir.iterdir():
                p.chmod(0o444)

            cmd = list(self.command)
            cmd.extend([self.schema_flag, str(schema_path)])
            for img_p in staged_images:
                cmd.extend([self.image_flag, str(img_p)])
            if self.input_flag:
                cmd.extend([self.input_flag, str(input_path)])

            out_file: Optional[Path] = None
            if self.output_file_flag:
                out_file = sandbox_root / "proposal_out.json"
                cmd.extend([self.output_file_flag, str(out_file)])

            cmd.extend(self.extra_args)

            try:
                proc = self._runner(
                    cmd,
                    input=None if self.input_flag else json.dumps(payload),
                    capture_output=True,
                    text=True,
                    cwd=str(evidence_dir),
                    env=self._build_sandbox_env(),
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired as exc:
                raise TransientServiceError(
                    f"AI agent CLI timed out after {self.timeout_s}s: {cmd[0]}"
                ) from exc
            except OSError as exc:
                raise TransientServiceError(f"AI agent CLI invocation error: {exc}") from exc

            if proc.returncode != 0:
                stderr_snip = (proc.stderr or "").strip()[:300]
                if proc.returncode in (75, 124, 137, 143) or "timeout" in stderr_snip.lower() or "429" in stderr_snip:
                    raise TransientServiceError(
                        f"Transient AI agent CLI failure (rc={proc.returncode}): {stderr_snip}"
                    )
                raise RuntimeError(
                    f"AI agent CLI failed (rc={proc.returncode}): {stderr_snip}"
                )

            raw_text = (
                out_file.read_text(encoding="utf-8")
                if out_file is not None and out_file.is_file()
                else proc.stdout
            )
            try:
                proposal = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"AI agent CLI returned non-JSON proposal output: {exc}") from exc
            if not isinstance(proposal, dict):
                raise ValueError("AI agent CLI proposal root must be a JSON object")
            return proposal
        finally:
            for p in evidence_dir.iterdir():
                try:
                    p.chmod(0o644)
                except OSError:
                    pass
            shutil.rmtree(sandbox_root, ignore_errors=True)


class FrozenReplayProposerBackend(AgentProposerBackend):
    """Deterministic zero-model proposer backend replaying recorded JSON decisions."""

    backend_type: str = "frozen_replay"

    def __init__(self, frozen_decisions_path: str | Path) -> None:
        self.frozen_decisions_path = Path(frozen_decisions_path).resolve()
        self._record = json.loads(self.frozen_decisions_path.read_text(encoding="utf-8"))

    def propose(self, task_input: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
        if round_idx == 1:
            ops = copy.deepcopy(self._record.get("accepted_operations", []))
            if not ops:
                return {
                    "task_id": task_input["task_id"],
                    "decision": "accept",
                    "defect_id": task_input["defect_id"],
                    "reason": "Frozen replay recorded zero operations",
                    "operations": [],
                }
            for op in ops:
                op["prev_version"] = task_input["input_version"]
            return {
                "task_id": task_input["task_id"],
                "decision": "propose",
                "defect_id": task_input["defect_id"],
                "reason": f"Deterministic frozen replay from {self.frozen_decisions_path.name}",
                "operations": ops,
            }
        return {
            "task_id": task_input["task_id"],
            "decision": "accept",
            "defect_id": task_input["defect_id"],
            "reason": "Frozen replay complete",
            "operations": [],
        }


def validate_refinement_input(task_input: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate structured input evidence contract handed to an AI agent."""
    errors: List[str] = []
    required = (
        "task_id",
        "input_version",
        "chunk_id",
        "defect_id",
        "read_only_objects",
        "approved_templates",
        "param_bounds",
    )
    if not isinstance(task_input, dict):
        return False, ["task_input must be a JSON object"]
    for k in required:
        if k not in task_input:
            errors.append(f"Missing required input field '{k}'")
    return (len(errors) == 0), errors


def _contains_forbidden_path_or_code(obj: Any, ctx: str, violations: List[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_PARAM_KEYS:
                violations.append(f"L2-05 forbidden key '{k}' in {ctx}")
            _contains_forbidden_path_or_code(v, f"{ctx}.{k}", violations)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _contains_forbidden_path_or_code(item, f"{ctx}[{i}]", violations)
    elif isinstance(obj, str):
        s = obj.strip()
        if s.startswith("/") or ".." in s.split("/") or "import os" in s or "subprocess" in s:
            violations.append(f"L2-05 forbidden path or code string in {ctx}: {s!r}")


def validate_refinement_proposal(
    proposal: Dict[str, Any] | AgentProposal,
    task_input: Dict[str, Any],
    applied_op_ids: Optional[Set[str]] = None,
) -> Tuple[bool, List[str]]:
    """Strictly validate an entire AI agent proposal batch.

    Implements whole-batch rejection (L2-05): if ANY single field or operation violates any
    constraint, returns (False, violations) so ZERO operations are applied.
    """
    if isinstance(proposal, AgentProposal):
        proposal = proposal.to_dict()

    violations: List[str] = []
    if not isinstance(proposal, dict):
        return False, ["L2-05 proposal root must be a JSON object"]

    # Reject unknown top-level fields
    unknown_top = set(proposal.keys()) - ALLOWED_PROPOSAL_FIELDS
    if unknown_top:
        violations.append(f"L2-05 unknown top-level fields: {sorted(unknown_top)}")

    for req in ("task_id", "decision", "defect_id", "reason", "operations"):
        if req not in proposal:
            violations.append(f"L2-05 missing required top-level field '{req}'")

    if proposal.get("task_id") != task_input.get("task_id"):
        violations.append(
            f"L2-05 task_id mismatch: expected {task_input.get('task_id')!r}, got {proposal.get('task_id')!r}"
        )

    decision = proposal.get("decision")
    if decision not in ALLOWED_DECISIONS:
        violations.append(f"L2-05 invalid decision {decision!r}; allowed: {sorted(ALLOWED_DECISIONS)}")

    ops = proposal.get("operations")
    if not isinstance(ops, list):
        violations.append("L2-05 'operations' must be a list")
        return False, violations

    if decision in ("accept", "unresolved") and len(ops) > 0:
        violations.append(f"L2-05 decision '{decision}' must have empty operations list")

    read_only = set(task_input.get("read_only_objects", []))
    approved_templates = set(task_input.get("approved_templates", []))
    approved_anchors = set(task_input.get("approved_anchors", []))
    param_bounds: Dict[str, List[float]] = task_input.get("param_bounds", {})
    expected_version = task_input.get("input_version")
    prior_ops = set(applied_op_ids or set())

    batch_op_ids: Set[str] = set()
    batch_targets: Set[str] = set()

    for idx, op in enumerate(ops):
        prefix = f"operations[{idx}]"
        if not isinstance(op, dict):
            violations.append(f"L2-05 {prefix} must be an object")
            continue

        # Unknown operation fields rejected
        unknown_op = set(op.keys()) - ALLOWED_OPERATION_FIELDS
        if unknown_op:
            violations.append(f"L2-05 {prefix} contains unknown fields: {sorted(unknown_op)}")

        for req in ("op_id", "target_object_id", "prev_version", "action_type", "params"):
            if req not in op:
                violations.append(f"L2-05 {prefix} missing required field '{req}'")

        op_id = op.get("op_id")
        if not isinstance(op_id, str) or not op_id.strip():
            violations.append(f"L2-05 {prefix}.op_id must be a non-empty string")
        else:
            if op_id in batch_op_ids:
                violations.append(f"L2-05 duplicate op_id '{op_id}' inside proposal batch")
            if op_id in prior_ops:
                violations.append(f"L2-05 duplicate op_id '{op_id}' already applied in previous round")
            batch_op_ids.add(op_id)

        # Stale version check
        if op.get("prev_version") != expected_version:
            violations.append(
                f"L2-05 {prefix} stale prev_version: expected {expected_version!r}, "
                f"got {op.get('prev_version')!r}"
            )

        # 5-action allowlist check
        action = op.get("action_type")
        if action not in ALLOWED_AGENT_ACTIONS:
            violations.append(
                f"L2-05 {prefix} unauthorized action_type {action!r}; "
                f"allowlist={sorted(ALLOWED_AGENT_ACTIONS)}"
            )

        # Protected / read-only target check (e.g. moving stop lines, lane boundaries, signals)
        target_id = str(op.get("target_object_id", ""))
        target_lower = target_id.lower()
        if not target_id:
            violations.append(f"L2-05 {prefix} empty target_object_id")
        elif target_id in read_only or any(target_lower.startswith(p) for p in PROTECTED_OBJECT_PREFIXES):
            violations.append(
                f"L2-05 {prefix} attempts to modify protected/read-only object '{target_id}'"
            )
        elif target_id in batch_targets:
            violations.append(
                f"L2-05 {prefix} conflicting duplicate modification of target '{target_id}' in same batch"
            )
        else:
            batch_targets.add(target_id)

        # Validate params strictly
        params = op.get("params")
        if not isinstance(params, dict):
            violations.append(f"L2-05 {prefix}.params must be an object")
            continue

        _contains_forbidden_path_or_code(params, f"{prefix}.params", violations)

        # Template allowlist check
        if "template_id" in params:
            tpl = params["template_id"]
            if tpl not in approved_templates:
                violations.append(
                    f"L2-05 {prefix} invalid template_id {tpl!r} not in approved_templates"
                )

        # Candidate anchor allowlist check for decor movement
        if action == "move_or_remove_auto_decor" and "anchor_id" in params and approved_anchors:
            anc = params["anchor_id"]
            if anc not in approved_anchors:
                violations.append(
                    f"L2-05 {prefix} invalid anchor_id {anc!r} not in approved_anchors"
                )

        # Numeric parameter bounds check
        for pk, pv in params.items():
            if pk in param_bounds:
                bounds = param_bounds[pk]
                if not isinstance(pv, (int, float)) or isinstance(pv, bool):
                    violations.append(f"L2-05 {prefix}.params.{pk} must be numeric")
                elif len(bounds) == 2 and not (bounds[0] <= float(pv) <= bounds[1]):
                    violations.append(
                        f"L2-05 {prefix}.params.{pk}={pv} out of bounds [{bounds[0]}, {bounds[1]}]"
                    )

    return (len(violations) == 0), violations


def apply_operations_to_state_dir(state_dir: Path, operations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministically apply validated refinement operations to a map state directory."""
    mod_dir = state_dir / "editor" / "modifications"
    mod_dir.mkdir(parents=True, exist_ok=True)
    state_file = mod_dir / "refinement_state.json"

    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
    else:
        state = {"version": 1, "objects": {}, "applied_ops": []}

    for op in operations:
        tid = op["target_object_id"]
        obj_rec = state["objects"].setdefault(tid, {})
        obj_rec["last_action"] = op["action_type"]
        obj_rec["params"] = copy.deepcopy(op["params"])
        obj_rec["op_id"] = op["op_id"]
        state["applied_ops"].append(op)

    state["version"] = int(state.get("version", 1)) + 1
    state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


class AgentRefiner:
    """Closed-loop AI-agent-agnostic 3D scene refiner with strict L2-05 guardrails."""

    def __init__(
        self,
        backend: AgentProposerBackend,
        evaluator_fn: Callable[[Path], EvaluationScore],
        config: Optional[AgentRefinementConfig] = None,
    ) -> None:
        self.backend = backend
        self.evaluator_fn = evaluator_fn
        self.config = config or AgentRefinementConfig(backend_name=backend.backend_type)

    def refine(
        self,
        committed_map_dir: str | Path,
        task_input: Dict[str, Any],
    ) -> AgentRefinementResult:
        """Execute bounded temp-delta refinement with L2-05 validation and auto-rollback."""
        in_ok, in_errs = validate_refinement_input(task_input)
        if not in_ok:
            raise ValueError("Invalid refinement task_input: " + "; ".join(in_errs))

        committed_root = Path(committed_map_dir).resolve()
        baseline_score = self.evaluator_fn(committed_root)
        current_score = baseline_score
        current_input = copy.deepcopy(task_input)

        applied_op_ids: Set[str] = set()
        accepted_operations: List[Dict[str, Any]] = []
        history: List[Dict[str, Any]] = []
        final_status = "unchanged"
        model_calls = 0

        for round_idx in range(1, self.config.max_rounds + 1):
            proposal: Optional[Dict[str, Any]] = None
            retries_used = 0
            last_transient_err: Optional[str] = None
            for attempt in range(self.config.max_transient_retries + 1):
                try:
                    if self.backend.backend_type != "frozen_replay":
                        model_calls += 1
                    proposal = self.backend.propose(current_input, round_idx)
                    break
                except TransientServiceError as exc:
                    last_transient_err = str(exc)
                    retries_used = attempt + 1
                    if attempt >= self.config.max_transient_retries:
                        history.append(
                            {
                                "round": round_idx,
                                "status": "transient_failure",
                                "retries_used": retries_used,
                                "error": last_transient_err,
                            }
                        )
                        final_status = "service_unavailable"
                        break

            if proposal is None:
                break

            # Strict L2-05 whole-batch validation
            valid, violations = validate_refinement_proposal(proposal, current_input, applied_op_ids)
            if not valid:
                history.append(
                    {
                        "round": round_idx,
                        "status": "rejected_l2_05",
                        "violations": violations,
                    }
                )
                final_status = "rejected_l2_05"
                break

            decision = proposal["decision"]
            if decision in ("accept", "unresolved"):
                history.append({"round": round_idx, "status": decision, "reason": proposal.get("reason", "")})
                final_status = decision if not accepted_operations else "accepted"
                break

            ops = proposal["operations"]
            if not ops:
                history.append({"round": round_idx, "status": "no_ops"})
                break

            # Execute in isolated temporary delta directory (NEVER mutate committed dir before verification!)
            tmp_parent = Path(tempfile.mkdtemp(prefix="gs_agent_refiner_delta_"))
            delta_dir = tmp_parent / "map_delta"
            try:
                shutil.copytree(committed_root, delta_dir)
                apply_operations_to_state_dir(delta_dir, ops)
                cand_score = self.evaluator_fn(delta_dir)

                improved = cand_score.target_metric < (current_score.target_metric - self.config.min_improvement)
                secondary_ok = True
                for mk, base_v in current_score.secondary_metrics.items():
                    cand_v = cand_score.secondary_metrics.get(mk, base_v)
                    if cand_v > base_v + self.config.max_secondary_regression:
                        secondary_ok = False
                        break

                if cand_score.mandatory_passed and improved and secondary_ok:
                    # Promote verified temp delta changes to committed directory
                    apply_operations_to_state_dir(committed_root, ops)
                    for op in ops:
                        applied_op_ids.add(op["op_id"])
                        accepted_operations.append(op)
                    prev_metric = current_score.target_metric
                    current_score = cand_score
                    current_input["input_version"] = f"{task_input['input_version']}_r{round_idx}"
                    history.append(
                        {
                            "round": round_idx,
                            "status": "accepted",
                            "prev_metric": prev_metric,
                            "new_metric": cand_score.target_metric,
                            "op_ids": [op["op_id"] for op in ops],
                        }
                    )
                    final_status = "accepted"
                else:
                    # Automatic rollback: discard temp delta and leave committed dir completely untouched!
                    rollback_reason = (
                        "mandatory_check_failed"
                        if not cand_score.mandatory_passed
                        else ("secondary_regression" if not secondary_ok else "no_improvement")
                    )
                    history.append(
                        {
                            "round": round_idx,
                            "status": "rolled_back",
                            "reason": rollback_reason,
                            "baseline_metric": current_score.target_metric,
                            "candidate_metric": cand_score.target_metric,
                        }
                    )
                    if not accepted_operations:
                        final_status = "rolled_back"
                    break
            finally:
                shutil.rmtree(tmp_parent, ignore_errors=True)

        result = AgentRefinementResult(
            schema_version=1,
            task_id=task_input["task_id"],
            initial_input_version=task_input["input_version"],
            backend_name=self.config.backend_name or self.backend.backend_type,
            final_status=final_status,
            baseline_metric=baseline_score.target_metric,
            final_metric=current_score.target_metric,
            model_calls=model_calls,
            accepted_operations=accepted_operations,
            history=history,
        )

        # Persist frozen decisions for zero-model deterministic replay
        mod_dir = committed_root / "editor" / "modifications"
        mod_dir.mkdir(parents=True, exist_ok=True)
        (mod_dir / "frozen_decisions.json").write_text(
            json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return result


def run_refinement_loop(
    committed_map_dir: str | Path,
    task_input: Dict[str, Any],
    *,
    proposer_fn: Optional[Callable[[Dict[str, Any], int], Dict[str, Any] | AgentProposal]] = None,
    proposer_backend: Optional[AgentProposerBackend] = None,
    evaluator_fn: Callable[[Path], EvaluationScore],
    max_rounds: int = 2,
    max_transient_retries: int = 1,
    min_improvement: float = 1e-4,
    max_secondary_regression: float = 0.0,
) -> Dict[str, Any]:
    """Closed-loop temp-delta refinement runner with strict L2-05 guardrail and auto-rollback."""
    if proposer_backend is None:
        if proposer_fn is None:
            raise ValueError("Either proposer_fn or proposer_backend must be provided")
        proposer_backend = CallableProposerBackend(proposer_fn)

    cfg = AgentRefinementConfig(
        max_rounds=max_rounds,
        max_transient_retries=max_transient_retries,
        min_improvement=min_improvement,
        max_secondary_regression=max_secondary_regression,
        backend_name=proposer_backend.backend_type,
    )
    refiner = AgentRefiner(backend=proposer_backend, evaluator_fn=evaluator_fn, config=cfg)
    return refiner.refine(committed_map_dir, task_input).to_dict()


def replay_frozen_decisions(
    target_map_dir: str | Path,
    frozen_decisions_path: str | Path,
    *,
    evaluator_fn: Optional[Callable[[Path], EvaluationScore]] = None,
) -> Dict[str, Any]:
    """Replay frozen accepted operations deterministically with ZERO model calls."""
    target_root = Path(target_map_dir).resolve()
    frozen = json.loads(Path(frozen_decisions_path).read_text(encoding="utf-8"))
    ops = frozen.get("accepted_operations", [])
    if ops:
        apply_operations_to_state_dir(target_root, ops)

    eval_result = None
    if evaluator_fn is not None:
        sc = evaluator_fn(target_root)
        eval_result = {
            "mandatory_passed": sc.mandatory_passed,
            "target_metric": sc.target_metric,
            "secondary_metrics": sc.secondary_metrics,
        }

    return {
        "status": "replayed",
        "model_calls": 0,
        "replayed_op_count": len(ops),
        "replayed_op_ids": [op["op_id"] for op in ops],
        "evaluation": eval_result,
    }


def validate_level3_handoff(l3_constraints: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate Level 3 real-world constraint handoff schemas (4 extension points)."""
    if not isinstance(l3_constraints, dict):
        return False, ["Level 3 handoff must be a JSON object"]
    errors: List[str] = []
    unknown_ext = set(l3_constraints.keys()) - set(LEVEL3_EXTENSION_SCHEMAS.keys())
    if unknown_ext:
        errors.append(f"Unknown Level 3 extension points: {sorted(unknown_ext)}")

    for ext_name, req_fields in LEVEL3_EXTENSION_SCHEMAS.items():
        if ext_name not in l3_constraints or l3_constraints[ext_name] is None:
            continue
        payload = l3_constraints[ext_name]
        if not isinstance(payload, dict):
            errors.append(f"Level 3 '{ext_name}' must be an object")
            continue
        for f in req_fields:
            if f not in payload:
                errors.append(f"Level 3 '{ext_name}' missing required field '{f}'")
        if ext_name == "spatial_registration":
            if payload.get("override_road_topology"):
                errors.append(
                    "Level 3 spatial_registration forbids directly overriding road topology from imagery"
                )
    return (len(errors) == 0), errors


def process_level3_constraints(
    l3_constraints: Optional[Dict[str, Any]],
    level2_state: Dict[str, Any],
) -> Dict[str, Any]:
    """Handle Level 3 real-world constraints with clean no-op pass-through when absent."""
    if not l3_constraints:
        return {
            "mode": "level2_passthrough",
            "reconstruction_invoked": False,
            "applied_extensions": [],
            "state": copy.deepcopy(level2_state),
        }

    ok, errs = validate_level3_handoff(l3_constraints)
    if not ok:
        raise ValueError("Invalid Level 3 constraint handoff: " + "; ".join(errs))

    present = sorted(k for k, v in l3_constraints.items() if v is not None)
    if not present:
        return {
            "mode": "level2_passthrough",
            "reconstruction_invoked": False,
            "applied_extensions": [],
            "state": copy.deepcopy(level2_state),
        }

    merged = copy.deepcopy(level2_state)
    merged["level3_constraints"] = copy.deepcopy(l3_constraints)
    return {
        "mode": "level3_constrained",
        "reconstruction_invoked": False,  # v1.0 schema handoff only
        "applied_extensions": present,
        "state": merged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="gs-sim AI Agent Refinement Guardrail CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-proposal", help="Validate a proposal JSON against L2-05 guardrail")
    p_val.add_argument("--input", required=True)
    p_val.add_argument("--proposal", required=True)

    sub.add_parser("emit-schema", help="Print the vendor-agnostic JSON Schema for AI agent proposals")

    p_rep = sub.add_parser("replay", help="Replay frozen decisions with zero model calls")
    p_rep.add_argument("--map-dir", required=True)
    p_rep.add_argument("--frozen", required=True)

    p_l3 = sub.add_parser("validate-level3", help="Validate Level 3 constraint handoff JSON")
    p_l3.add_argument("--constraints", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "validate-proposal":
        ti = json.loads(Path(args.input).read_text(encoding="utf-8"))
        pr = json.loads(Path(args.proposal).read_text(encoding="utf-8"))
        ok, errs = validate_refinement_proposal(pr, ti)
        print(json.dumps({"valid": ok, "violations": errs}, indent=2))
        return 0 if ok else 1

    if args.cmd == "emit-schema":
        print(json.dumps(get_proposal_json_schema(), indent=2))
        return 0

    if args.cmd == "replay":
        res = replay_frozen_decisions(args.map_dir, args.frozen)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "validate-level3":
        l3 = json.loads(Path(args.constraints).read_text(encoding="utf-8"))
        ok, errs = validate_level3_handoff(l3)
        print(json.dumps({"valid": ok, "errors": errs}, indent=2))
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
