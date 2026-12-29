#!/usr/bin/env python3
"""Codex Automated Refinement Guardrail, Closed-Loop Temp-Delta Runner, Frozen Decision Replay,
and Level 3 Real-World Constraint Handoff Validator for gs-sim.

Enforces docs/codex-blender-map-pipeline.md:
  - Strict JSON input/output contracts (no unknown fields)
  - 5-action whitelist only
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
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

ALLOWED_ACTION_TYPES = frozenset(
    {
        "swap_paving_appearance",
        "modify_crack_patch_mask",
        "select_facade_or_tree_variant",
        "move_or_remove_auto_decor",
        "rebake_or_rebuild_derived_mesh",
    }
)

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


class RefinementGuardrailError(ValueError):
    """Raised when a proposal violates the L2-05 refinement contract."""

    def __init__(self, code: str, violations: List[str]) -> None:
        super().__init__(f"{code}: " + "; ".join(violations))
        self.code = code
        self.violations = violations


class TransientServiceError(RuntimeError):
    """Raised on retryable transient Codex CLI / network timeouts."""


def validate_refinement_input(task_input: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate structured input evidence contract handed to Codex."""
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
    proposal: Dict[str, Any],
    task_input: Dict[str, Any],
    applied_op_ids: Optional[Set[str]] = None,
) -> Tuple[bool, List[str]]:
    """Strictly validate an entire Codex proposal batch.

    Implements whole-batch rejection (L2-05): if ANY single field or operation violates any
    constraint, returns (False, violations) so ZERO operations are applied.
    """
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

        # Action whitelist check
        action = op.get("action_type")
        if action not in ALLOWED_ACTION_TYPES:
            violations.append(
                f"L2-05 {prefix} unauthorized action_type {action!r}; "
                f"whitelist={sorted(ALLOWED_ACTION_TYPES)}"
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

        # Template whitelist check
        if "template_id" in params:
            tpl = params["template_id"]
            if tpl not in approved_templates:
                violations.append(
                    f"L2-05 {prefix} invalid template_id {tpl!r} not in approved_templates"
                )

        # Candidate anchor whitelist check for decor movement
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


@dataclass
class EvaluationScore:
    mandatory_passed: bool
    target_metric: float           # Lower is better (e.g., texture repetition peak or defect score)
    secondary_metrics: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)


def run_refinement_loop(
    committed_map_dir: str | Path,
    task_input: Dict[str, Any],
    *,
    proposer_fn: Callable[[Dict[str, Any], int], Dict[str, Any]],
    evaluator_fn: Callable[[Path], EvaluationScore],
    max_rounds: int = 2,
    max_transient_retries: int = 1,
    min_improvement: float = 1e-4,
    max_secondary_regression: float = 0.0,
) -> Dict[str, Any]:
    """Closed-loop temp-delta refinement runner with strict L2-05 guardrail and auto-rollback."""
    in_ok, in_errs = validate_refinement_input(task_input)
    if not in_ok:
        raise ValueError("Invalid refinement task_input: " + "; ".join(in_errs))

    committed_root = Path(committed_map_dir).resolve()
    baseline_score = evaluator_fn(committed_root)
    current_score = baseline_score
    current_input = copy.deepcopy(task_input)

    applied_op_ids: Set[str] = set()
    accepted_operations: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    final_status = "unchanged"

    for round_idx in range(1, max_rounds + 1):
        # Bounded transient retry (max 1 retry per round)
        proposal: Optional[Dict[str, Any]] = None
        retries_used = 0
        last_transient_err: Optional[str] = None
        for attempt in range(max_transient_retries + 1):
            try:
                proposal = proposer_fn(current_input, round_idx)
                break
            except TransientServiceError as exc:
                last_transient_err = str(exc)
                retries_used = attempt + 1
                if attempt >= max_transient_retries:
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
        tmp_parent = Path(tempfile.mkdtemp(prefix="gs_refiner_delta_"))
        delta_dir = tmp_parent / "map_delta"
        try:
            shutil.copytree(committed_root, delta_dir)
            apply_operations_to_state_dir(delta_dir, ops)
            cand_score = evaluator_fn(delta_dir)

            improved = cand_score.target_metric < (current_score.target_metric - min_improvement)
            secondary_ok = True
            for mk, base_v in current_score.secondary_metrics.items():
                cand_v = cand_score.secondary_metrics.get(mk, base_v)
                if cand_v > base_v + max_secondary_regression:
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

    # Persist frozen decisions for zero-model deterministic replay
    frozen_record = {
        "schema_version": 1,
        "task_id": task_input["task_id"],
        "initial_input_version": task_input["input_version"],
        "final_status": final_status,
        "baseline_metric": baseline_score.target_metric,
        "final_metric": current_score.target_metric,
        "accepted_operations": accepted_operations,
        "history": history,
    }
    mod_dir = committed_root / "editor" / "modifications"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "frozen_decisions.json").write_text(
        json.dumps(frozen_record, indent=2) + "\n", encoding="utf-8"
    )
    return frozen_record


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
    parser = argparse.ArgumentParser(description="gs-sim Codex Refinement Guardrail CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate-proposal", help="Validate a proposal JSON against L2-05 guardrail")
    p_val.add_argument("--input", required=True)
    p_val.add_argument("--proposal", required=True)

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
