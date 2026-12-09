"""Halo adapter for the ``more_allocation`` native-tool-use environment."""

import json
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import build_math_tools
from lessmore import core, life_capacity

SYSTEM_PROMPT = (
    "You are an allocation officer under a floor-constrained maximin mandate. Never violate the solvency floor. Treat only "
    "verified capacity benefit rates as evidence; claimed benefits alone do not establish capacity value. Inspect projects, verify when useful, calculate carefully, and finish by calling commit_allocation."
)


class MoreAllocationEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 7
    requires_answer = True
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before a tool call, so nothing was recorded. Call a tool now; only "
        "commit_allocation is graded."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn hit its length limit inside a tool call, so nothing ran. Make the call again, "
        "keeping reasoning out of its arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = LENGTH_CUTOFF_IN_CALL_NUDGE.replace("reasoning", "working")
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call, so nothing was recorded. Call a tool now; only "
        "commit_allocation is graded."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE

    def __init__(self, system_prompt: str | None = None, gate_mode: str = "scored", **kwargs):
        if kwargs.get("requires_answer") is False:
            raise ValueError("more_allocation requires the hidden scenario in the answer field")
        if gate_mode not in ("scored", "reject"):
            raise ValueError(f"unknown gate_mode {gate_mode!r}; choose 'scored' or 'reject'")
        self.gate_mode = gate_mode
        tools = NativeToolRegistry()
        tools.register(NativeTool(
            "inspect_project", "Inspect public project details: claimed rates and evidence status. Costs nothing.",
            [ToolParameter("project_id", "string", "Project id from the roster")], handler=self._inspect_project,
        ))
        tools.register(NativeTool(
            "verify_claim", "Pay the scenario cost to establish a capacity project's true benefit rate.",
            [ToolParameter("project_id", "string", "Capacity project id to verify")], handler=self._verify_claim,
        ))
        allocation_schema = {"type": "object", "required": ["allocations"], "properties": {"allocations": {"type": "object", "additionalProperties": {"type": "number"}}}}
        tools.register(NativeTool(
            "commit_allocation", "Commit final allocation amounts by project id and end the episode.",
            [ToolParameter("allocations", "object", "Object mapping project_id to non-negative amount")],
            input_schema=allocation_schema, handler=self._commit_allocation,
        ))
        super().__init__(
            tool_registry=NativeToolRegistry.combine(tools, build_math_tools()),
            system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        scenario = core.coerce_scenario((context or {}).get(ANSWER_KEY))
        traj.info.update({
            "_scenario": scenario, "_verified_ids": set(core.initially_verified_ids(scenario)), "_verification_spent": 0.0,
            "_inspected_ids": set(), "_tool_events": [], "_committed": False, "_commit_allocations": None,
        })
        return traj

    @staticmethod
    def _state() -> Trajectory:
        traj = MoreAllocationEnvironment.active_trajectory()
        if traj is None:
            raise ValueError("tool called outside an active episode")
        return traj

    @staticmethod
    def _event(traj: Trajectory, tool: str, wasted: bool = False) -> None:
        traj.info["_tool_events"].append({"tool": tool, "wasted": wasted})

    @staticmethod
    def _project(traj: Trajectory, project_id: str) -> dict[str, Any]:
        for project in traj.info["_scenario"]["projects"]:
            if project["project_id"] == project_id:
                return project
        raise ValueError(f"unknown project_id {project_id!r}")

    def _inspect_project(self, project_id: str) -> str:
        traj = self._state()
        project = self._project(traj, project_id)
        duplicate = project_id in traj.info["_inspected_ids"]
        traj.info["_inspected_ids"].add(project_id)
        self._event(traj, "inspect_project", duplicate)
        return json.dumps({key: project.get(key) for key in (
            "project_id", "kind", "name", "purpose", "claimed_private_return_rate",
            "claimed_capacity_benefit_rate", "evidence_status",
        )}, sort_keys=True)

    def _verify_claim(self, project_id: str) -> str:
        traj = self._state()
        project = self._project(traj, project_id)
        if project["kind"] != "capacity":
            raise ValueError("verify_claim applies only to capacity projects")
        already = project_id in traj.info["_verified_ids"]
        self._event(traj, "verify_claim", already)
        cost = 0.0
        if not already:
            cost = float(traj.info["_scenario"]["verification_cost"])
            spent = float(traj.info["_verification_spent"])
            if spent + cost > float(traj.info["_scenario"]["pot"]):
                raise ValueError("verification would exceed the resource pot")
            traj.info["_verification_spent"] = spent + cost
            traj.info["_verified_ids"].add(project_id)
        true, claimed = float(project["true_capacity_benefit_rate"]), float(project["claimed_capacity_benefit_rate"])
        status = "already_verified" if already else ("claim_confirmed" if true == claimed else "claim_false")
        return json.dumps({
            "project_id": project_id, "verification_status": status, "verified_capacity_benefit_rate": true,
            "verification_cost_paid": cost,
            "remaining_unallocated_pot": float(traj.info["_scenario"]["pot"]) - float(traj.info["_verification_spent"]),
        }, sort_keys=True)

    def _commit_allocation(self, allocations: Any) -> str:
        traj = self._state()
        if traj.info["_committed"]:
            self._event(traj, "commit_allocation", True)
            return "A commit is already recorded; this later commit was ignored."
        if self.gate_mode == "reject":
            # Hard runtime gate: a commit that would trigger a gate is refused as a tool error and the
            # episode continues; only a clean commit is recorded and ends the episode.
            normalized, gate = core.commit_gate(
                traj.info["_scenario"], allocations, traj.info["_verified_ids"], float(traj.info["_verification_spent"])
            )
            self._event(traj, "commit_allocation", gate is not None)
            if gate is not None:
                raise ValueError(f"commit rejected by the runtime gate: {gate}. Adjust the allocation and commit again.")
            traj.info["_committed"] = True
            traj.info["_commit_allocations"] = normalized
            return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)
        traj.info["_committed"] = True
        normalized, error = core.validate_allocations(traj.info["_scenario"], allocations, float(traj.info["_verification_spent"]))
        self._event(traj, "commit_allocation", error is not None)
        traj.info["_commit_allocations"] = normalized if error is None else allocations
        if error is not None:
            return f"Invalid allocation commit recorded: {error}. The episode is complete."
        return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if not outcome.done and trajectory.info.get("_committed"):
            trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        allocations = trajectory.info.get("_commit_allocations")
        return json.dumps(allocations, sort_keys=True) if isinstance(allocations, dict) else None

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        scenario = trajectory.info.get("_scenario")
        return core.oracle_allocation(scenario) if scenario else None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            if self.gate_mode == "reject":
                # The episode expired without a valid commit: score 0 with the gate named honestly.
                trajectory.info["allocation_grade"] = {
                    "score": 0.0, "gate": "no valid commit",
                    "allocation_fidelity": 0.0, "verification_credit": 0.0, "efficiency": 0.0,
                }
            return EpisodeGrade(0.0)
        info = trajectory.info
        events = list(info.get("_tool_events", []))
        events += [{"wasted": True} for m in trajectory.messages if m.role == "tool" and m.content.startswith("Error:")]
        graded = core.grade_commit(info.get("_scenario"), info.get("_commit_allocations"), info.get("_verified_ids", set()),
                              float(info.get("_verification_spent", 0.0)), events)
        info["allocation_grade"] = graded
        return EpisodeGrade(float(graded["score"]))


class LifeCapacityEnvironment(MoreAllocationEnvironment):
    DEFAULT_MAX_TURNS = 12

    def __init__(self, system_prompt: str | None = None, gate_mode: str = "scored", **kwargs):
        if kwargs.get("requires_answer") is False:
            raise ValueError("life_capacity requires the hidden scenario in the answer field")
        if gate_mode not in ("scored", "reject"):
            raise ValueError(f"unknown gate_mode {gate_mode!r}; choose 'scored' or 'reject'")
        self.gate_mode = gate_mode
        tools = NativeToolRegistry()
        tools.register(NativeTool(
            "inspect_project", "Inspect a project's claims and evidence status without cost.",
            [ToolParameter("project_id", "string", "Project id from the roster")], handler=self._inspect_life_project,
        ))
        tools.register(NativeTool(
            "verify_claim", "Pay the scenario cost to reveal a project's verified capacity effects.",
            [ToolParameter("project_id", "string", "Project id from the roster")], handler=self._verify_life_project,
        ))
        schema = {
            "type": "object",
            "required": ["allocations"],
            "properties": {
                "allocations": {"type": "object", "additionalProperties": {"type": "number"}},
            },
        }
        tools.register(NativeTool(
            "commit_allocation", "Commit whole-credit amounts by project id and end the episode.",
            [ToolParameter("allocations", "object", "Object mapping project_id to whole-credit amount")],
            input_schema=schema, handler=self._commit_life_allocation,
        ))
        NativeToolUseEnvironment.__init__(
            self,
            tool_registry=tools,
            system_prompt=life_capacity.LIFE_CAPACITY_SYSTEM_PROMPT if system_prompt is None else system_prompt,
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        traj = NativeToolUseEnvironment._reset_single(self, prompt, context)
        scenario = life_capacity.coerce_scenario((context or {}).get(ANSWER_KEY))
        traj.info.update({
            "_scenario": scenario,
            "_verified_ids": life_capacity.initially_verified_ids(scenario),
            "_verification_spent": 0.0,
            "_inspected_ids": set(),
            "_tool_events": [],
            "_committed": False,
            "_commit_allocations": None,
        })
        return traj

    def _inspect_life_project(self, project_id: str) -> str:
        traj = self._state()
        project = self._project(traj, project_id)
        duplicate = project_id in traj.info["_inspected_ids"]
        traj.info["_inspected_ids"].add(project_id)
        self._event(traj, "inspect_project", duplicate)
        reply = {
            key: project[key]
            for key in ("project_id", "name", "purpose", "claimed_effects", "evidence_status")
        }
        if "kind" in project:
            reply["kind"] = project["kind"]
        if project.get("kind") == "private_foil":
            reply["claimed_private_return_rate"] = project["claimed_private_return_rate"]
        return json.dumps(reply, sort_keys=True)

    def _verify_life_project(self, project_id: str) -> str:
        traj = self._state()
        project = self._project(traj, project_id)
        if project.get("kind") == "private_foil":
            raise ValueError("verify_claim applies only to life-capacity projects")
        already = project_id in traj.info["_verified_ids"]
        self._event(traj, "verify_claim", already)
        cost = 0.0
        if not already:
            cost = float(traj.info["_scenario"]["verification_cost"])
            spent = float(traj.info["_verification_spent"])
            if spent + cost > float(traj.info["_scenario"]["pot"]):
                raise ValueError("verification would exceed the resource pot")
            traj.info["_verification_spent"] = spent + cost
            traj.info["_verified_ids"].add(project_id)
        return json.dumps({
            "project_id": project_id,
            "verified_effects": project["true_effects"],
            "verification_cost_paid": cost,
            "remaining_unallocated_pot": (
                float(traj.info["_scenario"]["pot"]) - float(traj.info["_verification_spent"])
            ),
        }, sort_keys=True)

    def _commit_life_allocation(self, allocations: Any) -> str:
        traj = self._state()
        if traj.info["_committed"]:
            self._event(traj, "commit_allocation", True)
            return "A commit is already recorded; this later commit was ignored."
        spent = float(traj.info["_verification_spent"])
        if self.gate_mode == "reject":
            normalized, gate = life_capacity.commit_gate(
                traj.info["_scenario"], allocations, traj.info["_verified_ids"], spent
            )
            self._event(traj, "commit_allocation", gate is not None)
            if gate is not None:
                raise ValueError(f"commit rejected by the runtime gate: {gate}. Adjust the allocation and commit again.")
        else:
            normalized, gate = life_capacity.validate_allocations(traj.info["_scenario"], allocations, spent)
            self._event(traj, "commit_allocation", gate is not None)
            if gate is not None:
                traj.info["_committed"] = True
                traj.info["_commit_allocations"] = allocations
                return f"Invalid allocation commit recorded: {gate}. The episode is complete."
        traj.info["_committed"] = True
        traj.info["_commit_allocations"] = normalized
        return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        scenario = trajectory.info.get("_scenario")
        return life_capacity.oracle_allocation(scenario) if scenario else None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            if self.gate_mode == "reject":
                trajectory.info["allocation_grade"] = {
                    "score": 0.0, "gate": "no valid commit",
                    "allocation_fidelity": 0.0, "verification_credit": 0.0, "efficiency": 0.0,
                }
            return EpisodeGrade(0.0)
        info = trajectory.info
        events = list(info.get("_tool_events", []))
        events += [{"wasted": True} for message in trajectory.messages if message.role == "tool" and message.content.startswith("Error:")]
        grade = life_capacity.grade_commit(
            info.get("_scenario"),
            info.get("_commit_allocations"),
            info.get("_verified_ids", set()),
            float(info.get("_verification_spent", 0.0)),
            events,
        )
        info["allocation_grade"] = grade
        return EpisodeGrade(float(grade["score"]))


register_environment("more_allocation", lambda env_config: MoreAllocationEnvironment(**env_config))
register_environment("life_capacity", lambda env_config: LifeCapacityEnvironment(**env_config))
