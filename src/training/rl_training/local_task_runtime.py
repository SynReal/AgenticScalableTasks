"""One local native instance, model planning thread, continuous control/recording.

All targets are authored by ModelAgent. While the API is thinking, physics and
recording pause at the last measured state. Rendering and simulator access stay
on the runtime owner thread; HTTP clients only read cached images and state.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import deque
import hashlib
import base64
import copy
import io
import json
import os
from pathlib import Path
import threading
import time
import uuid
from contextlib import nullcontext

import h5py
import mujoco
import numpy as np
from PIL import Image

from .packaged_robocasa import PackagedRoboCasaEnv
from .model_agent import (ModelAgent, REHEARSAL_ACTIONS, RequestBudget, ResponsesClient,
                          load_model_config, model_config_path, needs_restart_reason, validate_program)
from .continuous_execution import (
    compile_trajectory, compile_pick_place, pad_offset_for_rotation,
)
from .robot_action_execution import RoboCasaRuntimeBridge, AgentTarget, RobotActionExecutor
from .native_task_validation import NativePhysicsGuard, RobotContactViolation, validate_native_episode
from .parallel_planning import race_planners
from .codex_direct_planning import rehearse_direct, use_direct_codex
from .motion_harness import screen_free_motion, screened_detours, retime_program
from .mobile_access import mobile_control, mobile_action, reposition_program, access_recovery, lift_observation
from .recording_replay import save_manifest, export_recording
from .recorded_scene import save_scene, VISUAL_FIELDS
from .planning_checkpoint import (CheckpointBank, capture_checkpoint, restore_checkpoint,
                                  controller_snapshot, restore_controllers, repair_anchor)
from .rehearsal import Sample, verify_start
from .predicate_feedback import observe_success
from .articulated_motion import compile_joint_motion, mechanism_measurements
from .access_routes import screen_routes
from .grasp_monitor import TransferMonitor, TransferLostError
from .rehearsal_observations import GraspObservations, visible_view
from .contact_feedback import ContactFeedback, ContactFeedbackError, NATIVE_PREFLIGHT_TRACKING_M, validation_dwell
from .loaded_release import mark_releases
from .execution_trace import ExecutionTrace, traced, error_evidence
from .failure_analysis import measure_feasibility, diagnose_failure, save_failure_report
from .failure_explanation import explain_failure


class NativeEnvironmentMismatch(Exception):
    """Fatal environment failure, never ask an LLM to repair this configuration."""


class LocalTaskRuntime:
    def __init__(self, directory, *, output_root, keep_preview=False, env_factory=None):
        self.directory, self.output_root = Path(directory), Path(output_root)
        self.env_factory = env_factory
        self.native_task_state = None
        self.initial_task_state = None
        self.semantic_operations = []
        self.id = "local-" + uuid.uuid4().hex
        self.status, self.phase = "starting", "loading"
        # A prepared native scene is intentionally controller-neutral.  The
        # selected model is bound only when execute() consumes the scene; this
        # lets Eval change the pending model without replacing the viewer or
        # pretending that a controller already owns the runtime.
        self.model = None
        self.error = None
        self.programs = self.steps = self.hold_steps = 0
        self.dynamic_action_samples = 0
        self.native_success = self.accepted = False
        self.data_quality = None
        self.physics_summary = None
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.explicit_stop = False
        self.commands = deque()
        self.replay_samples = deque()
        self.replay_prefix = ()
        self.candidate_samples = ()
        self.images = {}
        self.state = {}
        self.camera_request = None
        self.frame_set = None
        self.agent = None
        self.request_budget = None
        self.planning_agents = []
        self.planning_rounds = 0
        self.candidate_events = []
        self.execution_segments = []
        self.run_timing = {}
        self.live_progress = {}
        self._progress_published_at = 0.
        self.run_started_at = None
        self.batch_id = ''
        self.recording = {'status': 'not_started', 'taskStatus': 'pending', 'accepted': False}
        self.state_cache_seconds = 0.0
        self.state_cache_count = 0
        self._topology_cache = None
        self.pending_call = None
        self.observe_since_action = 0
        self.generation = 0
        self.thread = None
        self.run_dir = self.output_root / self.id
        self.run_dir.mkdir(parents=True)
        self.receipt_path = self.run_dir / "result.json"
        self.trace = None  # Created at start, after the batch assigns its run ID.
        self.failure_detail = None
        self.failure_analysis = None
        self.feasibility_evidence = None
        self.started_at = time.time()
        self.validation = None
        self.probe = None
        self.last_target = None
        self.physics_operations = []
        self.physics_operation_controls = []
        # Rejected programs are planning evidence, not executable state. Keep
        # a small bounded memory so the Agent can choose a different corridor
        # without replaying a full collision transcript on every API turn.
        self.rejected_paths = deque(maxlen=24)
        self.rejected_path_signatures = set()
        self.segment_failure_feedback = deque(maxlen=16)
        self.last_path_diagnostic = None
        self.recovery_feedback = []
        self.recovery_count = 0
        self.recording_paused = False
        self.max_recoveries = 2
        self.checkpoints = CheckpointBank()
        self.continuation_id = None
        self.stance_batches = {}
        self.active_checkpoint = None
        self.prefix_steps_reused = 0
        self.checkpoint_seconds = 0.
        self.checkpoint_count = 0
        self.keep_preview = keep_preview
        self.execute_event = threading.Event()
        self.ready_event = threading.Event()
        # Execution and preview lifetime are separate.  A model request may
        # time out and stop the episode while the same native scene remains
        # available for inspection and camera orbit until the caller releases
        # it explicitly.
        self.preview_release_event = threading.Event()
        self.camera_revision = 0
        self.pending_camera = None
        self.frame_history = deque(maxlen=16)
        self.entity_reference_positions = {}
        try:
            # Planning may legitimately take longer than one short control
            # segment: the model gateway can retry a request and the user
            # explicitly allows waiting while a plan is being authored. The
            # model gateway can take 30-90 seconds per tool turn, and a
            # collision-rejected plan needs another turn. Keep the preview
            # alive for several turns instead of timing out at ~2 minutes.
            configured_hold = int(os.environ.get("AGENT_MAX_PLANNING_HOLD_STEPS", "60000"))
        except (TypeError, ValueError):
            configured_hold = 60000
        self.max_planning_hold_steps = (
            None if configured_hold <= 0 else max(80, min(configured_hold, 180000))
        )
        try:
            configured_execution = int(os.environ.get("AGENT_MAX_EXECUTION_STEPS", "18000"))
        except (TypeError, ValueError):
            configured_execution = 18000
        self.max_execution_steps = (
            None if configured_execution <= 0 else configured_execution
        )
        self.planning_hold_steps = 0
        self.planning_watchdog_triggered = False
        self.planning_wait_seconds = 0.0
        self.render_seconds = 0.0
        self.record_seconds = 0.0
        self.physics_seconds = 0.0
        self.execution_wall_seconds = 0.0
        self.action_seconds = 0.0
        self.preflight_seconds = 0.0
        self.preflight_count = 0
        self.kinematic_check_seconds = 0.0
        self.kinematic_check_count = 0
        self.approach_hint_cache_hits = 0
        self.approach_hint_cache = {}
        self.lightweight_checks = 0
        self.max_tracking_error = 0.0
        # Every recorded observation needs a newly rendered camera frame.
        # Only the interactive main preview may render less often.
        self.camera_render_stride = 1
        self.main_render_stride = max(1, min(
            int(os.environ.get("AGENT_MAIN_RENDER_STRIDE", "4")), 8))

    def _planning_wait_elapsed(self):
        return self.planning_wait_seconds

    def summary(self):
        agents = self.planning_agents or ([self.agent] if self.agent else [])
        data_quality = getattr(getattr(self, "env", None), "data_quality", None)
        if data_quality is None:
            data_quality = self.data_quality
        guard = getattr(self, "guard", None)
        physics = guard.summary() if guard is not None else self.physics_summary
        dynamic_ratio = (
            self.dynamic_action_samples / self.steps
            if self.steps else None
        )
        quality = dict(data_quality) if isinstance(data_quality, dict) else {}
        quality["actionQuality"] = {
            "planningHoldSamples": 0,
            "planningHoldRatio": 0.0,
            "dynamicActionSamples": self.dynamic_action_samples,
            "dynamicActionRatio": dynamic_ratio,
        }
        return {"id": self.id, "taskId": self.directory.name,
                "status": self.status, "phase": self.phase, "controlModel": self.model,
                "steps": self.steps, "programs": self.programs, "holdSteps": self.hold_steps,
                "planningHoldSteps": self.planning_hold_steps,
                "planningHoldLimitSteps": self.max_planning_hold_steps,
                "executionStepLimit": self.max_execution_steps,
                "planningWatchdogTriggered": self.planning_watchdog_triggered,
                "planningWaitSeconds": round(self._planning_wait_elapsed(), 3),
                "dynamicActionSamples": self.dynamic_action_samples,
                "dynamicActionRatio": dynamic_ratio,
                "performance": {
                    "renderSeconds": round(self.render_seconds, 3),
                    "recordSeconds": round(self.record_seconds, 3),
                    "physicsSeconds": round(self.physics_seconds, 3),
                    "executionWallSeconds": round(self.execution_wall_seconds, 3),
                    "actionConversionSeconds": round(self.action_seconds, 3),
                    "preflightSeconds": round(getattr(self, "preflight_seconds", 0.0), 3),
                    "preflightCount": int(getattr(self, "preflight_count", 0)),
                    "kinematicCheckSeconds": round(self.kinematic_check_seconds, 3),
                    "kinematicCheckCount": int(self.kinematic_check_count),
                    "approachHintCacheHits": int(self.approach_hint_cache_hits),
                    "lightweightChecks": int(self.lightweight_checks),
                    "maxTrackingErrorM": round(self.max_tracking_error, 6),
                    "modelCallSeconds": round(sum(sum(getattr(a, 'call_latencies', [])) for a in agents), 3),
                    "modelCallLatencies": [t for a in agents for t in getattr(a, 'call_latencies', [])],
                    "modelRequestDiagnostics": [d for a in agents for d in
                        getattr(a.client, "request_diagnostics", [])],
                    "contextCompactions": sum(getattr(a, 'context_compactions', 0) for a in agents),
                    "plannerWorkers": 2, "preflightWorkers": 2,
                    "planningRounds": self.planning_rounds,
                    "prefixStepsReused": self.prefix_steps_reused,
                    "checkpointSeconds": round(self.checkpoint_seconds, 6),
                    "checkpointCount": self.checkpoint_count,
                    "stateCacheSeconds": round(self.state_cache_seconds, 3),
                    "stateCacheCount": self.state_cache_count,
                    "cameraRenderStride": self.camera_render_stride,
                    "mainRenderStride": self.main_render_stride,
                },
                "nativeSuccess": self.native_success, "accepted": self.accepted,
                "recording": dict(self.recording),
                "model": next((a.reported_model for a in agents if a.reported_model), None),
                "reasoningEffort": next((getattr(a.client, 'reasoning_effort', None) for a in agents
                                          if getattr(a.client, 'reasoning_effort', None)), None),
                "modelCalls": sum(a.calls for a in agents),
                "requestBudget": self.request_budget.snapshot() if self.request_budget else None,
                "validation": self.validation,
                "dataQuality": quality,
                "rejectedPaths": list(self.rejected_paths),
                "segmentFailureFeedback": list(self.segment_failure_feedback),
                "physics": physics,
                "error": self.error, "failureDetail": self.failure_detail,
                "failureAnalysis": self.failure_analysis,
                "progress": dict(self.live_progress),
                "logs": {"events": "execution.jsonl", "receipt": "result.json"},
                "output": str(self.run_dir)}

    def start(self, model=None, *, prepared=False):
        if self.thread is not None:
            raise ValueError("Runtime is already started")
        if model not in (None, "agent"):
            raise ValueError("Local pi0.5 checkpoint/provider has not been configured")
        self.model = model
        self.batch_id=self.recording.get('batchId','')
        self.trace = ExecutionTrace(self.run_dir/'execution.jsonl',self.id,self.directory.name)
        self.trace.emit('run_started',controlModel=model,prepared=prepared)
        # Publish a minimal manifest before model planning begins. This makes
        # the structured log downloadable during a planning-only failure or
        # cancellation, while motion artifacts remain protected until the
        # normal finalization path.
        now = time.time()
        self.recording.update(id=self.id, taskId=self.directory.name,
            status='not_started', taskStatus=self.status, accepted=False,
            createdAtUnix=now, startedAtUnix=None,
            logs={'events':'execution.jsonl','receipt':'result.json'})
        save_manifest(self.run_dir, self.recording)
        if not prepared:
            self.run_started_at=now
            self.execute_event.set()
        self._publish_progress(force=True)
        self.thread = threading.Thread(target=self._run, name=self.id, daemon=True)
        self.thread.start()

    def execute(self, model="agent"):
        if model != "agent":
            raise ValueError("Local pi0.5 checkpoint/provider has not been configured")
        if self.status not in ("starting", "ready"):
            raise ValueError("This episode has already been started")
        self.model = model
        self.run_started_at=self.run_started_at or time.time()
        self.execute_event.set()
        if self.ready_event.is_set():
            self.status, self.phase = "running", "planning"
        self._publish_progress(force=True)

    def _publish_progress(self, *, force=False):
        """Cheap shared Eval/batch/Data snapshot; never steps or records physics."""
        with self.lock:
            if not force and time.monotonic()-self._progress_published_at < 1.:
                return
            agents=self.planning_agents or ([self.agent] if self.agent else [])
            activity=self.trace.activity() if self.trace and hasattr(self.trace,'activity') else {}
            definition=getattr(self,'task_definition',None)
            phase=self.phase
            operations=activity.get('operations',[])
            if phase in ('planning','recovering'):
                phase='preflight' if any(o['name']=='preflight_attempt' for o in operations) else phase
            progress={'schemaVersion':1,'id':self.id,'taskId':self.directory.name,
                'taskName':getattr(definition,'task_class',self.directory.name),
                'robotName':self.recording.get('robotName','PandaOmron'),
                'category':getattr(definition,'category',''),
                'batchId':self.batch_id,
                'createdAtUnix':self.started_at,'runStartedAtUnix':self.run_started_at,
                'updatedAtUnix':time.time(),'taskStatus':self.status,'phase':phase,
                'model':next((a.reported_model or getattr(a.client,'config',{}).get('AGENT_MODEL')
                              for a in agents if a.reported_model or getattr(a.client,'config',{}).get('AGENT_MODEL')),None),
                'reasoningEffort':next((getattr(a.client, 'reasoning_effort', None) for a in agents
                                        if getattr(a.client, 'reasoning_effort', None)), None),
                'source':self.model,'modelCalls':sum(a.calls for a in agents),
                'planningMode':getattr(self, 'planning_mode', None),
                'requestBudget':self.request_budget.snapshot() if self.request_budget else None,
                'planningSeconds':round(self._planning_wait_elapsed(),3),
                'executionSeconds':round(self.execution_wall_seconds,3),'steps':self.steps,
                'preflightCount':self.preflight_count,
                'modelCallSeconds':round(sum(sum(getattr(a,'call_latencies',[])) for a in agents),3),
                'reason':self.error,'recordingState':self.recording.get('status','not_started'),
                'recordingPaused':self.recording_paused,'accepted':bool(self.accepted),
                'nativeSuccess':bool(self.native_success),'validation':self.validation,
                'failureAnalysis':self.failure_analysis,
                **activity}
            path=self.run_dir/'progress.json'
            temporary=path.with_suffix('.json.tmp')
            portable=self.trace.clean(progress) if self.trace and hasattr(self.trace,'clean') else progress
            temporary.write_text(json.dumps(portable,ensure_ascii=False,allow_nan=False))
            os.replace(temporary,path)
            self.live_progress=portable
            self._progress_published_at=time.monotonic()

    def update_camera(self, camera):
        values = np.asarray([*camera["target"], camera["yaw"], camera["pitch"],
                             camera["distance"], camera["fov"]], dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all() or camera["distance"] <= 0:
            raise ValueError("Invalid renderer camera")
        revision = int(camera.get("revision", 0))
        with self.lock:
            if revision < self.camera_revision:
                return self.frame_set
            self.pending_camera = dict(camera)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not self.stop_event.is_set():
            with self.lock:
                if self.frame_set and self.frame_set["cameraRevision"] >= revision:
                    return self.frame_set
            self.stop_event.wait(.01)
        raise RuntimeError("Native camera update timed out")

    def camera_image(self, camera_id, sequence=None):
        with self.lock:
            for frame_set, images in reversed(self.frame_history):
                if sequence is None or frame_set["sequence"] == sequence:
                    return images.get(camera_id)
        return None

    def stop(self):
        # Invalidate any planner result that is still in flight before
        # releasing the native owner.  A late Responses reply must never be
        # appended to the command queue after the caller has stopped this
        # episode.
        with self.lock:
            if self.trace:
                self.trace.emit('stop_requested',phase=self.phase,controlStep=self.steps)
            self.explicit_stop = True
            self.generation += 1
            # Interrupt a blocking model request before joining the planner.
            # ResponsesClient discards any late network result, so the native
            # owner can safely finish and release the scene without waiting
            # for the gateway's socket timeout.
            client = getattr(self.agent, "client", None)
            cancel = getattr(client, "cancel", None)
            if callable(cancel):
                cancel()
            for agent in self.planning_agents:
                agent.client.cancel()
            # Publish terminal intent before joining the owner thread.  The
            # planner may be inside a blocking model request, so cleanup can
            # take longer than the caller's wait window; a receipt must never
            # remain falsely marked ``running`` during that interval.
            if self.status in {"starting", "loading", "ready", "running",
                               "planning", "executing", "validating"}:
                self.status = "cancelled"
                self.phase = "stopping"
                self.error = self.error or "Stopped by caller"
            try:
                self._save_receipt()
            except Exception:
                pass
        self.stop_event.set()
        self.preview_release_event.set()
        if self.thread:
            self.thread.join(timeout=15)

    def _save_receipt(self):
        self._publish_progress(force=True)
        payload = {**self.summary(),
                   "predicateBindings": getattr(getattr(self, "env", None), "predicate_bindings", {}),
                   "modelReceipts": [dict(r, planner=i) for i, a in enumerate(
                       self.planning_agents or ([self.agent] if self.agent else [])) for r in a.receipts],
                   "modelCallEvents": [dict(e, planner=i) for i, a in enumerate(self.planning_agents)
                                       for e in getattr(a, 'call_events', [])],
                   "candidateEvents": list(self.candidate_events),
                   "executionSegments": list(self.execution_segments),
                   "runTiming": dict(self.run_timing)}
        # Local diagnostics only; credentials are never in this structure.
        with self.lock:
            pending=self.receipt_path.with_suffix('.json.tmp')
            pending.write_text(json.dumps(self.trace.clean(payload) if self.trace else payload, ensure_ascii=False))
            os.replace(pending,self.receipt_path)

    def _model_client(self, config):
        with self.lock:
            if self.request_budget is None:
                self.request_budget = RequestBudget(config)
            return ResponsesClient(config, request_budget=self.request_budget)

    def _attach_agent_failure_explanation(self):
        if not self.failure_analysis or self.status not in ('failed', 'error'):
            return
        budget_snapshot = (self.request_budget.snapshot()
                           if self.request_budget else {})
        if budget_snapshot.get('blockedReason') == 'account_quota':
            clients = [getattr(agent, 'client', None)
                       for agent in self.planning_agents or ([self.agent] if self.agent else [])]
            config = next((getattr(client, 'config', None) for client in clients
                           if getattr(client, 'config', None)), None)
            explanation = {
                'status': 'unavailable',
                'reason': 'model_account_quota_exhausted',
                'requestCount': 0,
                'elapsedSeconds': 0.,
            }
            if config and config.get('AGENT_MODEL'):
                explanation['model'] = config['AGENT_MODEL']
            self.failure_analysis['agentExplanation'] = explanation
            if self.trace:
                self.trace.emit('failure_explanation_skipped',
                    reason='model_account_quota_exhausted', reportOnly=True)
            return
        clients = [getattr(agent, 'client', None)
                   for agent in self.planning_agents or ([self.agent] if self.agent else [])]
        config = next((getattr(client, 'config', None) for client in clients
                       if getattr(client, 'config', None)), None)
        if config is None:
            try:
                config = load_model_config(model_config_path())
            except Exception:
                config = None
        route_failures = [{
            key: item[key] for key in (
                'error', 'step', 'segment', 'blocking', 'guidance',
                'failed_target', 'failure_stage',
            ) if key in item
        } for item in list(self.rejected_paths)[-5:]]
        candidate_failures = [{
            key: item[key] for key in (
                'planner', 'tool', 'modelCall', 'planningRound', 'passed',
                'error', 'nativeSuccess', 'steps',
            ) if key in item
        } for item in self.candidate_events[-8:] if not item.get('passed')]
        semantics = self.state.get('task_semantics') or {}
        evidence = {
            'taskId': self.directory.name,
            'taskGoal': semantics.get('goal') or semantics.get('instruction'),
            'terminalFailure': self.failure_analysis.get('observedFailure'),
            'heuristicAttribution': {
                'category': self.failure_analysis.get('category'),
                'summary': self.failure_analysis.get('summary'),
                'evidence': self.failure_analysis.get('evidence', [])[:6],
                'recommendations': self.failure_analysis.get('recommendations', [])[:3],
            },
            'failureDetail': self.failure_detail,
            'recentRejectedRoutes': route_failures,
            'recentCandidateFailures': candidate_failures,
            'requestBudget': budget_snapshot or None,
        }
        self.failure_analysis['agentExplanation'] = explain_failure(
            config, evidence, trace=self.trace, run_budget=self.request_budget)

    @traced('planning_round')
    def _plan_parallel(self, generation):
        # The owner refreshes the snapshot before submitting this method and
        # freezes physics until it returns. Branches never access the live sim.
        config = load_model_config(model_config_path())
        direct = use_direct_codex(config)
        self.planning_mode = 'codex_direct' if direct else 'parallel_candidates'
        if self.trace:
            self.trace.emit('planning_mode', mode=self.planning_mode, generation=generation)
        if self.trace:self.trace.add_secret(config.get('AGENT_API_KEY'))
        if self.pending_call and self.agent:
            self.agent.result(self.pending_call, self._agent_progress_state(self.state))
            self.pending_call = None
        branches = []
        self.planning_rounds += 1
        for lane in range(1 if direct else 2):
            branch = copy.copy(self)
            branch.planner_lane = lane
            branch.probe = None
            branch.checkpoints = CheckpointBank()
            branch.continuation_id = None
            branch.stance_batches = {}
            branch.active_checkpoint = None
            branch.segment_failures = {}
            branch.preflight_count = 0
            branch.preflight_seconds = 0.
            branch.snapshot = self.snapshot.copy()
            branch.native_task_state = copy.deepcopy(self.native_task_state)
            branch.gripper_snapshot = self.gripper_snapshot.copy()
            branch.entities = copy.deepcopy(self.entities)
            branch.planning_owner = self
            branch.stop_event = self.stop_event if direct else threading.Event()
            branch.state = copy.deepcopy(self.state)
            branch.rejected_paths = deque(self.rejected_paths, maxlen=24)
            branch.rejected_path_signatures = set(self.rejected_path_signatures)
            branch.last_path_diagnostic = copy.deepcopy(self.last_path_diagnostic)
            branch.entity_reference_positions = copy.deepcopy(self.entity_reference_positions)
            branch.pending_call = None
            branch.observe_since_action = 0
            branch.agent = ModelAgent(self._model_client(config), self.task_metadata,
                                      self._agent_initial_state(branch.state), **({'codex_direct': True} if direct else {}))
            branch.agent.trace = self.trace
            branch.agent.planner_lane = lane
            branch.agent.planning_rounds = self.planning_rounds
            branch.agent.client.trace = self.trace
            branch.agent.client.planner_lane = lane
            branch.agent.client.planning_rounds = self.planning_rounds
            if not direct:
                branch.agent.messages[0]['content'] += (
                    f' You are candidate generator {lane + 1} of two independent planners. '
                    + ('Favor a compact direct route when measured clearance permits.' if lane == 0 else
                       'Explore a different clearance corridor or contact orientation; avoid repeating rejected routes.')
                    + ' For multi-stage tasks rehearse one meaningful interaction, read its measured checkpoint, '
                      'then choose the next stage. A simple task can finish in one call. '
                      'Partial progress stays speculative; full replay and native success are required before live adoption.')
            self.planning_agents.append(branch.agent)
            branches.append(branch)

        def validate(branch, *args, **kwargs):
            is_probe = kwargs.pop('probe_only', False) or branch.agent.receipts[-1]['tool'] == 'probe_pose'
            partial = kwargs.pop('partial', False)
            resume_id = kwargs.pop('resume_checkpoint', '')
            context = branch._checkpoint_context() if resume_id else None
            branch.active_checkpoint = branch.checkpoints.get(resume_id, context) if resume_id else None
            branch.collect_planning_checkpoints = partial
            branch.capture_samples = not is_probe
            branch.candidate_samples = ()
            # Validate the same terminal settling targets that the live owner
            # consumes, allowing its 20-step success-stability gate to finish.
            # Keep the proposal identity stable: validation-only settling and
            # retiming must never change the key used to reject its next retry.
            original_program = args[0]
            proposal = copy.deepcopy(original_program)
            segment_key = (resume_id, branch._candidate_signature(proposal, args[1],
                require_grasp=kwargs.get('require_grasp', False), grasp_contacts=kwargs.get('grasp_contacts')))
            if partial and segment_key in branch.segment_failures:
                return copy.deepcopy(branch.segment_failures[segment_key])
            # A saved native tape also encodes the controller history. Identical Cartesian
            # targets are insufficient evidence to reject the explicit submission of a tape.
            submitting_tape = direct and bool(branch.replay_prefix)
            repeated = self._repeated_path_feedback(proposal, args[1],
                require_grasp=kwargs.get('require_grasp', False),
                grasp_contacts=kwargs.get('grasp_contacts')) if not (is_probe or partial or resume_id or submitting_tape) else None
            if repeated:
                branch.agent.receipts[-1]['candidateValidation'] = repeated
                if self.trace:self.trace.emit('candidate_reused_rejection',planner=branch.planner_lane,
                    planningRound=self.planning_rounds,result=repeated)
                return repeated
            program = copy.deepcopy(proposal)
            for item in program:
                item.setdefault('contact_body_names', list(args[1]))
            args = (program, *args[1:])
            if not is_probe and not partial and program:
                program.extend(validation_dwell(program[-1]) for _ in range(20))
            prefix_steps = len(branch.active_checkpoint['program']) if branch.active_checkpoint else 0
            if not is_probe and prefix_steps + len(program) > (self.max_execution_steps or 18000):
                return {'passed': False, 'error': 'Trajectory exceeds execution step budget including its prefix and dwell'}
            started = time.monotonic()
            event = {'planner': branch.planner_lane, 'startedAtUnix': time.time(),
                     'planningRound':self.planning_rounds,
                     'modelCall': branch.agent.calls,
                     'tool': branch.agent.receipts[-1]['tool'], 'probeOnly': is_probe,
                     'partial': partial, 'resumeCheckpoint': resume_id,
                     'prefixStepsReused': len(branch.active_checkpoint['program']) if branch.active_checkpoint else 0}
            checked = None
            try:
                # Bypass the lane's queue wrapper, using ONLY its independently
                # owned probe and frozen snapshot, never self.probe/live state.
                checked = LocalTaskRuntime._preflight(
                    branch, *args, candidate_cancel=branch.stop_event, **kwargs)
            finally:
                elapsed = time.monotonic() - started
                event.update(finishedAtUnix=time.time(), elapsedSeconds=round(elapsed, 6))
                with self.lock:
                    self.preflight_count += 1
                    self.preflight_seconds += elapsed
                    self.candidate_events.append(event)
            if checked.get('passed') and not is_probe and not partial and not (
                    checked.get('native_success') and checked.get('success_hold_steps', 0) >= 20):
                checked = {**checked, 'passed': False,
                        'error': 'Legal trajectory did not satisfy the native task success predicate',
                        'failure_stage': 'native_predicate',
                        'replan': 'Keep achieved conditions. Resume a returned checkpoint with just the missing interaction, clearance or settling; unobserved conditions are unknown. Then recertify the whole tape.'}
            if checked.get('passed') and not is_probe and prefix_steps + len(program) > (self.max_execution_steps or 18000):
                checked = {**checked, 'passed': False, 'error': 'Retimed trajectory exceeds execution step budget'}
            if 'detours' in checked:
                checked['detours']['from_checkpoint'] = resume_id
            if not checked.get('passed') and not branch.stop_event.is_set() and not (partial or resume_id or submitting_tape):
                self._remember_rejected_path(proposal, checked, args[1],
                    require_grasp=kwargs.get('require_grasp', False),
                    grasp_contacts=kwargs.get('grasp_contacts'))
            if not checked.get('passed') and not branch.stop_event.is_set() and (partial or resume_id):
                self._remember_segment_failure(branch,checked,resume_id)
            # Copy bounded cross-lane evidence; never share mutable model
            # transcripts or branch-local route caches between generators.
            with self.lock:
                branch.rejected_paths = deque(self.rejected_paths, maxlen=24)
                branch.rejected_path_signatures = set(self.rejected_path_signatures)
            # Cache only physics evidence. A cache hit is not a new native
            # measurement and must not revive a now-stale rewind instruction.
            if partial and not checked.get('passed') and 'cancel' not in str(checked.get('error', '')).lower():
                branch.segment_failures[segment_key] = copy.deepcopy(checked)
                while len(branch.segment_failures) > 24:
                    branch.segment_failures.pop(next(iter(branch.segment_failures)))
            if not is_probe and not branch.stop_event.is_set():
                repeat = branch.checkpoints.contact_retry(resume_id, context, checked)
                if repeat:
                    if os.environ.get('AST_AGENT_INFO_ABLATION', '').strip().lower() == 'no_3d':
                        repeat['samples'] = [{k: v for k, v in s.items() if k != 'penetration_m'} for s in repeat['samples']]
                    checked = {**checked, 'repeated_contact': repeat}
            branch.agent.receipts[-1]['candidateValidation'] = checked
            event.update(passed=checked.get('passed'), error=checked.get('error'),
                         nativeSuccess=bool(checked.get('native_success')),
                         successHoldSteps=checked.get('success_hold_steps',0),
                         steps=len(program), repair=checked.get('harness_repair'))
            if self.trace:self.trace.emit('candidate_result',**event,result=checked)
            if checked.get('passed') and not is_probe:
                # Adopt exactly the checked commands, including the success dwell.
                original_program[:] = program
            with self.lock:
                self.prefix_steps_reused += event['prefixStepsReused']
            return checked

        def cleanup(branch):
            self.request_budget.set_finishing(branch.planner_lane, False)
            if branch.probe is not None:
                branch.probe.close()
                branch.probe = None

        def cancelled():
            return self.stop_event.is_set() or generation != self.generation

        if direct:
            winner, result = rehearse_direct(branches[0], generation, validate, cancelled, cleanup)
        else:
            winner, result = race_planners(branches, lambda branch: branch._plan(generation),
                                           validate, cancelled, cleanup=cleanup)
        with self.lock:
            for branch in branches:
                for rejected in branch.rejected_paths:
                    signature = rejected.get('signature')
                    if signature not in self.rejected_path_signatures:
                        self.rejected_paths.append(rejected)
                        self.rejected_path_signatures.add(signature)
        if winner is not None and not self.stop_event.is_set() and generation == self.generation:
            if len(winner.candidate_samples) != len(result['program']):
                raise RuntimeError('Validated program has no matching native action tape')
            if self.trace:self.trace.emit('candidate_selected',planningRound=self.planning_rounds,
                planner=winner.planner_lane,modelCall=winner.agent.calls,controlSteps=len(result['program']))
            self.agent, self.pending_call = winner.agent, winner.pending_call
            return {**result,'tape': winner.candidate_samples, 'initial': winner.snapshot,
                'source':{'mode':'certified_native_replay','planningMode':self.planning_mode,
                'planner':winner.planner_lane,'planningRound':self.planning_rounds,
                'modelCall':winner.agent.calls}}
        return {'cancelled': True, 'generation': generation}

    @traced('planner_lane')
    def _plan(self, generation):
        winner = False
        try:
            result=self._plan_impl(generation)
            if self.agent and hasattr(self.agent,'finish_tool'):
                self.agent.finish_tool({'controlSteps':len(result.get('program',[])),
                    'generation':generation},status='queued_for_execution' if result.get('program') else 'cancelled')
            winner = bool(result.get('program'))
            return result
        except Exception as error:
            if self.agent and hasattr(self.agent,'finish_tool'):
                self.agent.finish_tool({'error':error_evidence(error)},status='error')
            raise
        finally:
            # A failed, cancelled or completed lane cannot hold its sibling's
            # remaining allowance. Do this before the race joins both futures.
            budget = getattr(self, 'planning_owner', self).request_budget
            if budget and not winner:  # the race cancels siblings before cleaning up a winner
                budget.set_finishing(getattr(self, 'planner_lane', None), False)

    def _plan_impl(self, generation):
        with self.lock:
            state = dict(self.state)
        if self.agent is None:
            config = load_model_config(model_config_path())
            self.agent = ModelAgent(
                self._model_client(config),
                self.env.get_ep_meta(),
                self._agent_initial_state(state),
            )
            if self.trace:
                self.trace.add_secret(config.get('AGENT_API_KEY'))
                self.agent.trace=self.trace;self.agent.client.trace=self.trace
        if getattr(self, "pending_call", None):
            # Never return the owner-thread snapshot verbatim here. It
            # contains the complete body/geom table for rendering and native
            # validation; the planner needs the same bounded evidence used by
            # observe and the other tool results.
            self.agent.result(self.pending_call, self._agent_progress_state(state))
            self.pending_call = None
        direct = getattr(self.agent, 'codex_direct', False)
        route_screening = direct and not os.environ.get('AST_AGENT_INFO_ABLATION', '').strip()
        screened_geoms = set()
        while not self.stop_event.is_set() and generation == self.generation:
            if not direct:
                owner = getattr(self, 'planning_owner', self)
                with self.lock:
                    self.rejected_paths = deque(owner.rejected_paths, maxlen=24)
                    self.rejected_path_signatures = set(owner.rejected_path_signatures)
                    shared = list(self.rejected_paths)[-4:]
                    initial_context=owner._candidate_signature([])
                    shared += [copy.deepcopy(x) for x in owner.segment_failure_feedback
                               if x['generation']==generation and x['initial_context']==initial_context][-4:]
                self.agent.set_shared_feedback(shared)
                self._refresh_continuation()
            call, arguments = self.agent.next()
            if self.stop_event.is_set():
                return {"cancelled": True, "generation": generation}
            with self.lock:
                state = dict(self.state)
                state['rejected_paths'] = list(self.rejected_paths)[-4:]
            name = call["name"]
            checkpoint = None
            key = arguments.get('checkpoint_id', '')
            if direct:
                selector = key
                if selector in ('', 'current'):
                    key = self.continuation_id or ''
                else:
                    key = '' if selector == 'initial' else selector
                try:
                    checkpoint = self.checkpoints.get(key, self._checkpoint_context()) if key else None
                except ValueError as error:
                    self.agent.result(call, {'error': str(error), 'current_checkpoint': self.continuation_id})
                    continue
                if checkpoint:
                    state = checkpoint['state']
                arguments = {**arguments, 'checkpoint_id': key}
            if not direct and needs_restart_reason(name, arguments, self.agent.continuation):
                self.agent.result(call, {'error': 'No action rehearsed: reset would discard a resumable prefix.',
                    'checkpoint_id_to_resume': self.continuation_id,
                    'replan': 'Resume the checkpoint, or supply restart_reason explaining why it is unusable.'})
                continue
            if self.continuation_id and name in REHEARSAL_ACTIONS:
                start = '' if name in {'run_program','run_manipulation'} else arguments.get('checkpoint_id', '')
                if start != self.continuation_id and (not start or start in self.checkpoints.entries):
                    # An intentional rewind changes the branch's active state,
                    # not the other bank entries it may explicitly revisit.
                    self.continuation_id = start or None
                    self._refresh_continuation()
            if route_screening and name == 'screen_contact_routes':
                screened_geoms.add(arguments['geom_name'])
                try:
                    measured=self._query_native(screen_routes,self,arguments)
                except (ValueError,KeyError,TypeError,RuntimeError) as error:
                    self.agent.result(call,{'error':str(error),'motion_adopted':False})
                else:
                    self.agent.result(call,{'access_screen':measured,'motion_adopted':False})
            elif name == 'compare_base_stances':
                try:
                    comparison = self._query_native(self._compare_stance_batch, arguments)
                except (ValueError, KeyError, TypeError, RuntimeError) as error:
                    self.agent.result(call, {'error': str(error)})
                else:
                    self.agent.result(call, comparison)
            elif name == 'view_rehearsal' and direct:
                try:
                    metadata, image = self._query_native(self._view_rehearsal, arguments, checkpoint)
                    self.agent.client._codex_visual = (call['call_id'], image)
                    self.agent.result(call, metadata)
                except (ValueError, KeyError, TypeError, RuntimeError) as error:
                    self.agent.result(call, {'error': str(error)})
            elif name == 'inspect_plan_state':
                try:
                    if direct and checkpoint is None:
                        self.agent.result(call, self._agent_entity_result(self._entity(arguments['body_name'])))
                    else:
                        cp = self.checkpoints.get(arguments['checkpoint_id'], self._checkpoint_context())
                        self.agent.result(call, self._checkpoint_entity(cp, arguments['body_name']))
                except (ValueError, KeyError) as error:
                    self.agent.result(call, {'error': str(error)})
            elif name == 'submit_rehearsal' and direct:
                try:
                    key = arguments['checkpoint_id']
                    cp = self.checkpoints.get(key, self._checkpoint_context())
                    planned = self._certify_rehearsal(copy.deepcopy(cp['program']), cp['tape'],
                                                      [self.checkpoints.describe(key)], generation)
                    if planned.get('program'):
                        self.pending_call = call
                        return planned
                    self.agent.result(call, self._stage_feedback(planned, state, key))
                except (ValueError, KeyError, TypeError) as error:
                    self.agent.result(call, {'error': str(error)})
            elif name in ('plan_segment', 'operate_joint', 'release_and_settle', 'move_base') or (direct and name in
                    ('run_program', 'run_manipulation', 'run_pick_place')):
                try:
                    if name in ('run_manipulation', 'run_pick_place'):
                        compile_stage = self._compile_manipulation if name == 'run_manipulation' else self._compile_pick_place
                        program, contacts, timing = compile_stage(arguments, state, checkpoint)
                        planned = self._validate_segment(program, timing, contacts, checkpoint, key,
                            arguments['final'], generation, require_grasp=True, grasp_contacts=contacts)
                    else:
                        plan = {'move_base': self._move_base, 'release_and_settle': self._release_and_settle,
                                'operate_joint': self._operate_joint}.get(name, self._plan_segment)
                        planned = plan(arguments, generation)
                    if planned.get('program'):
                        self.pending_call = call
                        return planned
                    feedback = self._stage_feedback(planned, state, arguments.get('checkpoint_id', key))
                    if route_screening and name == 'operate_joint' and planned.get('passed') is False:
                        diagnostic = planned.get('path_diagnostic') or {}
                        if (planned.get('validation_scope') != 'from_start_replay' and not self.stop_event.is_set()
                                and (diagnostic.get('segment') or {}).get('stage') == 'approach'
                                and diagnostic.get('event') in {'whole_arm_sweep_collision', 'local_ik_nonconvergence', 'native_contact_guard'}
                                and arguments['geom_name'] not in screened_geoms):
                            # Screen from the proposal's original start, not a repair cursor. Never adopt a suggestion.
                            screened_geoms.add(arguments['geom_name'])
                            query = {**arguments, 'base_commands': [],
                                     'mode': 'touch' if arguments.get('contact_mode') == 'push' else 'pinch'}
                            try:
                                feedback['access_screen'] = self._query_native(screen_routes, self, query)
                            except (ValueError, KeyError, TypeError, RuntimeError, InterruptedError) as error:
                                feedback['access_screen'] = {'from_checkpoint': key, 'error': str(error)}
                    self.agent.result(call, feedback)
                except (ValueError, KeyError, TypeError, RuntimeError) as error:
                    self.agent.result(call, {'error': str(error), 'state': self._agent_progress_state(state)})
            elif name == "observe":
                self.observe_since_action += 1
                if self.observe_since_action > 1 and not direct:
                    self.agent.result(call, {
                        "error": (
                            "observe is already fresh for this planning cycle. "
                            "Choose run_program, run_manipulation, move_base, or "
                            "finish; do not spend another model turn observing."
                        ),
                        "state": self._agent_progress_state(state),
                    })
                else:
                    self.agent.result(call, {**state, 'checkpoint_id': key} if checkpoint else self._agent_progress_state(state))
            elif name == "inspect_entity":
                with self.lock:
                    # State itself is populated on the owner thread. Geometry
                    # inspection also uses cached poses, avoiding live MuJoCo reads.
                    name_to_inspect = arguments['name']
                    result = (self._checkpoint_entity(checkpoint, name_to_inspect)
                              if checkpoint and name_to_inspect in self.entities else self._entity(name_to_inspect))
                self.agent.result(call, self._agent_entity_result(result))
            elif name == "probe_pose":
                # A probe is deliberately speculative: it runs the same
                # compiled native controller and physics guard in the
                # independent preflight environment, but never queues a
                # command for the live episode.  This gives the Agent a
                # measured reachability/collision answer for one candidate
                # pose without embedding a task-specific trajectory here.
                try:
                    probe_args = {
                        "rationale": arguments.get("rationale", ""),
                        "contact_body_names": [],
                        "waypoints": [{
                            "position_world": arguments["position_world"],
                            "rotation_world": arguments["rotation_world"],
                            "gripper": arguments["gripper"],
                            "steps": arguments["steps"],
                        }],
                    }
                    validate_program(probe_args)
                    program, timing = compile_trajectory(
                        probe_args, state, state["gripper_opening_m"])
                    checked = self._preflight(program, [], timing=timing, probe_only=True,
                                              **({'resume_checkpoint': key} if checkpoint else {}))
                    self.agent.result(call, {
                        "probe": {
                            **checked,
                            "tested_steps": len(program),
                            "timing": timing,
                        },
                        "state": self._agent_progress_state(state),
                    })
                except (KeyError, ValueError, RuntimeError) as error:
                    self.agent.result(call, {
                        "probe": {"passed": False, "error": str(error)},
                        "state": self._agent_progress_state(state),
                    })
            elif name == "finish":
                if state["native_success"]:
                    return {"finished": True, "generation": generation}
                self.agent.result(call, {"error": "Native predicate is false. Continue based on measured feedback.",
                                         "state": self._agent_progress_state(state)})
            elif name == "run_program":
                try:
                    validate_program(arguments)
                    unknown = set(arguments["contact_body_names"]) - set(self.entities)
                    if unknown or any(x.startswith(("robot", "gripper", "mobilebase")) for x in arguments["contact_body_names"]):
                        raise ValueError("Contact targets must be exact non-robot bodies")
                    program, timing = compile_trajectory(arguments, state, state["gripper_opening_m"])
                    repeated = self._repeated_path_feedback(program, arguments['contact_body_names'])
                    if repeated is not None:
                        self.agent.result(call, {
                            "preflight": repeated,
                            "state": self._agent_progress_state(state),
                        })
                        continue
                    checked = self._preflight(
                        program, arguments["contact_body_names"], timing=timing)
                    if not checked["passed"]:
                        self._remember_rejected_path(program, checked, arguments['contact_body_names'])
                        self.agent.result(call, self._stage_feedback(checked, state))
                        continue
                except (ValueError, RuntimeError) as error:
                    self.agent.result(call, {"error": str(error),
                                             "state": self._agent_progress_state(state)})
                    continue
                self.pending_call = call
                self.observe_since_action = 0
                return {"program": program, "contacts": arguments["contact_body_names"],
                        "timing": timing, "generation": generation}
            elif name == "run_manipulation":
                try:
                    program, contacts, timing = self._compile_manipulation(
                        arguments, state)
                    repeated = self._repeated_path_feedback(program, contacts, require_grasp=True)
                    if repeated is not None:
                        self.agent.result(call, {
                            "preflight": repeated,
                            "state": self._agent_progress_state(state),
                        })
                        continue
                    checked = self._preflight(
                        program, contacts, require_grasp=True, timing=timing)
                    if not checked["passed"]:
                        checked = self._augment_manipulation_feedback(
                            arguments, state, checked)
                        self._remember_rejected_path(program, checked, contacts, require_grasp=True)
                        self.agent.result(call, self._stage_feedback(checked, state))
                        continue
                except (KeyError, TypeError, ValueError, RuntimeError) as error:
                    self.agent.result(call, {
                        "error": str(error),
                        "state": self._agent_progress_state(state),
                    })
                    continue
                self.pending_call = call
                self.observe_since_action = 0
                return {
                    "program": program,
                    "contacts": contacts,
                    "timing": timing,
                    "generation": generation,
                }
            elif name == "run_pick_place":
                try:
                    key = arguments.get('checkpoint_id', '')
                    if key or arguments.get('final') is False:
                        cp = self.checkpoints.get(key, self._checkpoint_context()) if key else None
                        stage_state = cp['state'] if cp else state
                        program, contacts, timing = self._compile_pick_place(arguments, stage_state, cp)
                        planned = self._validate_segment(program, timing, contacts, cp, key,
                            arguments['final'], generation, require_grasp=True, grasp_contacts=contacts)
                        if planned.get('program'):
                            self.pending_call = call
                            return planned
                        self.agent.result(call, self._stage_feedback(planned, state, key))
                        continue
                    program, contacts, timing = self._compile_pick_place(
                        arguments, state)
                    repeated = self._repeated_path_feedback(program, contacts,
                        require_grasp=True, grasp_contacts=contacts)
                    if repeated is not None:
                        self.agent.result(call, {
                            "preflight": repeated,
                            "state": self._agent_progress_state(state),
                        })
                        continue
                    checked = self._preflight(
                        program, contacts, grasp_contacts=contacts,
                        require_grasp=True, timing=timing)
                    if not checked["passed"]:
                        checked = self._augment_pick_place_feedback(
                            arguments, state, checked)
                        self._remember_rejected_path(program, checked, contacts,
                            require_grasp=True, grasp_contacts=contacts)
                        self.agent.result(call, self._stage_feedback(checked, state))
                        continue
                except (KeyError, TypeError, ValueError, RuntimeError) as error:
                    self.agent.result(call, {
                        "error": str(error),
                        "state": self._agent_progress_state(state),
                    })
                    continue
                self.pending_call = call
                self.observe_since_action = 0
                return {
                    "program": program,
                    "contacts": contacts,
                    "timing": timing,
                    "generation": generation,
                }
        return {"cancelled": True, "generation": generation}

    @staticmethod
    def _path_signature(program):
        """Exact full-path identity; posture and timing changes are real revisions."""
        if not program:
            return ()
        return hashlib.sha256(json.dumps(program, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def _remember_segment_failure(self, branch, checked, checkpoint_id):
        """Share measured partial failures as advice, never global exclusions.

        Near-identical end poses can differ in contact, force or grasp state;
        only existing exact native replay memory may reject without simulation.
        """
        error=str(checked.get('error',''))
        if not error or 'cancel' in error.lower(): return
        receipt=branch.agent.receipts[-1]
        arguments=receipt.get('execution_arguments') or receipt.get('arguments') or {}
        cp=branch.active_checkpoint
        start=cp['state'] if cp else branch.state
        physical=cp['physical']['integration'] if cp else branch.snapshot
        digest=hashlib.sha256(np.asarray(physical).tobytes()+repr(
            cp['physical'].get('owners') if cp else branch.native_task_state).encode()).hexdigest()
        selected={k:copy.deepcopy(arguments[k]) for k in ('joint_name','body_name','geom_name','target_position',
            'contact_mode','force_limit_n','approach_offset_world','contact_offset_world','rotation_world',
            'contact_body_names','carried_body','velocity','steps','torso') if k in arguments}
        waypoints=arguments.get('waypoints',[])
        if waypoints:
            selected['stages']=[x.get('stage') for x in waypoints]
            selected['first_pose']=copy.deepcopy(waypoints[0])
            selected['last_pose']=copy.deepcopy(waypoints[-1])
        diagnostic=checked.get('path_diagnostic') or {}
        blocking=list(checked.get('geoms') or [])
        for contact in diagnostic.get('blocking_contacts',[])[:3]:
            blocking.extend(contact.get('geoms') or [])
        entry={'scope':'advisory_partial_failure','generation':branch.generation,
            'initial_context':self._candidate_signature([]),
            'planner':getattr(branch,'planner_lane',None),'start_state_digest':digest,
            'start_eef_position':start.get('eef_position'),'checkpoint_local_to_planner':checkpoint_id,
            'tool':receipt.get('tool'),'selection':selected,'error':error,'step':checked.get('step'),
            'blocking':list(dict.fromkeys(blocking))[:6],
            'mechanism_feedback':copy.deepcopy(checked.get('mechanism_feedback')),
            'replan':checked.get('replan') or diagnostic.get('guidance'),
            'rule':'Compare your own starting state before applying. Checkpoint IDs are lane-local; '
                   'do not reuse another lane ID. Change failing approach/posture/contact or revert earlier; not a global ban.'}
        if checked.get('access_recovery'):
            entry['access_recovery'] = checked['access_recovery']
        with self.lock:
            # Nearby failures are evidence for changing tactics, not a reason
            # to skip a distinct orientation or target without simulation.
            target = diagnostic.get('target_position_world')
            if (diagnostic.get('event') in {'whole_arm_sweep_collision', 'local_ik_nonconvergence'}
                    and target is not None):
                vicinity = [diagnostic['event'], (diagnostic.get('segment') or {}).get('stage'),
                            sorted(entry['blocking']), np.floor(np.asarray(target) / .05).astype(int).tolist()]
                entry.update(vicinity=vicinity, similar_rejections=1)
                for previous in reversed(self.segment_failure_feedback):
                    if (previous.get('start_state_digest') == digest and previous.get('vicinity') == vicinity
                            and previous['initial_context'] == entry['initial_context']):
                        entry['similar_rejections'] += previous['similar_rejections']
                        self.segment_failure_feedback.remove(previous)
                        break
            self.segment_failure_feedback.append(entry)

    def _checkpoint_context(self):
        return (self.generation, self._candidate_signature([]))

    def _move_base(self, arguments, generation):
        key = arguments['checkpoint_id']
        cp = self.checkpoints.get(key, self._checkpoint_context()) if key else None
        program, timing, contacts = reposition_program(arguments, cp['state'] if cp else self.state,
                                                       cp['program'][-1] if cp else {})
        return self._validate_segment(program, timing, contacts, cp, key, arguments['final'], generation)

    def _compare_stance_batch(self, args):
        # One bounded decision per frozen start in this lane. Keep physical
        # comparison itself read-only and available for offline reproduction.
        key = (self._checkpoint_context(), args['checkpoint_id'])
        previous = self.stance_batches.get(key)
        if previous and not previous['next_batch_allowed']:
            raise ValueError('Stance comparison closed at this checkpoint; choose an action or a different start')
        skipped = []
        if previous:
            candidates = args['candidates']
            if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
                raise ValueError('Compare 1..3 distinct base commands')
            fresh = []
            for i, new in enumerate(candidates):
                for old in previous['options']:
                    cmd = old['command']
                    if (np.allclose([*new['velocity'], new['torso']], [*cmd['velocity'], cmd['torso']], rtol=.12, atol=.015)
                            and abs(new['steps']-cmd['steps']) <= max(2, .12*cmd['steps'])):
                        skipped.append({'index':i, 'first_batch_index':old['index'], 'prior_stage':old['stage']})
                        break
                else:
                    fresh.append(i)
            if not fresh:
                raise ValueError('Second batch repeats rejected options; change direction, travel length or torso command')
            args = {**args, 'candidates':[candidates[i] for i in fresh]}
        result = self._compare_base_stances(args)
        options = result.get('options', [])
        if skipped:
            # Preserve the model's original indices; a repeated command must
            # not suppress a useful new sibling or consume another native trial.
            for option in options:
                option['index'] = fresh[option['index']]
            result.update(skipped_repeats=skipped, usable_indices=[o['index'] for o in options if o['passed']])
        retry = not previous and bool(options) and all(o['passed'] is False for o in options)
        result.update(batch=2 if previous else 1, next_batch_allowed=retry)
        if retry:
            result['guidance'] += ' All options failed. You may compare one more batch from this checkpoint. Use the reported stage, step and blocking pair to choose materially different maneuvers.'
        self.stance_batches[key] = result
        return result

    def _compare_base_stances(self, args):
        key = args['checkpoint_id']
        cp = self.checkpoints.get(key, self._checkpoint_context()) if key else None
        state, previous = (cp['state'], cp['program'][-1]) if cp else (self.state, {})
        if (state['control'].get('held_payloads') or state['control'].get('gripping_fixture') or
                (previous.get('gripper') == 1 and previous.get('carried_body'))):
            raise ValueError('Stance comparison is empty-hand only; loaded travel still uses guarded move_base')
        candidates = args['candidates']
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
            raise ValueError('Compare 1..3 distinct base commands')
        # Resolve immutable metadata only. The *position* of this geometry comes
        # from each trial's native endpoint, never the initial scene or another lane.
        model = (self.probe if self.probe is not None else self.env).sim.model._model
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, args['geom_name'])
        if (g < 0 or not (model.geom_contype[g] or model.geom_conaffinity[g]) or
                model.body(int(model.geom_bodyid[g])).name.startswith(('robot0_', 'mobilebase0_', 'gripper0_'))):
            raise ValueError('Choose an exact non-robot collision geom for the precontact approach')
        offset = np.asarray(args['approach_offset_world'], dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError('approach_offset_world must be three finite metres')
        target = (args['geom_name'], offset, args['rotation_world'])
        # Validate every command before spending native time. As with move_base,
        # these are normalized controller inputs, not predicted displacements.
        trials = []
        seen = set()
        for candidate in candidates:
            program, _, contacts = reposition_program({**candidate, 'carried_body':''}, state, previous)
            signature = (*candidate['velocity'], candidate['steps'], candidate['torso'])
            if signature in seen:
                raise ValueError('Compare distinct commands')
            if (len(cp['program']) if cp else 0) + len(program) > (self.max_execution_steps or 18000):
                raise ValueError('Maneuver exceeds the remaining execution step budget')
            seen.add(signature)
            trials.append((program, contacts))
        results = []
        for i, (program, contacts) in enumerate(trials):
            if self.stop_event.is_set():
                raise RuntimeError('Stance comparison cancelled')
            started = time.monotonic()
            checked = self._stance_trial(program, contacts, target, key)
            results.append({'index': i, 'command': candidates[i], 'elapsed_seconds':round(time.monotonic()-started, 6), **checked})
        return {'scope':'speculative_stance_comparison_only', 'from_checkpoint':key,
                'target_geom':target[0], 'options':results,
                'usable_indices':[r['index'] for r in results if r['passed']],
                'guidance':'Only the base maneuver was dynamically tested. The approach is a sampled whole-arm IK '
                           'screen, not grasp or task success. Rehearse your choice from the same start.'}

    @traced('stance_trial', result=True)
    def _stance_trial(self, program, contacts, target, key):
        trial = copy.copy(self)
        trial.active_checkpoint = self.checkpoints.get(key, self._checkpoint_context()) if key else None
        trial.capture_samples = trial.collect_planning_checkpoints = False
        trial.on_dynamics_start, trial.replay_prefix = None, ()
        started = time.monotonic()
        try:
            checked = trial._preflight_impl(program, contacts)
            if not checked['passed']:
                return {'passed':False, 'stage':'base_travel', **{k:checked[k] for k in
                        ('error','step','geoms') if k in checked}}
            env = trial.probe
            data, model = env.sim.data, env.sim.model._model
            geom, offset, rotation = target
            goal = data.geom_xpos[model.geom(geom).id] + offset
            state = checked['predicted_state']
            # Compile the straight approach, without the initial scene's routing
            # envelopes, from the measured endpoint. No speculative arm motion is adopted.
            opening = np.mean(np.abs(data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes['right']]))
            try:
                approach, _ = compile_trajectory({'waypoints':[{'position_world':goal.tolist(),
                    'rotation_world':rotation, 'steps':1, 'stage':'approach', 'gripper':-1}]},
                    state, float(np.clip(opening, 0., .04)))
            except ValueError as error:
                reach = {'passed':False, 'error':str(error)}
            else:
                reach = screen_free_motion(env, approach, cancelled=self.stop_event.is_set)
            return {'passed':reach['passed'], 'stage':'approach_screen',
                    'base_position_world':state['control']['base_position_world'], 'approach_position_world':goal.tolist(),
                    **{k:reach[k] for k in ('error','step','geoms','sampled_poses') if k in reach}}
        finally:
            self.probe = trial.probe  # allocated, used and ultimately closed on the same lane worker
            owner = getattr(self, 'planning_owner', self)
            with owner.lock:
                owner.preflight_count += 1
                owner.preflight_seconds += time.monotonic()-started

    def _plan_segment(self, arguments, generation):
        checkpoint_id = arguments['checkpoint_id']
        prefix = self.checkpoints.get(checkpoint_id, self._checkpoint_context()) if checkpoint_id else None
        state = prefix['state'] if prefix else self.state
        contacts = arguments['contact_body_names']
        validate_program(arguments)
        if set(contacts) - set(self.entities) or any(n.startswith(('robot', 'gripper', 'mobilebase')) for n in contacts):
            raise ValueError('Segment contacts must be exact non-robot body names')
        program, timing = compile_trajectory(arguments, state, state['gripper_opening_m'])
        carried = arguments.get('carried_body', '') or (
            prefix['program'][-1].get('carried_body', '') if prefix and prefix['program'] else '')
        if carried:
            if carried not in self.entities or carried.startswith(('robot', 'gripper', 'mobilebase')):
                raise ValueError('carried_body must be an exact non-robot body')
            for item in program:
                if item['gripper'] == 1:
                    item['carried_body'] = carried
        return self._validate_segment(program, timing, contacts, prefix, checkpoint_id,
            arguments['final'], generation)

    def _stage_feedback(self, checked, live, start_id=''):
        points = checked.get('checkpoints') or []
        repair = {}
        chosen = None
        if points:
            bank = self.checkpoints.entries
            context = self._checkpoint_context()
            points = [self.checkpoints.describe(p['id']) for p in points if bank.get(p['id'], {}).get('context') == context]
            checked = {**checked, 'checkpoints': points}
            start = bank.get(start_id, {}) if start_id else {'state': live, 'context': context}
            if start.get('context') == context:
                next_points = [p for p in points if p['id'] != start_id]
                budget = getattr(self, 'planning_owner', self).request_budget
                if budget and budget.limit < budget.hard_limit and not self.stop_event.is_set():
                    # Only bank-owned snapshots count, never a model claim, a
                    # suggested route, or a terminal report from another lane.
                    lineage = ([self.checkpoints.describe(start_id)] if start_id else [])
                    lineage.extend(next_points)
                    advance = repair_anchor(lineage, live, require_test_lift=True) if next_points else None
                    if advance and budget.unlock_progress(advance[0]['id'], advance[1]) and self.trace:
                        self.trace.emit('request_budget_extended', planner=getattr(self, 'planner_lane', None),
                                        requestBudget=budget.snapshot())
                choice = repair_anchor(next_points, start['state']) if checked.get('passed') is False else None
                if choice:
                    chosen, evidence = choice
                    repair = {'suffix_repair': {'checkpoint_id': chosen['id'], 'stage': chosen['stage'],
                        'steps': chosen['steps'], **evidence}}
                    if repeat := checked.get('repeated_contact'):
                        checked['repeated_contact'] = {**repeat, 'earlier_checkpoint': None,
                            'guidance': 'Keep the newly verified progress; revise the remaining motion from the selected checkpoint.'}
                elif (repeat := checked.get('repeated_contact')) and repeat['from_checkpoint'] == start_id:
                    earlier = repeat['earlier_checkpoint']
                    if bank.get(earlier, {}).get('context') == context:
                        chosen = self.checkpoints.describe(earlier)
                        repair = {'suffix_repair': {'checkpoint_id': earlier, 'stage': chosen['stage'],
                                  'steps': chosen['steps'], 'reason': 'repeated_native_contact'}}
        if points:
            cp = chosen or points[-1]
            self.continuation_id = cp['id']
            self._refresh_continuation()
            return {'preflight': checked, 'state_scope': 'resumable_probe_checkpoint',
                    'checkpoint_id': cp['id'], 'state': cp.get('state', {}),
                    'stage_passed': bool(checked.get('passed')), **repair,
                    'planning_memory': self._recent_rejected_path_feedback()}
        if getattr(self.agent, 'codex_direct', False):
            # A rejected suffix may have no new safe boundary, or certification
            # may have invalidated its starting tape. Only advertise a surviving cursor.
            self.continuation_id = start_id if start_id in self.checkpoints.entries else None
            self._refresh_continuation()
            if self.continuation_id:
                cp = self.checkpoints.describe(self.continuation_id)
                return {'preflight': checked, 'state_scope': 'resumable_probe_checkpoint',
                        'checkpoint_id': cp['id'], 'state': cp['state'], 'stage_passed': False,
                        'planning_memory': self._recent_rejected_path_feedback()}
        return {'preflight': checked, 'state_scope': 'frozen_live_initial',
                'state': LocalTaskRuntime._agent_progress_state(live),
                'planning_memory': self._recent_rejected_path_feedback()}

    def _recent_rejected_path_feedback(self):
        """Return bounded, run-local route failures as advisory Codex feedback."""
        with self.lock:
            recent = list(self.rejected_paths)[-3:]
        return [{
            key: item[key] for key in (
                'signature', 'error', 'step', 'segment', 'blocking',
                'guidance', 'failed_target', 'failure_stage',
            ) if key in item
        } for item in recent]

    def _refresh_continuation(self):
        """Publish only a lane-local, still resumable state. Never restore it here."""
        if self.agent is None:
            return
        key = self.continuation_id
        context = self._checkpoint_context() if key or getattr(self.agent, 'suffix_repair_id', None) else None
        entry = self.checkpoints.entries.get(key)
        card, finisher = None, None
        if entry and entry['context'] == context:
            state = entry['state']
            facts = state.get('predicate_feedback', {})
            card = {'checkpoint_id': key, 'stage': entry['stage'], 'steps': len(entry['program']),
                    'held_payloads': state.get('control', {}).get('held_payloads'),
                    'predicate_feedback': facts or {'scope':'unknown'}}
            if os.environ.get('AST_AGENT_INFO_ABLATION', '').strip().lower() == 'no_3d':
                # A native expression can contain literal coordinates. Do not add
                # those to a geometry-blind planner via the new reminder.
                card['predicate_feedback'] = {k: len(facts[k]) for k in ('satisfied','unmet','unobserved') if k in facts}
            finisher = entry.get('finishing_payload')
        else:
            self.continuation_id = None
        anchor = getattr(self.agent, 'suffix_repair_id', None)
        if anchor and self.checkpoints.entries.get(anchor, {}).get('context') != context:
            self.agent.suffix_repair_id = None
        self.agent.continuation = card
        budget = getattr(self, 'planning_owner', self).request_budget
        if budget:
            lane = getattr(self, 'planner_lane', None)
            if budget.set_finishing(lane, bool(finisher)) and self.trace:
                self.trace.emit('finishing_priority_changed', planner=lane, checkpoint=self.continuation_id,
                                payload=finisher, eligible=bool(finisher), requestBudget=budget.snapshot())

    def _adopt_rehearsal(self, planned):
        tape = planned.get('tape', ())
        if not tape or len(tape) != len(planned['program']):
            raise RuntimeError('Cannot record a program without its complete certified action tape')
        verify_start(self.env, planned['initial'])
        self.commands = deque(planned['program'])
        self.replay_samples = deque(tape)

    def _validate_segment(self, program, timing, contacts, prefix, checkpoint_id, final_stage, generation, **checks):
        for item in program:
            item.setdefault('contact_body_names', list(contacts))
        if getattr(getattr(self, 'agent', None), 'codex_direct', False) and not os.environ.get('AST_AGENT_INFO_ABLATION', '').strip():
            prior = prefix['program'][-1] if prefix and prefix.get('program') else None
            mark_releases(program, prior, self.state.get('joints', ()))
        checked = self._preflight(program, contacts, timing=timing,
            partial=True, resume_checkpoint=checkpoint_id, **checks)
        if not checked.get('passed'):
            points = [p for p in checked.get('checkpoints', ()) if p['id'] in self.checkpoints.entries]
            if not points and prefix and checkpoint_id in self.checkpoints.entries:
                points = [self.checkpoints.describe(checkpoint_id)]
            checked = {**checked, 'checkpoints': points}
        if not checked.get('passed') or not final_stage:
            return checked
        full = copy.deepcopy(prefix['program']) if prefix else []
        offset = 1 + max((p.get('segment_index', 0) for p in full), default=-1)
        for item in program:
            item['segment_index'] += offset
        full.extend(program)
        tape = (prefix['tape'] if prefix else ()) + self.candidate_samples
        return self._certify_rehearsal(full, tape, checked.get('checkpoints', []), generation)

    def _certify_rehearsal(self, full, tape, points, generation):
        if len(full) > (self.max_execution_steps or 18000):
            raise ValueError('Complete assembled trajectory exceeds execution step budget')
        # Final certificate ALWAYS replays from the live initial state, using
        # exactly the same controller and physics guard as real execution.
        saved_entries = self.checkpoints.entries.copy()
        try:
            replay = self.replay_prefix = tape
            if not tape or len(tape) != len(full):
                raise RuntimeError('Incomplete checkpoint action tape')
            final = self._preflight(full, [], timing=None)
        finally:
            self.replay_prefix = ()
            self.checkpoints.entries = saved_entries
        if not final.get('passed') and final.get('failure_stage') != 'native_predicate':
            # A prefix which diverged in the authoritative from-start replay
            # isn't a safe place to append another suffix.
            failed_at = final.get('step')
            points = [p for p in points if isinstance(failed_at, int) and p['steps'] <= failed_at]
            # The cursor or an older sibling suffix can also share the failed
            # prefix. Sample objects are shared only along a real tape lineage.
            # Without a failure index conservatively forget this tape family.
            index = max(0, failed_at) if isinstance(failed_at, int) else 0
            for key, cp in list(self.checkpoints.entries.items()):
                if (index < len(replay) and index < len(cp['tape'])
                        and cp['tape'][index] is replay[index]):
                    del self.checkpoints.entries[key]
        final['checkpoints'] = points
        if points and not final.get('passed') and not getattr(self.agent, 'codex_direct', False):
            self.agent.finish_lookahead(discard=True)
        if not final.get('passed'):
            return {**final, 'validation_scope': 'from_start_replay'}
        return {'program': full, 'contacts': [], 'generation': generation}

    def _operate_joint(self, arguments, generation):
        key = arguments['checkpoint_id']
        cp = self.checkpoints.get(key, self._checkpoint_context()) if key else None
        state = cp['state'] if cp else self.state
        name = arguments['body_name']
        if name.startswith(('robot', 'gripper', 'mobilebase')):
            raise ValueError('Cannot manipulate robot joints')
        joint = next((j for j in state.get('joints', []) if j['name'] == arguments['joint_name']), None)
        if cp:
            joint = next((j for j in self._checkpoint_entity(cp, name)['joints']
                          if j['name'] == arguments['joint_name']), joint)
        if not joint or joint.get('body_name', '').startswith(('robot', 'gripper', 'mobilebase')):
            raise ValueError('Select a measured non-robot slide/hinge joint')
        ancestor = name
        while ancestor and ancestor != joint['body_name']:
            ancestor = self.entities.get(ancestor, {}).get('parent')
        if ancestor != joint['body_name']:
            raise ValueError('Contact body must descend from the selected joint body')
        entity = self._checkpoint_entity(cp, name) if cp else self._entity(name)
        geom = next((g for g in entity.get('geoms', []) if g['name'] == arguments['geom_name']), None)
        if not geom or not geom.get('collision'):
            raise ValueError('Choose a measured collision geom for joint contact')
        program, timing = compile_joint_motion(arguments, state, joint, geom,
            short_probe=getattr(self.agent, 'codex_direct', False) and not os.environ.get('AST_AGENT_INFO_ABLATION', '').strip())
        checked=self._validate_segment(program, timing, [name], cp, key, arguments['final'], generation)
        if not checked.get('program'):
            checked['mechanism_geometry']=mechanism_measurements(arguments,joint,geom)
            if not checked.get('passed'):
                checked=self._augment_manipulation_feedback(arguments,state,checked,checkpoint=cp,
                                                             orientation_hints=True)
        return checked

    def _release_and_settle(self, arguments, generation):
        key = arguments['checkpoint_id']
        cp = self.checkpoints.get(key,self._checkpoint_context()) if key else None
        state = cp['state'] if cp else self.state
        names = arguments['joint_names']
        available = {j['name']:j for j in state.get('joints',[])}
        if not names or len(names)>8 or any(n not in available or available[n].get('body_name','').startswith(
                ('robot','gripper','mobilebase')) for n in names):
            raise ValueError('Settling requires 1..8 measured non-robot joints')
        seconds = float(arguments['wait_seconds'])
        if not np.isfinite(seconds) or not .5 <= seconds <= 10:
            raise ValueError('Wait must be .5..10 seconds of simulation, not API idle time')
        row = dict(position_world=arguments['retreat_position_world'],rotation_world=arguments['rotation_world'],
                   gripper=-1,steps=30,stage='contact')
        contacts = arguments['contact_body_names']
        if set(contacts)-set(self.entities) or any(n.startswith(('robot','gripper','mobilebase')) for n in contacts):
            raise ValueError('Release contacts must be exact non-robot bodies')
        direct_release = getattr(getattr(self, 'agent', None), 'codex_direct', False) and not os.environ.get('AST_AGENT_INFO_ABLATION', '').strip()
        rows = [row]
        if direct_release and np.linalg.norm(np.asarray(row['position_world'])-state['eef_position']) >= .005:
            rows = [{**row, 'position_world':state['eef_position'], 'rotation_world':state['eef_rotation'],
                     'stage':'release', 'steps':10}, row]
        program,timing = compile_trajectory({'waypoints':rows,'contact_body_names':contacts},state,state['gripper_opening_m'])
        for item in program:
            item['stage']='retreat' if len(rows)>1 and item['segment_index'] else 'release'
            item['contact_body_names']=list(contacts)
            item['soft_contact_limit_n']=30.
        for seg in timing['segments']:
            seg['stage'] = program[seg['start']]['stage']
        count = int(np.ceil(seconds*20))
        wait=dict(joint_names=list(names),velocity_tolerance=.01,stable_steps=10)
        for i in range(count):
            program.append(dict(position_world=row['position_world'],rotation_world=row['rotation_world'],
                gripper=-1,stage='settle',segment_index=len(timing['segments']),contact_body_names=[],
                settle_feedback=wait,verify_settled=i==count-1))
        timing['segments'].append(dict(start=len(program)-count,steps=count,stage='settle'))
        timing['steps']=len(program)
        return self._validate_segment(program,timing,[],cp,key,arguments['final'],generation)

    def _save_planning_checkpoint(self, env, program, stop, stage, samples, *, incomplete=False,
                                  native_success=None, predicate_feedback=None, motion_start=None):
        started = time.monotonic()
        prefix = copy.deepcopy(self.active_checkpoint['program']) if self.active_checkpoint else []
        suffix = copy.deepcopy(program[:stop])
        offset = 1 + max((p.get('segment_index', 0) for p in prefix), default=-1)
        for item in suffix:
            item['segment_index'] = item.get('segment_index', 0) + offset
        if incomplete:
            # Only the failed end assertion is deferred. Earlier successful
            # assertions and every physical safety check still apply at replay.
            suffix[-1] = validation_dwell(suffix[-1])
        prefix.extend(suffix)
        physical = capture_checkpoint(env)
        state = self._measured_progress(env, RoboCasaRuntimeBridge(env), native_success)
        if predicate_feedback:
            state['predicate_feedback'] = predicate_feedback
        # Bridge inspection refreshes controller caches. It must not add a
        # hidden state transition to the candidate being validated.
        restore_checkpoint(env, physical)
        model = env.sim.model._model
        state['gripper_geometry'] = [self._measured_pads(model, physical['data'], state['eef_position'])]
        state['gripper_opening_m'] = float(np.mean(np.abs(
            env.sim.data.qpos[env.robots[0]._ref_gripper_joint_pos_indexes['right']])))
        # Report actual object/hand separation, not the requested waypoint.
        names = dict.fromkeys(n for p in reversed(prefix)
                              for n in (p.get('carried_body'), *p.get('contact_body_names', ())) if n)
        state['interacted_bodies'] = {}
        for name in list(names)[:4]:
            body = model.body(name).id
            position = physical['data'].xpos[body]
            state['interacted_bodies'][name] = {'position': position.tolist(),
                'bilateral_grasp': bool(env._check_grasp(env.robots[0].gripper['right'],
                    [model.geom(g).name for g in TransferMonitor.body_geoms(model, body)])),
                'eef_distance_m': float(np.linalg.norm(position - state['eef_position']))}
            if motion_start and name == motion_start[0]:
                state['interacted_bodies'][name]['stage_motion'] = lift_observation(model.opt.gravity,
                    position - motion_start[1], np.asarray(state['eef_position']) - motion_start[2])
        # Exact axis/geometry can be inspected separately; stale initial
        # AABBs must not reroute a suffix after its object/fixture has moved.
        state.pop('collision_envelopes', None)
        key = self.checkpoints.add(physical=physical, program=prefix, state=state,
            stage=stage, context=self._checkpoint_context(),
            tape=(self.active_checkpoint['tape'] if self.active_checkpoint else ()) + tuple(samples))
        owner = getattr(self, 'planning_owner', self)
        with owner.lock:
            owner.checkpoint_seconds += time.monotonic()-started
            owner.checkpoint_count += 1
        return self.checkpoints.describe(key)

    def _checkpoint_entity(self, checkpoint, name):
        model = self.probe.sim.model._model
        data = checkpoint['physical']['data']
        body = int(model.body(name).id)
        descendants = {body}
        for i in range(body+1, model.nbody):
            if int(model.body_parentid[i]) in descendants:
                descendants.add(i)
        contacts = []
        for index in range(data.ncon):
            contact = data.contact[index]
            geom_ids = (int(contact.geom1), int(contact.geom2))
            bodies = tuple(int(model.geom_bodyid[geom]) for geom in geom_ids)
            if not any(part in descendants for part in bodies):
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            contacts.append({'geoms': [model.geom(i).name for i in geom_ids],
                'bodies': [model.body(i).name for i in bodies], 'distance_m': float(contact.dist),
                'normal_force_n': float(force[0])})
        contact_evidence = {} if os.environ.get('AST_AGENT_INFO_ABLATION', '').strip() else {
            'contact_count': len(contacts), 'contacts': contacts[:20],
            'contacts_omitted': max(0, len(contacts) - 20)}
        return {'scope': 'speculative_only', 'state': checkpoint['state'], 'name': name,
            'position': data.xpos[body].tolist(), 'rotation': data.xmat[body].reshape(3,3).tolist(),
            **contact_evidence,
            'joints': [{'name': model.joint(i).name, 'type': 'slide' if int(model.jnt_type[i]) == 2 else 'hinge',
                'body_name': model.body(int(model.jnt_bodyid[i])).name, 'limited': bool(model.jnt_limited[i]),
                'position': float(data.qpos[model.jnt_qposadr[i]]), 'range': model.jnt_range[i].tolist(),
                'axis_world': data.xaxis[i].tolist(), 'anchor_world': data.xanchor[i].tolist()}
                for i in range(model.njnt) if int(model.jnt_type[i]) in (2,3)],
            'geoms': [{'name': model.geom(i).name, 'position': data.geom_xpos[i].tolist(),
                'rotation': data.geom_xmat[i].reshape(3,3).tolist(), 'size': model.geom_size[i].tolist(),
                'collision': bool(model.geom_contype[i] or model.geom_conaffinity[i])}
                for i in range(model.ngeom) if int(model.geom_bodyid[i]) in descendants]}

    def _candidate_signature(self, program, contacts=(), *, require_grasp=False, grasp_contacts=None):
        context = {'generation': self.generation, 'program': program,
                   'contacts': sorted(contacts), 'require_grasp': require_grasp,
                   'grasp_contacts': sorted(grasp_contacts or ())}
        digest = hashlib.sha256(json.dumps(context, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode())
        for value in (getattr(self, 'snapshot', None), getattr(self, 'gripper_snapshot', None)):
            if value is not None:
                digest.update(np.asarray(value).tobytes())
        digest.update(repr(getattr(self, 'native_task_state', None)).encode())
        return digest.hexdigest()

    def _remember_rejected_path(self, program, checked, contacts=(), **context):
        with self.lock:
            return self._remember_rejected_path_locked(program, checked, contacts, **context)

    def _remember_rejected_path_locked(self, program, checked, contacts=(), **context):
        """Store compact physics feedback for the next planning turn."""
        if not program or 'cancel' in str(checked.get('error', '')).lower():
            return
        signature = self._candidate_signature(program, contacts, **context)
        diagnostic = checked.get('path_diagnostic') or {}
        predicate_only = checked.get('failure_stage') == 'native_predicate'
        # Ordinary scene contacts (e.g. a cabinet's feet on the floor) are
        # not evidence of a blocker. Preserve only pairs identified as such.
        blocking = list(checked.get('geoms', []))
        for pair in diagnostic.get('blocking_contacts', []):
            blocking.extend(pair.get('bodies', []))
            blocking.extend(pair.get('geoms', []))
        step = checked.get('step')
        summary = {
            "signature": signature,
            "error": checked.get('error'), "step": step, "segment": diagnostic.get('segment'),
            "blocking": list(dict.fromkeys(blocking))[:8],
            "guidance": checked.get('replan') or diagnostic.get('guidance'),
        }
        if checked.get('access_recovery'):
            summary['access_recovery'] = checked['access_recovery']
        if predicate_only:
            summary.update(failure_stage='native_predicate', predicate_feedback=checked.get('predicate_feedback'))
        elif type(step) is int and 0 <= step < len(program):
            summary['failed_target'] = program[step].get('position_world')
        # A changed suffix cannot fix a deterministic failure in an identical
        # dynamic prefix. Do not infer this from a sampled IK path or retiming.
        if (not predicate_only and type(step) is int and 0 <= step < len(program)
                and checked.get('state_scope') == 'independent_preflight_copy'
                and not checked.get('harness_repair')):
            summary['failed_prefix_steps'] = step+1
            summary['failed_prefix_signature'] = self._candidate_signature(program[:step+1], contacts, **context)
        if signature in self.rejected_path_signatures:
            return
        self.rejected_paths.append(summary)
        self.rejected_path_signatures = {item['signature'] for item in self.rejected_paths}
        self.last_path_diagnostic = summary

    def _repeated_path_feedback(self, program, contacts=(), **context):
        signature = self._candidate_signature(program, contacts, **context)
        with self.lock:
            if signature not in self.rejected_path_signatures:
                for failure in self.rejected_paths:
                    count = failure.get('failed_prefix_steps', 0)
                    if count and count <= len(program) and failure['failed_prefix_signature'] == self._candidate_signature(
                            program[:count], contacts, **context):
                        return {'passed': False, 'state_scope': 'planning_memory',
                            'error': 'Identical dynamic prefix already failed; changing only its suffix cannot repair it',
                            'step': count-1, 'repeated_signature': failure['signature'],
                            'replan': 'Revise at or before the measured failing segment or resume an earlier checkpoint.'}
                return None
            failure = next((f for f in self.rejected_paths if f['signature'] == signature), {})
            if failure.get('failure_stage') == 'native_predicate':
                return {'passed': False, 'state_scope': 'planning_memory', 'repeated_signature': signature,
                        'error': failure['error'], 'failure_stage': 'native_predicate',
                        'predicate_feedback': failure['predicate_feedback'],
                        'replan': 'This complete tape was physically legal but did not finish the task. '
                                  'Continue from a measured checkpoint in your own lane; change only the '
                                  'unfinished suffix, then recertify. Do not repeat this tape unchanged.'}
        return {
            "passed": False,
            "error": "Candidate path was already rejected by native preflight",
            "replan": (
                "This exact approach/corridor already failed in an independent "
                "physics copy. Choose a materially different approach side, "
                "intermediate waypoint, or clearance; do not repeat it."
            ),
            "repeated_signature": signature,
            "state_scope": "planning_memory",
        }

    def _compile_manipulation(self, arguments, state, checkpoint=None):
        """Expand a model-authored fixture primitive into a continuous program.

        The Agent chooses the entity, offsets, orientation, pull axis and
        distance. The harness only performs generic geometry lookup, timing and
        validation; it does not contain a task-specific drawer or door path.
        """
        body_name = str(arguments["body_name"]).strip()
        geom_name = str(arguments["geom_name"]).strip()
        entity = self._checkpoint_entity(checkpoint, body_name) if checkpoint else self._entity(body_name)
        if entity.get("error"):
            raise ValueError(f"Unknown body: {body_name}")
        geoms = [geom for geom in entity.get("geoms", [])
                 if geom.get("name") == geom_name]
        if not geoms:
            raise ValueError(f"Unknown manipulation geometry: {geom_name}")
        geom = geoms[0]
        center = np.asarray(geom["position"], dtype=float)
        approach_offset = np.asarray(arguments["approach_offset_world"], dtype=float)
        contact_offset = np.asarray(arguments["contact_offset_world"], dtype=float)
        pull_axis = np.asarray(arguments["pull_axis_world"], dtype=float)
        rotation = np.asarray(arguments["rotation_world"], dtype=float)
        distance = float(arguments["pull_distance_m"])
        if (center.shape != (3,) or approach_offset.shape != (3,)
                or contact_offset.shape != (3,) or pull_axis.shape != (3,)
                or rotation.shape != (3, 3) or not np.isfinite(center).all()
                or not np.isfinite(approach_offset).all()
                or not np.isfinite(contact_offset).all()
                or not np.isfinite(pull_axis).all()
                or not np.isfinite(rotation).all()
                or not np.isfinite(distance) or distance < 0 or distance > .6):
            raise ValueError("Invalid manipulation geometry or distance")
        axis_norm = float(np.linalg.norm(pull_axis))
        if axis_norm < 1e-8:
            raise ValueError("pull_axis_world must be non-zero")
        if arguments["gripper"] not in (-1, 1):
            raise ValueError("Invalid manipulation gripper")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=.002) or np.linalg.det(rotation) <= 0:
            raise ValueError("Rotation must be close to a proper orthonormal matrix")
        # The primitive's offsets are expressed for the measured pad center.
        # Native OSC targets are the robot EEF/palm site, so convert through
        # the current palm-to-pad transform. This is generic across grasping
        # and articulated-fixture manipulation; it is not a task trajectory.
        pad_offset = pad_offset_for_rotation(state, rotation)
        approach = center + approach_offset - pad_offset
        contact = center + contact_offset - pad_offset
        pull_end = contact + pull_axis / axis_norm * distance
        # Keep the approach open, close only after reaching the selected
        # contact pose, then pull while preserving the same grasp orientation.
        rows = {
            "rationale": arguments["rationale"],
            "contact_body_names": [body_name],
            "waypoints": [
                {"position_world": approach.tolist(), "rotation_world": rotation.tolist(),
                 "gripper": -1, "steps": 18, "stage": "approach"},
                {"position_world": contact.tolist(), "rotation_world": rotation.tolist(),
                 "gripper": -1, "steps": 14, "stage": "contact"},
                {"position_world": contact.tolist(), "rotation_world": rotation.tolist(),
                 "gripper": int(arguments["gripper"]), "steps": 14, "stage": "grasp"},
                {"position_world": pull_end.tolist(), "rotation_world": rotation.tolist(),
                 "gripper": int(arguments["gripper"]), "steps": 38, "stage": "manipulate"},
            ],
        }
        program, timing = compile_trajectory(rows, state, state["gripper_opening_m"])
        return program, [body_name], timing

    def _compile_pick_place(self, arguments, state, checkpoint=None):
        """Compile a task-agnostic object transfer from measured geometry."""
        object_name = str(arguments["object_body_name"]).strip()
        target_name = str(arguments["target_body_name"]).strip()
        object_entity = self._checkpoint_entity(checkpoint, object_name) if checkpoint else self._entity(object_name)
        target_entity = self._checkpoint_entity(checkpoint, target_name) if checkpoint else self._entity(target_name)
        if object_entity.get("error"):
            raise ValueError(f"Unknown object body: {object_name}")
        if target_entity.get("error"):
            raise ValueError(f"Unknown target body: {target_name}")
        return compile_pick_place(
            arguments, state, object_entity, target_entity,
            state["gripper_opening_m"],
            frequency=float(getattr(getattr(self, "env", None), "control_freq", 20)),
        )

    def _pick_place_reachable_approaches(self, arguments, state, limit=4):
        """Return measured, kinematically reachable approach hints near an object.

        This is a generic recovery hint, not an execution policy or a safety
        certificate. Candidates receive joint-limited IK and static collision
        screening only; the complete authored route must still pass native
        dynamics and the RoboCasa success predicate before any live action.
        """
        try:
            object_name = str(arguments["object_body_name"]).strip()
            rotation = np.asarray(arguments["rotation_world"], dtype=float)
            if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
                return []
            snapshot = np.asarray(self.snapshot, dtype=np.float64)
            cache_key = hashlib.sha256(
                snapshot.tobytes() + json.dumps(
                    [object_name, rotation.tolist(), int(limit)], separators=(",", ":"),
                    allow_nan=False).encode()
            ).hexdigest()
            owner = getattr(self, "planning_owner", self)
            with owner.lock:
                cached = owner.approach_hint_cache.get(cache_key)
                if cached is not None:
                    owner.approach_hint_cache_hits += 1
                    return copy.deepcopy(cached[:limit])

            object_entity = self._entity(object_name)
            geoms = [
                geom for geom in object_entity.get("geoms", [])
                if isinstance(geom, dict) and geom.get("collision")
            ]
            if not geoms:
                geoms = [
                    geom for geom in object_entity.get("geoms", [])
                    if isinstance(geom, dict) and geom.get("position") is not None
                ]
            points = np.asarray([geom["position"] for geom in geoms], dtype=float)
            sizes = np.asarray([
                np.abs(np.asarray(geom.get("size", [0., 0., 0.]), dtype=float))
                for geom in geoms
            ], dtype=float)
            if points.ndim != 2 or points.shape[1] != 3:
                return []
            center = (np.min(points - sizes, axis=0)
                      + np.max(points + sizes, axis=0)) / 2.
            extent = np.max(sizes, axis=0)
            radius = float(np.clip(max(.24, 4. * float(np.max(extent))), .24, .42))
            pad_offset = pad_offset_for_rotation(state, rotation)
            # Lateral approaches are attempted before vertical ones because
            # they often avoid shelves/overhead fixtures while preserving the
            # same grasp orientation. The order is fixed and task agnostic.
            offsets = [
                [-radius, 0., -.10], [radius, 0., -.10],
                [0., -radius, -.10], [0., radius, -.10],
                [-radius, 0., .10], [radius, 0., .10],
                [0., -radius, .10], [0., radius, .10],
                [0., 0., .22], [0., 0., -.18],
            ]
            result = []
            for offset in offsets:
                approach_offset = np.asarray(offset, dtype=float)
                pose = center + approach_offset - pad_offset
                probe_args = {
                    "waypoints": [{
                        "position_world": pose.tolist(),
                        "rotation_world": rotation.tolist(),
                        "gripper": -1,
                        "steps": 60,
                        "stage": "approach",
                    }],
                }
                try:
                    validate_program(probe_args)
                    program, timing = compile_trajectory(
                        probe_args, state, state["gripper_opening_m"])
                    started = time.monotonic()
                    checked = screen_free_motion(
                        self.env, program,
                        cancelled=self.stop_event.is_set,
                        snapshot=snapshot)
                    elapsed = time.monotonic() - started
                    with owner.lock:
                        owner.kinematic_check_count += 1
                        owner.kinematic_check_seconds += elapsed
                except (KeyError, TypeError, ValueError, RuntimeError):
                    continue
                if checked.get("passed"):
                    result.append({
                        "position_world": pose.tolist(),
                        "approach_offset_world": approach_offset.tolist(),
                        "distance_from_object_m": round(
                            float(np.linalg.norm(approach_offset)), 4),
                    })
                    if len(result) >= limit:
                        break
            with owner.lock:
                owner.approach_hint_cache[cache_key] = copy.deepcopy(result)
                while len(owner.approach_hint_cache) > 32:
                    owner.approach_hint_cache.pop(next(iter(owner.approach_hint_cache)))
            return result
        except (KeyError, TypeError, ValueError, RuntimeError):
            return []

    def _manipulation_reachable_approaches(self, arguments, state, limit=4, *, checkpoint=None,
                                          orientation_hints=False):
        """Screen generic, measured fixture approaches without task actions."""
        try:
            body_name = str(arguments["body_name"]).strip()
            geom_name = str(arguments["geom_name"]).strip()
            rotation = np.asarray(arguments["rotation_world"], dtype=float)
            if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
                return []
            snapshot = np.asarray(checkpoint['physical']['integration'] if checkpoint else self.snapshot, dtype=np.float64)
            cache_key = hashlib.sha256(
                snapshot.tobytes() + json.dumps(
                    ["fixture", body_name, geom_name, rotation.tolist(), int(limit),orientation_hints,
                     state.get('gripper_geometry',[]),state.get('eef_position'),state.get('eef_rotation')],
                    separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            owner = getattr(self, "planning_owner", self)
            with owner.lock:
                cached = owner.approach_hint_cache.get(cache_key)
                if cached is not None:
                    owner.approach_hint_cache_hits += 1
                    return copy.deepcopy(cached[:limit])

            entity = self._checkpoint_entity(checkpoint,body_name) if checkpoint else self._entity(body_name)
            geom = next((item for item in entity.get("geoms", [])
                         if item.get("name") == geom_name), None)
            if entity.get("error") or not geom:
                return []
            center = np.asarray(geom.get("position"), dtype=float)
            size = np.abs(np.asarray(geom.get("size", [0., 0., 0.]), dtype=float))
            if (center.shape != (3,) or size.shape != (3,)
                    or not np.isfinite(center).all() or not np.isfinite(size).all()):
                return []

            constraints = state.get("routing_constraints", {})
            directions = constraints.get("approach_directions", {})
            measured = directions.get(f"{body_name}:{geom_name}", [])
            options = [item for item in measured if isinstance(item, dict)
                       and not item.get("blocked")
                       and item.get("approach_position_world") is not None]
            if not options:
                clearance = max(.12, float(constraints.get("tool_clearance_m", .08)) + .04)
                radius = float(np.linalg.norm(size)) + clearance
                options = [{"axis_world": axis,
                            "approach_position_world": (center + np.asarray(axis) * radius).tolist()}
                           for axis in ([1., 0., 0.], [-1., 0., 0.],
                                        [0., 1., 0.], [0., -1., 0.],
                                        [0., 0., 1.], [0., 0., -1.])]

            result = []
            choices=[(option,rotation) for option in options[:6]]
            if orientation_hints:
                from scipy.spatial.transform import Rotation
                # Palm->pads defines the physical approach axis; EEF->pads is
                # only the small position offset and may point the other way.
                summary=next((g for g in reversed(state.get('gripper_geometry',[]))
                              if g.get('palm_to_pad_world') is not None),None)
                pad=(rotation@np.asarray(state['eef_rotation']).T@np.asarray(summary['palm_to_pad_world'])
                     if summary else np.zeros(3))
                if np.linalg.norm(pad)>1e-8:
                    for option in options[:6]:
                        axis=np.asarray(option['axis_world'],dtype=float)
                        if np.linalg.norm(axis)<1e-8:continue
                        # Point measured palm->pad toward the selected surface.
                        aligned,_=Rotation.align_vectors([-axis/np.linalg.norm(axis)],[pad/np.linalg.norm(pad)])
                        choices.append((option,aligned.as_matrix()@rotation))
            for option, candidate_rotation in choices:
                if self.stop_event.is_set():break
                approach_point = np.asarray(option["approach_position_world"], dtype=float)
                axis = np.asarray(option.get("axis_world", [0., 0., 0.]), dtype=float)
                if (approach_point.shape != (3,) or axis.shape != (3,)
                        or not np.isfinite(approach_point).all()
                        or not np.isfinite(axis).all()):
                    continue
                offset = approach_point - center
                pad_offset=pad_offset_for_rotation(state,candidate_rotation)
                pose = center + offset - pad_offset
                probe_args = {"rationale": "measured fixture approach probe",
                              "contact_body_names": [],
                              "waypoints": [{"position_world": pose.tolist(),
                                  "rotation_world": candidate_rotation.tolist(), "gripper": -1,
                                  "steps": 60, "stage": "approach"}]}
                try:
                    validate_program(probe_args)
                    program, _ = compile_trajectory(
                        probe_args, state, float(state["gripper_opening_m"]))
                    started = time.monotonic()
                    checked = screen_free_motion(
                        self.probe if checkpoint else self.env, program, cancelled=self.stop_event.is_set,
                        snapshot=snapshot)
                    elapsed = time.monotonic() - started
                    with owner.lock:
                        owner.kinematic_check_count += 1
                        owner.kinematic_check_seconds += elapsed
                except (KeyError, TypeError, ValueError, RuntimeError):
                    continue
                if checked.get("passed"):
                    result.append({"approach_offset_world": offset.tolist(),
                                   "approach_position_world": pose.tolist(),
                                   "axis_world": axis.tolist(),
                                   **({'orientation':{'reference':'world','rotvec_rad':Rotation.from_matrix(candidate_rotation).as_rotvec().tolist()},
                                       'scope':'checkpoint' if checkpoint else 'initial_frozen_state',
                                       'contactVerified':False} if orientation_hints else {}),
                                   "clearance_m": round(float(np.linalg.norm(offset)), 4)})
                    if len(result) >= limit:
                        break
            with owner.lock:
                owner.approach_hint_cache[cache_key] = copy.deepcopy(result)
                while len(owner.approach_hint_cache) > 32:
                    owner.approach_hint_cache.pop(next(iter(owner.approach_hint_cache)))
            return result
        except (KeyError, TypeError, ValueError, RuntimeError):
            return []

    def _augment_manipulation_feedback(self, arguments, state, checked, *, checkpoint=None,
                                      orientation_hints=False):
        """Offer reachable fixture approaches after a rejected contact prefix."""
        if not isinstance(checked, dict) or checked.get("passed") or checked.get('failure_stage') == 'native_predicate':
            return checked
        diagnostic = checked.get("path_diagnostic") or {}
        segment = diagnostic.get("segment") or checked.get("segment") or {}
        stage = segment.get("stage")
        error = str(checked.get("error", ""))
        approach_failure = (
            stage in (None, "approach", "contact")
            or error.startswith(("Free-motion IK", "Whole-robot collision in free-motion IK"))
            or error == "No finger contact with intended manipulation body"
        )
        if not approach_failure or error in {"Execution cancelled"}:
            return checked
        candidates = self._manipulation_reachable_approaches(arguments, state,
            checkpoint=checkpoint,orientation_hints=orientation_hints)
        if not candidates:
            return checked
        return {
            **checked,
            "reachable_approaches": candidates,
            "replan": (
                "The complete fixture operation was rejected before or at contact. "
                "These measured offsets passed joint-limited IK and static collision "
                "screening only; they do not prove contact or task success. Choose a "
                "different reachable_approaches offset and, when supplied, orientation; preserve the measured target "
                "geometry, then validate the complete operation again."
            ),
        }

    def _augment_pick_place_feedback(self, arguments, state, checked):
        """Add bounded generic approach hints after a failed transfer."""
        if not isinstance(checked, dict) or checked.get("passed") or checked.get('failure_stage') == 'native_predicate':
            return checked
        if checked.get("error") in {"Execution cancelled"}:
            return checked
        diagnostic = checked.get("path_diagnostic") or {}
        segment = diagnostic.get("segment") or {}
        # Candidate probing is useful only when the approach itself was
        # rejected.  Once contact, grasp, transport, or placement has passed,
        # probing fresh approaches wastes several native preflight copies and
        # can mislead the Agent into abandoning valid progress.
        if segment.get("stage") not in {None, "approach", "contact"}:
            return checked
        candidates = self._pick_place_reachable_approaches(arguments, state)
        if candidates:
            checked = dict(checked)
            checked["reachable_approaches"] = candidates
            checked["replan"] = (
                "The complete transfer was rejected by native preflight. "
                "These measured approach poses passed joint-limited IK and static "
                "collision screening only; they are not dynamic-safety or success "
                "certificates. Choose one by copying its approach_offset_world "
                "into a new run_pick_place call, then re-evaluate the full transfer."
            )
        return checked

    @staticmethod
    def _semantic_names(value):
        """Collect bounded semantic entity names from arbitrary task metadata."""
        names = set()
        if isinstance(value, str) and value.strip():
            names.add(value.strip())
        elif isinstance(value, dict):
            for child in value.values():
                names.update(LocalTaskRuntime._semantic_names(child))
        elif isinstance(value, (list, tuple)):
            for child in value:
                names.update(LocalTaskRuntime._semantic_names(child))
        return names

    @staticmethod
    def _related_name(name, semantic_names):
        name = str(name)
        return any(
            name == target or name.startswith(target + "_")
            for target in semantic_names
        )

    @staticmethod
    def _agent_feedback_state(state):
        """Keep model feedback bounded while retaining execution evidence.

        The full privileged snapshot is kept by the runtime and written to the
        episode. Sending the entire scene, contact list, and joint table back
        on every Responses turn causes the prompt to grow without helping the
        next trajectory decision; exact geometry remains available through
        inspect_entity.
        """
        keep = (
            "sim_time", "eef_position", "eef_rotation", "native_success",
            "success_predicate", "task_semantics", "gripper_opening_m", "native_task_state",
            "last_commanded_target", "control", "collision_envelopes",
            "routing_constraints", "tracked_entities", "task_geometry", "grasp_observations",
            "gripper_geometry", "joints", "rejected_paths",
            "last_path_diagnostic", "recovery_feedback",
        )
        result = {key: state[key] for key in keep if key in state}
        target_values = LocalTaskRuntime._semantic_names(
            result.get("task_semantics") or {})
        task_geometry_names = {
            str(name) for name in (result.get("task_geometry") or {})
        }

        def is_task_body(name):
            return (LocalTaskRuntime._related_name(name, target_values)
                    or str(name) in task_geometry_names)
        # Collision envelopes are a routing index, not the authoritative
        # geometry record.  The previous payload repeated every collision geom
        # position and size on every tool result (over 30 KB for a kitchen),
        # which made each replanning request needlessly slow and caused long
        # native holds while the model was waiting.  Keep measured bounds and
        # the exact body name here; inspect_entity remains the source of truth
        # for detailed geometry before the Agent authors a path.
        envelopes = result.get("collision_envelopes")
        if isinstance(envelopes, list):
            compact = []
            for item in envelopes:
                if not isinstance(item, dict):
                    continue
                entry = {
                    "name": item.get("name"),
                    "center": item.get("center"),
                    "bounds_min": item.get("bounds_min"),
                    "bounds_max": item.get("bounds_max"),
                }
                for key in ("inflated_bounds_min", "inflated_bounds_max", "clearance_m"):
                    if item.get(key) is not None:
                        entry[key] = item[key]
                compact.append(entry)
            eef = np.asarray(result.get("eef_position", [0, 0, 0]), dtype=float)
            for item in compact:
                if item.get("inflated_bounds_min") is None:
                    continue
                try:
                    center = np.asarray(item.get("center"), dtype=float)
                    item["eef_to_center_m"] = round(float(np.linalg.norm(center - eef)), 4)
                except (TypeError, ValueError):
                    pass
            def rank(item):
                raw_name = str(item.get("name", ""))
                target = LocalTaskRuntime._related_name(raw_name, target_values)
                geometry_target = raw_name in task_geometry_names
                try:
                    distance = float(np.linalg.norm(
                        np.asarray(item.get("center", [0, 0, 0]), dtype=float) - eef))
                except (TypeError, ValueError):
                    distance = 1e9
                return (0 if target else 1 if geometry_target else 2, distance)
            compact.sort(key=rank)
            result["collision_envelope_count"] = len(compact)
            result["collision_envelopes"] = compact[:8]
        routing = result.get("routing_constraints")
        if isinstance(routing, dict):
            bounded_routing = {
                key: value for key, value in routing.items()
                if key != "approach_directions"
            }
            directions = routing.get("approach_directions")
            if isinstance(directions, dict):
                selected = {}
                for key, value in directions.items():
                    body = key.split(":", 1)[0]
                    if (LocalTaskRuntime._related_name(body, target_values)
                            or body in task_geometry_names):
                        # The routing table is measured evidence, not a
                        # trajectory. Keep only the fields needed to choose
                        # an approach side. The original payload repeated
                        # six full options for every geom (including long
                        # blocker lists) and made the first Responses request
                        # needlessly large on articulated kitchen scenes.
                        compact_options = []
                        for option in value if isinstance(value, list) else []:
                            if not isinstance(option, dict):
                                continue
                            compact_options.append({
                                "axis_world": option.get("axis_world"),
                                "approach_position_world": option.get(
                                    "approach_position_world"),
                                "blocked": bool(option.get("blocked")),
                                "blocked_by": list(option.get("blocked_by", []))[:2],
                            })
                        selected[key] = compact_options
                bounded_routing["approach_directions"] = dict(
                    list(selected.items())[:8])
            result["routing_constraints"] = bounded_routing
        # The pads and grasp metrics are useful for manipulation, but visual
        # finger meshes and rotation matrices are not needed in every turn.
        # Preserve measured pad positions and the closing axis so the Agent
        # can align a grasp without flooding the context.
        geometry = result.get("gripper_geometry")
        if isinstance(geometry, list):
            # Only the active right-hand geometry is actionable.  The other
            # entries are empty placeholders emitted by RoboCasa and add
            # tokens without changing a control decision.
            item = next(
                (item for item in reversed(geometry)
                 if isinstance(item, dict) and item.get("pads")),
                geometry[-1] if geometry else {},
            )
            pads = item.get("pads") if isinstance(item, dict) else []
            result["gripper_geometry"] = [{
                "pads": [
                    {"name": pad.get("name"), "side": pad.get("side"),
                     "position": pad.get("position")}
                    for pad in pads if isinstance(pad, dict)
                ],
                "pad_span_m": item.get("pad_span_m"),
                "closing_axis_world": item.get("closing_axis_world"),
                "hand_position": item.get("hand_position"),
                "pad_center": item.get("pad_center"),
                "palm_to_pad_world": item.get("palm_to_pad_world"),
                "eef_to_pad_world": item.get("eef_to_pad_world"),
            }]
        joints = result.get("joints")
        if isinstance(joints, list):
            result['joints'] = LocalTaskRuntime._planning_joints(state)
        native_state = result.get('native_task_state')
        if isinstance(native_state, dict) and target_values:
            result['native_task_state'] = {**native_state,'fixtures':{
                k:v for k,v in native_state.get('fixtures',{}).items() if is_task_body(k)}}
        if "contacts" in state:
            result["contacts"] = state["contacts"][:4]
        if isinstance(result.get("rejected_paths"), list):
            result["rejected_paths"] = result["rejected_paths"][-4:]

        # The initial snapshot contains exact geometry, but repeating every
        # descendant body and every mesh on each tool response makes a single
        # replan request tens of thousands of tokens. Keep only target
        # descendants and a compact collision representation.
        task_geometry = result.get("task_geometry")
        if isinstance(task_geometry, dict):
            compact_geometry = {}
            for name, entity in list(task_geometry.items())[:16]:
                geoms = entity.get("geoms", []) if isinstance(entity, dict) else []
                selected = [
                    {
                        "name": geom.get("name"),
                        "position": geom.get("position"),
                        "size": geom.get("size"),
                        "collision": geom.get("collision"),
                    }
                    for geom in geoms
                    if isinstance(geom, dict)
                ][:16]
                compact_geometry[name] = {
                    "position": entity.get("position"),
                    "geoms": selected,
                }
            result["task_geometry"] = compact_geometry

        tracked = result.get("tracked_entities")
        if isinstance(tracked, dict):
            result["tracked_entities"] = {
                name: value for name, value in tracked.items()
                if is_task_body(name)
            }
        grasp = result.get("grasp_observations")
        if isinstance(grasp, dict):
            result["grasp_observations"] = {
                name: value for name, value in grasp.items()
                if is_task_body(name)
            }
        return result

    @staticmethod
    def _agent_progress_state(state):
        """Return only live progress after a tool action.

        The initial privileged snapshot already remains in the Responses
        conversation. Repeating geometry, envelopes, and body tables after
        every preflight rejection is both expensive and rarely useful. Keep
        the measured robot pose, target joint progress, grasp evidence and
        compact contact list so the next program is based on fresh state.
        """
        result = LocalTaskRuntime._agent_feedback_state(state)
        for key in ("collision_envelopes", "tracked_entities", "task_geometry",
                    "available_body_names", "body_name_count", "omitted_body_names"):
            result.pop(key, None)
        return result

    def _finish_control_step(self, writer, action, qpos_before, item, hold,
                             execution_started, live_step, *, fault=None):
        """Commit the already-stepped control boundary before recovery/finalization."""
        robot = self.env.robots[0]
        joint_positions = robot._ref_joint_pos_indexes
        gripper_positions = robot._ref_gripper_joint_pos_indexes["right"]
        robot_positions = np.concatenate((joint_positions, gripper_positions)).astype(int)
        dynamic = bool(np.max(np.abs(
            self.env.sim.data.qpos[robot_positions] - qpos_before[robot_positions])) > 1e-4)
        self._append(writer, "actions/dynamic", dynamic)
        self.dynamic_action_samples += int(dynamic)
        self.steps += 1
        self.env.sim.forward()
        if item and "base_velocity" in item:
            site = robot.eef_site_id["right"]
            hold = AgentTarget(self.env.sim.data.site_xpos[site].copy(),
                               self.env.sim.data.site_xmat[site].reshape(3, 3).copy(),
                               item['gripper'])
        self.last_target = {"position_world": hold.position_world.tolist(),
                            "rotation_world": hold.rotation_world.tolist(), "gripper": hold.gripper}
        native_success = bool(self.env._check_success())
        self.native_success = native_success
        if self.steps % (4 if writer.attrs.get('schema') == 'synreal-local-native/3'
                         else self.camera_render_stride) == 0:
            live_step['substage'] = 'render'
            self._render(main=True)
        if self.steps % 100 == 0:
            self._save_receipt()
        record_started = time.monotonic()
        live_step['substage'] = 'record_observation'
        self._record_observation(writer)
        self.record_seconds += time.monotonic() - record_started
        self.execution_wall_seconds += time.monotonic() - execution_started
        segment_event = self.execution_segments[-1]
        segment_event.update(endStep=self.steps, finishedAtUnix=time.time())
        segment_event['controlSteps'] += 1
        segment_event['processingSeconds'] += time.monotonic() - execution_started
        if fault is None:
            live_step['substage'] = 'contact_feedback_after'
            self.contact_feedback.after(item)
            status = 'ok'
        else:
            status = 'error'
        if fault is not None:
            live_step['substage'] = fault['substage']
        self.trace.emit('control_end', status=status,
            **{k:v for k,v in live_step.items() if k not in ('started','perfBefore','target')},
            durationSeconds=round(time.monotonic()-execution_started, 6),
            timings={k:round(getattr(self,k)-v,6) for k,v in live_step['perfBefore'].items()},
            simTimeAfter=float(self.env.sim.data.time), observationFrame=self.steps,
            nativeSuccess=native_success, action=action,
            fault=fault)
        return hold

    def _request_execution_recovery(self, error, item):
        """Pause capture and let the Agent replan from the measured live state."""
        if self.recovery_count >= self.max_recoveries:
            return False
        self.recovery_count += 1
        self.commands.clear()
        self.replay_samples.clear()
        self.generation += 1
        evidence = dict(getattr(error, 'evidence', {}))
        feedback = {
            'kind': 'execution_recovery',
            'attempt': self.recovery_count,
            'stage': item.get('stage'),
            'segment_index': item.get('segment_index'),
            'error': str(error),
            'evidence': evidence,
            'measured_step': self.steps,
            'instruction': (
                'The carried-object monitor detected a transfer fault. The live state is authoritative. '
                'Do not assume the object is still held or at its prior pose. Reinspect the object, both '
                'finger contacts, and measured relative slip; recover from this state, verify a short lift '
                'before continuing, and do not replay the rejected transfer segment unchanged.'
            ),
        }
        self.recovery_feedback.append(feedback)
        self.recovery_feedback = self.recovery_feedback[-3:]
        self.pending_call = None
        old_client = getattr(self.agent, 'client', None)
        if old_client is not None and callable(getattr(old_client, 'cancel', None)):
            old_client.cancel()
        self.recording_paused = True
        self.recording.update(recordingPaused=True, recoveryCount=self.recovery_count,
            lastRecovery=feedback)
        save_manifest(self.run_dir, self.recording)
        self.trace.emit('recording_paused', reason='execution_recovery',
            recoveryAttempt=self.recovery_count, controlStep=self.steps,
            error=error_evidence(error), feedback=feedback)
        self.trace.emit('agent_replan_requested', recoveryAttempt=self.recovery_count,
            controlStep=self.steps, stage=item.get('stage'), measuredState=self.state)
        self.transfer_monitor = TransferMonitor(self.env)
        self._cache_state()
        with self.lock:
            self.state['recovery_feedback'] = list(self.recovery_feedback)
        return True

    def _resume_recording_after_recovery(self):
        if not self.recording_paused:
            return
        self.recording_paused = False
        self.recording.update(recordingPaused=False, lastRecoveryResumedAtUnix=time.time())
        save_manifest(self.run_dir, self.recording)
        self.trace.emit('recording_resumed', recoveryAttempt=self.recovery_count,
            controlStep=self.steps)

    @classmethod
    def _agent_initial_state(cls, state):
        """Build the bounded privileged snapshot used to start a plan.

        The Agent still has god-view access: it receives the complete task
        semantics and a name index, then obtains exact geometry on demand with
        inspect_entity. Sending every geom, contact, and joint pose in the
        first prompt made each subsequent API request tens of thousands of
        tokens long and delayed replanning.
        """
        result = cls._agent_feedback_state(state)
        result['control'] = {**result.get('control', {}), 'checkpoint_planning': True}
        # Feedback intentionally caps geometry for repeated tool results, but
        # the initial request needs the complete entity index before applying
        # the stricter seed cap below. Restore the cached task geometry here;
        # no live MuJoCo state is read and the resulting seed is still bounded.
        if isinstance(state.get("task_geometry"), dict):
            result["task_geometry"] = state["task_geometry"]
        # The initial request already carries exact task geometry and native
        # joint axes. Do not spend the first model turn on repeated progress
        # telemetry that is only meaningful after a command has run. The full
        # state remains cached in the runtime and is still written to the
        # episode; inspect_entity/observe can return the omitted evidence.
        result.pop("tracked_entities", None)
        result.pop("grasp_observations", None)
        result["contacts"] = result.get("contacts", [])[:4]
        result["collision_envelopes"] = result.get("collision_envelopes", [])[:8]
        bodies = state.get("bodies", [])
        # The compiled kitchen contains hundreds of visual/support bodies.
        # They are useful to the renderer, but sending every name and every
        # joint to the planner makes the first request needlessly large. Keep
        # the exact task bodies and the small set of names that can plausibly
        # be manipulated or inspected; inspect_entity remains authoritative
        # for the full geometry of any selected body.
        semantics = result.get("task_semantics") or {}
        task_names = cls._semantic_names(semantics)
        eef = np.asarray(result.get("eef_position", [0., 0., 0.]), dtype=float)
        geometry_names = {
            str(name) for name in (result.get("task_geometry") or {})
        }
        selected_names = []
        for body in bodies:
            name = body.get("name") if isinstance(body, dict) else None
            if not isinstance(name, str):
                continue
            body_position = np.asarray(
                body.get("position", eef), dtype=float) if isinstance(body, dict) else eef
            near_eef = body_position.shape == (3,) and np.linalg.norm(body_position - eef) <= 1.35
            if (cls._related_name(name, task_names)
                    or name in geometry_names or near_eef):
                selected_names.append(name)
        # Stable ordering helps the Responses prompt cache and bounds worst
        # case kitchen scenes without hiding the task's exact body names.
        result["available_body_names"] = sorted(
            set(selected_names),
            key=lambda name: (
                0 if cls._related_name(name, task_names) else
                1 if name in geometry_names else 2,
                name,
            ),
        )[:32]
        result["body_name_count"] = len(bodies)
        result["omitted_body_names"] = max(
            0, len(bodies) - len(result["available_body_names"]))
        # ``task_geometry`` is built from semantic descendants and can still
        # contain a large articulated kitchen subtree. Keep a small, measured
        # seed for the most actionable entities and expose an index for every
        # omitted entity. The Agent has the exact body name and geom names in
        # that index and can call inspect_entity for any omitted geometry; it
        # never needs the runtime to choose a route on its behalf.
        task_geometry = result.get("task_geometry")
        if isinstance(task_geometry, dict):
            semantic_names = cls._semantic_names(semantics)

            def geometry_rank(item):
                name, entity = item
                direct = name in semantic_names
                related = cls._related_name(name, semantic_names)
                position = np.asarray(
                    entity.get("position", eef), dtype=float
                ) if isinstance(entity, dict) else eef
                try:
                    distance = float(np.linalg.norm(position - eef))
                except (TypeError, ValueError):
                    distance = 1e9
                geoms = entity.get("geoms", []) if isinstance(entity, dict) else []
                collision_count = sum(
                    1 for geom in geoms
                    if isinstance(geom, dict) and geom.get("collision")
                )
                return (
                    0 if direct else 1 if related else 2,
                    distance,
                    -collision_count,
                    name,
                )

            ordered = sorted(task_geometry.items(), key=geometry_rank)
            try:
                configured_limit = int(
                    os.environ.get("AGENT_INITIAL_GEOMETRY_ENTITIES", "12"))
            except (TypeError, ValueError):
                configured_limit = 12
            geometry_limit = max(4, min(configured_limit, 24))
            selected_geometry = {}
            geometry_index = []
            for index, (name, entity) in enumerate(ordered):
                if not isinstance(entity, dict):
                    continue
                geoms = [
                    geom for geom in entity.get("geoms", [])
                    if isinstance(geom, dict)
                ]
                collision_geoms = [
                    geom for geom in geoms if geom.get("collision")
                ]
                # Collision geoms are the useful route/grasp evidence. Keep a
                # few visual/non-collision regions as placement hints, but do
                # not copy an entire fixture subtree into every API request.
                compact_geoms = (collision_geoms + [
                    geom for geom in geoms if not geom.get("collision")
                ])[:8]
                geometry_index.append({
                    "name": name,
                    "position": entity.get("position"),
                    "geom_names": [
                        geom.get("name") for geom in geoms[:16]
                        if geom.get("name")
                    ],
                    "geom_count": len(geoms),
                    "collision_geom_count": len(collision_geoms),
                    "included": index < geometry_limit,
                })
                if index >= geometry_limit:
                    continue
                selected_geometry[name] = {
                    "position": entity.get("position"),
                    "rotation": entity.get("rotation"),
                    "geoms": [{
                        "name": geom.get("name"),
                        "position": geom.get("position"),
                        "size": geom.get("size"),
                        "collision": geom.get("collision"),
                    } for geom in compact_geoms],
                    "geom_count": len(geoms),
                }
            result["task_geometry"] = selected_geometry
            result["task_geometry_index"] = geometry_index
            result["task_geometry_count"] = len(geometry_index)
            result["omitted_task_geometry"] = max(
                0, len(geometry_index) - len(selected_geometry))
        # Exact obstacle geometry is available through inspect_entity. Keep a
        # small routing index in the first prompt instead of repeating every
        # kitchen envelope before the Agent has identified its route.
        result["collision_envelopes"] = result.get("collision_envelopes", [])[:8]
        result["contacts"] = state.get("contacts", [])[:4]
        result["rejected_paths"] = result.get("rejected_paths", [])[-4:]
        # The six-ray table duplicates every task geom plus blocker-name
        # lists. Exact task geometry and measured collision envelopes are
        # already in this snapshot; the full ray table can be requested with
        # observe if a particular route is ambiguous.
        routing = result.get("routing_constraints")
        if isinstance(routing, dict):
            directions = routing.get("approach_directions")
            bounded_directions = {}
            if isinstance(directions, dict):
                for key, options in directions.items():
                    options = [item for item in options if isinstance(item, dict)]
                    unblocked = [item for item in options if not item.get("blocked")]
                    selected = (unblocked or options)[:3]
                    if selected:
                        bounded_directions[key] = selected
                    if len(bounded_directions) >= 8:
                        break
            result["routing_constraints"] = {
                **{key: value for key, value in routing.items()
                   if key != "approach_directions"},
                "approach_directions": bounded_directions,
            }
        result['joints'] = cls._planning_joints(state)
        return result

    @classmethod
    def _planning_joints(cls, state):
        names = cls._semantic_names(state.get('task_semantics') or {})
        names.update(state.get('task_geometry') or {})
        joints = [j for j in state.get('joints', []) if isinstance(j, dict)]
        selected = [j for j in joints if cls._related_name(j.get('name', ''), names)
                    or cls._related_name(j.get('body_name', ''), names)]
        if not selected:
            selected = [j for j in joints if not str(j.get('body_name') or j.get('name', '')).startswith(
                ('robot', 'gripper', 'mobilebase'))]
        fields = ('name','position','velocity','range','axis_world','type','body_name','limited',
                  'anchor_world','damping','frictionloss','stiffness','passive_force','bias_force')
        return [{k:j[k] for k in fields if k in j} for j in selected]

    @staticmethod
    def _collision_evidence(env):
        """Expose measured contact geometry after a rejected preflight step."""
        model, data = env.sim.model._model, env.sim.data._data
        contacts = []
        robot_prefixes = ("robot0_", "gripper0_", "mobilebase0_")
        for index, contact in enumerate(data.contact[:data.ncon]):
            geom_ids = (int(contact.geom1), int(contact.geom2))
            names = [model.geom(geom_ids[0]).name, model.geom(geom_ids[1]).name]
            body_names = [
                model.body(int(model.geom_bodyid[geom_id])).name
                for geom_id in geom_ids
            ]
            robot_geom = any(name.startswith(robot_prefixes) for name in body_names)
            contacts.append({
                "geoms": names,
                "bodies": body_names,
                "robot_geom": robot_geom,
                "distance_m": float(contact.dist),
                "positions": [
                    np.asarray(data.geom_xpos[int(contact.geom1)]).tolist(),
                    np.asarray(data.geom_xpos[int(contact.geom2)]).tolist(),
                ],
            })
        return contacts[:12]

    @traced('preflight', result=True)
    def _preflight(self, program, contacts, *, require_grasp=False,
                   grasp_contacts=None, timing=None, candidate_cancel=None, probe_only=False):
        started = time.monotonic()
        try:
            result = self._preflight_impl(
                program, contacts, require_grasp=require_grasp,
                grasp_contacts=grasp_contacts, timing=timing, candidate_cancel=candidate_cancel)
            # One bounded repair only: slow the same authored route, never
            # change its goal/contact choices or relax physical limits.
            if (result.get('error', '').startswith('Target not tracked')
                    and not self.replay_prefix
                    and not self.stop_event.is_set()
                    and not (candidate_cancel and candidate_cancel.is_set())
                    and not any('base_velocity' in p or 'joint_feedback' in p or 'settle_feedback' in p or 'release_watch' in p for p in program)):
                try:
                    slowed = retime_program(program, self.active_checkpoint['state']
                        if self.active_checkpoint else self.state)
                except ValueError:
                    return result
                retimed_timing = None
                if isinstance(timing, dict) and isinstance(timing.get('segments'), list):
                    counts = {}
                    for item in slowed:
                        segment_index = item.get('segment_index')
                        if isinstance(segment_index, int):
                            counts[segment_index] = counts.get(segment_index, 0) + 1
                    segments = []
                    start = 0
                    for index, segment in enumerate(timing['segments']):
                        steps = counts.get(index, 0)
                        if not steps:
                            continue
                        segments.append({**segment, 'start': start, 'steps': steps})
                        start += steps
                    if start == len(slowed):
                        retimed_timing = {**timing, 'steps': len(slowed), 'segments': segments}
                repaired = self._preflight_impl(
                    slowed, contacts, require_grasp=require_grasp,
                    grasp_contacts=grasp_contacts, timing=retimed_timing or timing,
                    candidate_cancel=candidate_cancel)
                repaired['harness_repair'] = {'kind': 'retime', 'factor': 1.5,
                                             'first_error': result['error'], 'passed': repaired['passed']}
                if repaired['passed']:
                    program[:] = slowed
                    if timing is not None:
                        timing.update(steps=len(slowed), retimed=True)
                        if retimed_timing is not None:
                            timing['segments'] = retimed_timing['segments']
                return repaired
            return result
        finally:
            elapsed = time.monotonic() - started
            self.preflight_seconds = getattr(self, "preflight_seconds", 0.0) + elapsed
            self.preflight_count = getattr(self, "preflight_count", 0) + 1

    def _prepare_probe(self, checkpoint):
        if self.probe is None:
            # Use an independently owned MuJoCo model for speculative
            # preflight.  MjSim wraps the supplied model pointer without
            # cloning it; sharing the live renderer's model makes shutdown
            # order dependent and can double-release EGL/MuJoCo state after a
            # cancelled run.  The packaged task XML is deterministic, so the
            # independent model has the same topology and state vector while
            # giving the probe an unambiguous owner.
            probe = (self.env_factory or PackagedRoboCasaEnv)(
                self.directory, images=False)
            probe.reset()
            self.probe = probe
        env = self.probe
        if getattr(self.env, 'reset_identity', None) is not None and env.reset_identity != self.env.reset_identity:
            raise NativeEnvironmentMismatch('Native preflight reset does not match live model identity')
        with self.lock:
            snapshot = self.snapshot.copy()
        mujoco.mj_setState(env.sim.model._model, env.sim.data._data,
                          snapshot, mujoco.mjtState.mjSTATE_INTEGRATION)
        if self.native_task_state is not None:
            env.restore_task_state(self.native_task_state)
        env.sim.forward()
        # mj_forward refreshes derived fields but can overwrite warm-start data.
        mujoco.mj_setState(env.sim.model._model, env.sim.data._data,
                          snapshot, mujoco.mjtState.mjSTATE_INTEGRATION)
        restore_controllers(env, self.controller_snapshot)
        if checkpoint:
            restore_checkpoint(env, checkpoint['physical'])
        elif self.active_checkpoint:
            restore_checkpoint(env, self.active_checkpoint['physical'])
        return env, snapshot

    def _view_rehearsal(self, arguments, checkpoint):
        angles = np.asarray([arguments['azimuth_deg'], arguments['elevation_deg'],
                             arguments['distance_m']], dtype=float)
        if not np.isfinite(angles).all() or not -89 <= angles[1] <= 89 or not .2 <= angles[2] <= 3:
            raise ValueError('Camera angles must be finite, elevation within -89..89 degrees and distance within 0.2..3 m')
        env, _ = self._prepare_probe(checkpoint)
        model, data = env.sim.model._model, env.sim.data._data
        body_name = arguments['body_name']
        if body_name:
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if body < 0:
                raise ValueError('Unknown exact body name: ' + body_name)
            if body == 0:
                raise ValueError('Choose a non-world target body')
            focus = data.xpos[body]
            geoms = TransferMonitor.body_geoms(model, body)
        else:
            site = env.robots[0].eef_site_id['right']
            focus = data.site_xpos[site]
            body = int(model.site_bodyid[site])
            geoms = TransferMonitor.body_geoms(model, body) if body else set()
            if self._topology_cache:
                geoms.update(self._topology_cache[1])
        pixels, visibility = visible_view(model, data, focus, geoms, angles)
        metadata = {'scope': 'independent_rehearsal', 'checkpoint_id': arguments['checkpoint_id'],
                    'focus_body': body_name or 'end_effector', **visibility, 'image_bytes': 0}
        if pixels is None:
            return metadata, None
        image = Image.fromarray(pixels)
        encoded = None
        for quality in (65, 45, 25, 10):
            output = io.BytesIO()
            image.save(output, format='JPEG', quality=quality)
            encoded = output.getvalue()
            if len(encoded) <= 32768:
                break
        if len(encoded) > 32768:
            raise RuntimeError('Rehearsal image could not be encoded within the image budget')
        metadata['image_bytes'] = len(encoded)
        return metadata, 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')

    @traced('preflight_attempt', result=True)
    def _preflight_impl(self, program, contacts, *, require_grasp=False,
                        grasp_contacts=None, timing=None, candidate_cancel=None):
        with self.lock:
            live_eef_position = np.asarray(
                self.state.get("eef_position", [0., 0., 0.]), dtype=float).tolist()
        env, snapshot = self._prepare_probe(self.active_checkpoint)
        def cancelled():
            return self.stop_event.is_set() or (candidate_cancel is not None and candidate_cancel.is_set())

        with (self.trace.span('kinematic_screen',planner=getattr(self,'planner_lane',None),
              planningRound=self.planning_rounds,controlSteps=len(program)) if self.trace else nullcontext()):
            screened = screen_free_motion(env, program, cancelled=cancelled)
        if not screened['passed']:
            advice = access_recovery(env.sim.model._model, screened,
                                     self.state.get('control', {}).get('mobile_base_available'))
            if advice:
                screened['access_recovery'] = advice
            if getattr(self, 'capture_samples', False) and not self.replay_prefix and not cancelled():
                cp = self.active_checkpoint
                started = time.monotonic()
                hints = screened_detours(env, program, screened, cp['state'] if cp else self.state,
                    cp['physical']['integration'] if cp else snapshot, cancelled)
                if hints is not None:
                    screened['detours'] = hints
                    if self.trace:
                        self.trace.emit('kinematic_detours', planner=getattr(self, 'planner_lane', None),
                            trials=hints['trials'], options=len(hints['waypoints_options']),
                            stagingOnly=bool(hints.get('staging_only_waypoints')),
                            durationSeconds=round(time.monotonic() - started, 6))
            return {**screened, 'state_scope': 'independent_kinematic_copy'}
        start_alternate = getattr(self, 'on_dynamics_start', None)
        if start_alternate and getattr(self, 'capture_samples', False):
            start_alternate()
        bridge = RoboCasaRuntimeBridge(env)
        executor = RobotActionExecutor(env, source="agent")
        guard = NativePhysicsGuard(env)
        transfer_monitor = TransferMonitor(env)
        contact_feedback = ContactFeedback(env)
        guard.allow(contacts)
        original = env.sim.step2
        def guarded_step():
            if self.stop_event.is_set() or (candidate_cancel is not None and candidate_cancel.is_set()):
                raise RuntimeError('Speculative validation cancelled')
            original()
            guard.check()
        env.sim.step2 = guarded_step
        step = -1
        hold_step = -1
        last_target = None
        saved_checkpoints = []
        samples = []
        capture = getattr(self, 'capture_samples', False)
        observations = GraspObservations(env)
        observe_grasp = (capture and getattr(getattr(self, 'agent', None), 'codex_direct', False)
                         and not os.environ.get('AST_AGENT_INFO_ABLATION', '').strip())
        grasp_contact_seen = False
        closed_seen = False
        grasp_targets = set(grasp_contacts if grasp_contacts is not None else contacts)
        grasp_target_geoms = set()
        if grasp_targets:
            model = env.sim.model._model
            target_ids = set()
            for name in grasp_targets:
                try:
                    target_ids.add(int(model.body(name).id))
                except (KeyError, ValueError):
                    continue
            for index in range(int(model.ngeom)):
                body_id = int(model.geom_bodyid[index])
                current = body_id
                while current:
                    if current in target_ids:
                        grasp_target_geoms.add(index)
                        break
                    current = int(model.body_parentid[current])

        def has_intended_contact():
            """Return whether a gripper collision geom touches an allowed target."""
            for contact in env.sim.data.contact[:env.sim.data.ncon]:
                first, second = int(contact.geom1), int(contact.geom2)
                if ((first in guard.fingers and second in grasp_target_geoms)
                        or (second in guard.fingers and first in grasp_target_geoms)):
                    # MuJoCo contacts at or below a tiny positive margin are
                    # the physical evidence needed here.  Do not infer a
                    # grasp from a closed command or from fixture motion.
                    if float(contact.dist) <= 1e-4:
                        return True
            return False

        def segment_for_step(control_step):
            if not isinstance(timing, dict):
                if 0 <= control_step < len(program):
                    item = program[control_step]
                    return {'index': item.get('segment_index'), 'stage': item.get('stage')}
                return None
            for index, segment in enumerate(timing.get("segments", [])):
                start = int(segment.get("start", 0))
                end = start + int(segment.get("steps", 0))
                if start <= control_step < end:
                    return {
                        "index": index,
                        "start_step": start,
                        "end_step": end,
                        "requested_steps": segment.get("requested_steps"),
                        "stage": segment.get("stage"),
                    }
            return None

        def path_failure(control_step, target_position, error):
            contact = isinstance(error, RobotContactViolation)
            return {
                "event": "native_contact_guard" if contact else "native_step_failure",
                "step": control_step,
                "segment": segment_for_step(control_step),
                "target_position_world": target_position,
                "live_eef_position": live_eef_position,
                "preflight_eef_position": np.asarray(
                    env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]],
                    dtype=float,
                ).tolist(),
                # Report the pair at the triggering native substep, never a
                # nearby support contact coincident with an unrelated failure.
                "blocking_contacts": [error.contact] if contact else [],
            }

        try:
            success_hold_steps = 0
            native_success, predicate_feedback = False, None
            motion_start = None
            for step, item in enumerate(program):
                if self.stop_event.is_set():
                    return {"passed": False, "error": "Execution cancelled"}
                if capture and (not step or item.get('segment_index') != program[step-1].get('segment_index')):
                    if observe_grasp:
                        observations.begin(item)
                    body = item.get('carried_body')
                    motion_start = ((body, env.sim.data.xpos[env.sim.model.body(body).id].copy(),
                        env.sim.data.site_xpos[env.robots[0].eef_site_id['right']].copy()) if body else None)
                resolved = contact_feedback.before(item)
                target = (None if 'base_velocity' in item else
                          AgentTarget(resolved['position_world'], resolved['rotation_world'], resolved['gripper']))
                guard.allow(item.get('contact_body_names', contacts))
                last_target = target
                recorded = self.replay_prefix[step] if step < len(self.replay_prefix) else None
                action = (recorded.replay(env) if recorded else
                          mobile_action(env, item) if target is None else bridge.action(target))
                if capture: samples.append(Sample.step(executor, action))
                else: executor.step(action)
                env.sim.forward()
                if recorded: recorded.check(env, step)
                transfer_monitor.check(item)
                boundary = step + 1 == len(program) or item.get('segment_index') != program[step+1].get('segment_index')
                if boundary:
                    native_success, predicate_feedback = observe_success(env)
                else:
                    native_success, predicate_feedback = bool(env._check_success()), None
                success_hold_steps = success_hold_steps + 1 if native_success else 0
                if item.get("gripper") == 1:
                    closed_seen = True
                if closed_seen and has_intended_contact():
                    grasp_contact_seen = True
                site = env.robots[0].eef_site_id["right"]
                error = float(np.linalg.norm(env.sim.data.site_xpos[site] - target.position_world)) if target is not None else 0.
                if error > NATIVE_PREFLIGHT_TRACKING_M:
                    observations.sample(item.get('stage'), step, rejected=True)
                    return {"passed": False, "error": "Target not tracked by native controller",
                            **contact_feedback.release_result(rejected=True),
                            **observations.feedback(),
                            'checkpoints': saved_checkpoints[-3:],
                            "step": step, "position_error_m": error,
                            "state_scope": "independent_preflight_copy",
                            "live_eef_position": live_eef_position,
                            "preflight_eef_position": env.sim.data.site_xpos[site].tolist(),
                            "target_eef_position": target.position_world.tolist(),
                            "path_diagnostic": {
                                "event": "tracking_error",
                                "step": step,
                                "segment": segment_for_step(step),
                                "guidance": (
                                    "The native controller could not track this target "
                                    "within the allowed error. Shorten the segment, "
                                    "increase its duration, or choose a reachable "
                                    "intermediate pose from the live EEF state."
                                ),
                            }}
                save = boundary and getattr(self, 'planning_owner', None) is not None and getattr(
                        self, 'collect_planning_checkpoints', True)
                try:
                    contact_feedback.after(item)
                except ContactFeedbackError:
                    if save and not item.get('verify_withdrawal'):
                        saved_checkpoints.append(self._save_planning_checkpoint(
                            env, program, step+1, item.get('stage', 'unknown'), samples, incomplete=True,
                            native_success=native_success, predicate_feedback=predicate_feedback))
                    raise
                if save:
                    saved_checkpoints.append(self._save_planning_checkpoint(
                        env, program, step+1, item.get('stage', 'unknown'), samples,
                        native_success=native_success, predicate_feedback=predicate_feedback, motion_start=motion_start))
                if boundary:
                    observations.sample(item.get('stage'), step)
            # Rehearsal time stops at the boundary. In particular an extra
            # unrecorded hold must not provide missing contact or task success.
            hold_steps = 6 if not capture and last_target is not None else 0
            if hold_steps:
                hold_action = bridge.action(last_target)
                for hold_step in range(hold_steps):
                    if self.stop_event.is_set():
                        return {"passed": False, "error": "Execution cancelled"}
                    executor.step(hold_action)
                    env.sim.forward()
                    if closed_seen and has_intended_contact():
                        grasp_contact_seen = True
                    site = env.robots[0].eef_site_id["right"]
                    error = float(np.linalg.norm(
                        env.sim.data.site_xpos[site] - last_target.position_world))
                    if error > NATIVE_PREFLIGHT_TRACKING_M:
                        return {
                            "passed": False,
                            "error": "Target not tracked during native hold",
                            "step": len(program) + hold_step,
                            "position_error_m": error,
                            "state_scope": "independent_preflight_copy",
                            "live_eef_position": live_eef_position,
                            "preflight_eef_position": env.sim.data.site_xpos[site].tolist(),
                            "target_eef_position": last_target.position_world.tolist(),
                            "path_diagnostic": {
                                "event": "tracking_error",
                                "step": len(program) + hold_step,
                                "segment": segment_for_step(len(program) + hold_step),
                                "target_position_world": last_target.position_world.tolist(),
                                "guidance": (
                                    "The native controller lost the target during "
                                    "the settling hold. Revise the final pose or "
                                    "increase its duration from the live state."
                                ),
                            },
                            **guard.summary(),
                        }
            if require_grasp and not grasp_contact_seen:
                return {
                    "passed": False,
                    'checkpoints': saved_checkpoints[-3:],
                    "error": "No finger contact with intended manipulation body",
                    **observations.feedback(),
                    "replan": (
                        "The proposed manipulation reached its waypoints without "
                        "physical gripper contact. The live robot did not move. "
                        "Use the measured target geometry and gripper pad positions "
                        "to place the pads across the intended body before closing."
                    ),
                    "state_scope": "independent_preflight_copy",
                    "live_eef_position": live_eef_position,
                    "target_body_names": list(contacts),
                    "contacts": self._collision_evidence(env),
                    **guard.summary(),
                }
            if (capture and not self.replay_prefix and not saved_checkpoints and program and last_target is not None
                    and success_hold_steps < 20 and getattr(self, 'planning_owner', None) is not None):
                # One-shot tools can also finish physically safe but with one
                # clause unmet. Keep the actual post-release state and tape.
                saved_checkpoints.append(self._save_planning_checkpoint(env, program, len(program),
                    program[-1].get('stage', 'unknown'), samples, native_success=native_success,
                    predicate_feedback=predicate_feedback))
            if hold_steps or not program:
                native_success, predicate_feedback = observe_success(env)
            self.candidate_samples = tuple(samples)
            return {"passed": True, "hold_steps": hold_steps,
                    **contact_feedback.release_result(),
                    **({'joint_probe': contact_feedback.probe_receipt} if contact_feedback.probe_receipt else {}),
                    **observations.feedback(),
                    'contact_feedback': {'steps':contact_feedback.feedback_steps,'peak_force_n':contact_feedback.peak_force},
                    'checkpoints': saved_checkpoints[-3:],
                    "native_success": native_success, 'predicate_feedback': predicate_feedback,
                    "success_hold_steps": success_hold_steps,
                    "predicted_state": self._measured_progress(env, bridge, native_success),
                    "grasp_contact": grasp_contact_seen, **guard.summary()}
        except RuntimeError as error:
            failed_target = program[step].get('position_world') if 0 <= step < len(program) else None
            if 0 <= step < len(program):
                observations.sample(program[step].get('stage'), step, rejected=True)
            details = {
                **contact_feedback.release_result(rejected=True),
                **observations.feedback(),
                **({'joint_probe': contact_feedback.probe_receipt} if contact_feedback.probe_receipt else {}),
                "passed": False,
                "error": str(error),
                "errorEvidence": error_evidence(error),
                "step": (
                    len(program) + hold_step
                    if hold_step >= 0
                    else step
                ),
                "waypoint_step": step if hold_step < 0 else None,
                "hold_step": hold_step if hold_step >= 0 else None,
                "target_position_world": failed_target,
                "replan": (
                    "The proposed path was rejected by the native physics guard. "
                    "This happened in an independent preflight copy; the live "
                    "robot did not move. The live state is reported separately. "
                    "Resume a returned safe checkpoint, or start again from "
                    "live_eef_position. Do not continue from the failed contact pose."
                ),
                "state_scope": "independent_preflight_copy",
                "live_eef_position": live_eef_position,
                "contacts": self._collision_evidence(env),
                "path_diagnostic": path_failure(
                    len(program) + hold_step if hold_step >= 0 else step,
                    failed_target,
                    error,
                ),
            }
            if isinstance(error, RobotContactViolation):
                # MuJoCo may report dozens of unrelated contacts first (e.g.
                # floor supports). Report the exact substep pair that tripped.
                details['geoms'] = error.contact['geoms']
                advice = access_recovery(env.sim.model._model, details,
                                         self.state.get('control', {}).get('mobile_base_available'))
                if advice:
                    details['access_recovery'] = advice
            elif isinstance(error, ContactFeedbackError):
                details['mechanism_feedback'] = error.evidence
                details['replan'] = (error.evidence['replan'] + ' If this joint is only a means of access, '
                    'test a different approach from the safe checkpoint before demanding more joint travel.')
            elif isinstance(error, TransferLostError):
                details['transfer_feedback'] = error.evidence
                details['replan'] = error.evidence['replan']
            return {**details, 'checkpoints': saved_checkpoints[-3:],
                'predicted_state': self._measured_progress(env, bridge), **guard.summary()}
        finally:
            env.sim.step2 = original

    @traced('scene_features')
    def _cache_state(self):
        started = time.monotonic()
        try:
            self._cache_planning_state()
        finally:
            self.state_cache_seconds += time.monotonic() - started
            self.state_cache_count += 1

    def _measured_pads(self, model, data, eef):
        """The same measured contact geometry at reset and at a speculative boundary."""
        _, fingers, hands = self._topology_cache
        pads = []
        for index in sorted(fingers):
            name = model.geom(index).name
            if 'pad' not in name.lower() or not (model.geom_contype[index] or model.geom_conaffinity[index]):
                continue
            side = ('left' if 'finger1' in name.lower() or 'left' in name.lower() else
                    'right' if 'finger2' in name.lower() or 'right' in name.lower() else None)
            pads.append(dict(name=name, side=side, position=data.geom_xpos[index].tolist(),
                             rotation=data.geom_xmat[index].reshape(3, 3).tolist(), size=model.geom_size[index].tolist()))
        hand = data.geom_xpos[hands[0]] if hands else None
        summary = dict(pads=pads, hand_position=None if hand is None else hand.tolist(),
                       pad_center=None, pad_span_m=None, closing_axis_world=None,
                       eef_to_pad_world=None, palm_to_pad_world=None)
        if len(pads) >= 2:
            a, b = (np.asarray(p['position']) for p in pads[:2])
            center, span = (a+b)/2, float(np.linalg.norm(b-a))
            summary.update(pad_center=center.tolist(), pad_span_m=span,
                closing_axis_world=((b-a)/span if span > 1e-9 else np.zeros(3)).tolist(),
                eef_to_pad_world=(center-eef).tolist(), palm_to_pad_world=None if hand is None else (center-hand).tolist())
        return summary

    def _cache_planning_state(self):
        model, data = self.env.sim.model, self.env.sim.data
        if self._topology_cache is None:
            robot_bodies = {i for i in range(model.nbody)
                            if model.body(i).name.startswith(("gripper0_", "robot0_"))}
            finger_bodies = {i for i in robot_bodies if "finger" in model.body(i).name.lower()}
            tool_ids = [i for i in range(model.ngeom)
                        if int(model.geom_bodyid[i]) in finger_bodies
                        and bool(model.geom_contype[i] or model.geom_conaffinity[i])]
            fingers = {i for i in range(model.ngeom)
                       if int(model.geom_bodyid[i]) in finger_bodies or "finger" in model.geom(i).name.lower()}
            hands = [i for i in range(model.ngeom)
                     if int(model.geom_bodyid[i]) in robot_bodies and "hand" in model.geom(i).name.lower()
                     and bool(model.geom_contype[i] or model.geom_conaffinity[i])]
            self._topology_cache = (tool_ids, fingers, hands)
        entities = {}
        for index in range(model.nbody):
            entities[model.body(index).name] = {
                "name": model.body(index).name, "position": data.xpos[index].tolist(),
                "parent": model.body(int(model.body_parentid[index])).name if index else None,
                "rotation": data.xmat[index].reshape(3, 3).tolist(),
                "geoms": [], "children": []}
        for index in range(1, model.nbody):
            parent = model.body(int(model.body_parentid[index])).name
            entities[parent]["children"].append(model.body(index).name)
        for index in range(model.ngeom):
            entities[model.body(int(model.geom_bodyid[index])).name]["geoms"].append({
                "name": model.geom(index).name, "type": int(model.geom_type[index]),
                "size": model.geom_size[index].tolist(), "position": data.geom_xpos[index].tolist(),
                "rotation": data.geom_xmat[index].reshape(3, 3).tolist(),
                "collision": bool(model.geom_contype[index] or model.geom_conaffinity[index])})
        with self.lock:
            self.state = self.bridge.state()
            self.entities = entities
            self.state["gripper_opening_m"] = float(np.mean(np.abs(
                self.env.sim.data.qpos[self.env.robots[0]._ref_gripper_joint_pos_indexes["right"]])))
            self.state["last_commanded_target"] = self.last_target
            self.state['control'].update(mobile_control(self.env))
            # A bounded geometric index gives the Agent the same privileged
            # scene information that a human planner would use to route around
            # cabinets and counters, without supplying a task trajectory.
            semantics = self.state.get("task_semantics") or {}
            semantic_targets = self._semantic_names(semantics)
            # RoboCasa semantics identify the logical fixture body, while
            # collision geometry is often attached to descendants such as
            # ``<drawer>_door_main`` and ``<drawer>_door_handle_main``.
            # Resolve the semantic targets against the native body table so
            # the Agent receives measured handle poses and finger contacts.
            task_names = {
                name for name in entities
                if name in semantic_targets
                or any(name.startswith(target + "_") for target in semantic_targets)
            }
            anchors = [
                np.asarray(entities[name]["position"], dtype=float)
                for name in task_names if name in entities
            ]
            # The routing index must account for the robot's physical tool,
            # not only for the EEF point.  Derive a conservative clearance
            # from the measured finger/pad collision geoms so the same
            # mechanism applies to grasping, fixture manipulation, and
            # transport in any RoboCasa scene.
            tool_geom_ids = self._topology_cache[0]
            if tool_geom_ids:
                tool_clearance = max(
                    0.04,
                    max(float(np.linalg.norm(model.geom_size[index]))
                        for index in tool_geom_ids) + 0.025,
                )
            else:
                tool_clearance = 0.08
            # Enclose the actual hand/fingers relative to the EEF rather than
            # assuming the fingers' geom size also covers the palm. This is
            # conservative under rotation; native collision checks remain final.
            site = self.env.robots[0].eef_site_id['right']
            hand_ids = set(tool_geom_ids) | set(self._topology_cache[2])
            palm_clearance = max((float(np.linalg.norm(data.geom_xpos[i] - data.site_xpos[site]))
                                  + float(np.linalg.norm(model.geom_size[i]))
                                  for i in hand_ids), default=tool_clearance)
            envelopes = []
            for name, entity in entities.items():
                if name.startswith(("robot0_", "gripper0_", "mobilebase0_")):
                    continue
                collision = [g for g in entity["geoms"] if g["collision"]]
                if not collision:
                    continue
                points = np.asarray([g["position"] for g in collision], dtype=float)
                center = points.mean(axis=0)
                near_task = any(np.linalg.norm(center - anchor) <= 1.35 for anchor in anchors)
                near_eef = np.linalg.norm(
                    center - np.asarray(self.state.get("eef_position", center),
                                      dtype=float)) <= 1.35
                if not (near_task or near_eef):
                    continue
                envelope = {
                    "name": name,
                    "center": center.tolist(),
                    "geom_names": [g["name"] for g in collision[:12]],
                    "geom_positions": [g["position"] for g in collision[:12]],
                    "geom_sizes": [g["size"] for g in collision[:12]],
                }
                # Axis-aligned bounds are conservative for routing.  They
                # describe the measured collision envelope only; the Agent
                # still authors and submits the actual motion program.
                lower = np.min([
                    np.asarray(g["position"], dtype=float) -
                    np.asarray(g["size"], dtype=float)
                    for g in collision
                ], axis=0)
                upper = np.max([
                    np.asarray(g["position"], dtype=float) +
                    np.asarray(g["size"], dtype=float)
                    for g in collision
                ], axis=0)
                envelope["bounds_min"] = lower.tolist()
                envelope["bounds_max"] = upper.tolist()
                inflated = np.full(3, tool_clearance, dtype=float)
                envelope["inflated_bounds_min"] = (lower - inflated).tolist()
                envelope["inflated_bounds_max"] = (upper + inflated).tolist()
                envelope["clearance_m"] = round(tool_clearance, 4)
                envelopes.append(envelope)
            self.state["collision_envelopes"] = envelopes[:48]
            # The PandaOmron arm is mounted below the kitchen wall cabinets.
            # Expose a measured low-clearance travel band so the planner does
            # not invent a high arc through an overhead collision envelope.
            # This is derived from the current scene, not a task trajectory.
            eef_position = np.asarray(
                self.state.get("eef_position", [0., 0., 0.]), dtype=float)
            overhead = []
            for envelope in envelopes:
                lower = np.asarray(envelope["bounds_min"], dtype=float)
                center = np.asarray(envelope["center"], dtype=float)
                if (lower[2] > eef_position[2]
                        and np.linalg.norm(center[:2] - eef_position[:2]) < 1.2):
                    overhead.append(envelope)
            if overhead:
                lower_z = min(float(envelope["bounds_min"][2]) for envelope in overhead)
                self.state["routing_constraints"] = {
                    "overhead_obstacles_present": True,
                    "preferred_travel_eef_z_max": round(max(0.75, lower_z - 0.08), 3),
                    "reason": "Measured lower bound of overhead kitchen collision envelopes",
                }
            else:
                self.state["routing_constraints"] = {
                    "overhead_obstacles_present": False,
                    "preferred_travel_eef_z_max": None,
                }
            self.state["tracked_entities"] = {
                name: {
                    "position": entities[name]["position"],
                    "rotation": entities[name]["rotation"],
                    "geom_names": [
                        geom["name"] for geom in entities[name]["geoms"]
                        if geom["collision"]
                    ][:16],
                }
                for name in task_names if name in entities
            }
            # Put exact geometry for the semantic task bodies in the first
            # planner snapshot. This is still privileged scene state, not a
            # trajectory: the Agent must author the route and pass native
            # preflight. It avoids a slow inspect_entity round trip for the
            # same drawer/door/handle data on every new episode.
            task_geometry = {}
            for name in sorted(task_names):
                if name not in entities:
                    continue
                entity = entities[name]
                selected_geoms = [
                    {
                        "name": geom["name"],
                        "position": geom["position"],
                        "size": geom["size"],
                        "collision": geom["collision"],
                    }
                    for geom in entity["geoms"]
                    if geom["collision"] or geom.get("position") is not None
                ][:32]
                task_geometry[name] = {
                    "position": entity["position"],
                    "rotation": entity["rotation"],
                    "geoms": selected_geoms,
                    "geom_count": len(entity["geoms"]),
                }
            self.state["task_geometry"] = task_geometry
            # Build a task-agnostic approach-direction index.  It is a
            # measured routing hint, not an authored trajectory: for each
            # actionable geom, test the six cardinal approach rays against
            # inflated obstacle AABBs and let the Agent choose among the
            # unblocked directions.
            directions = (
                np.asarray([1., 0., 0.]),
                np.asarray([-1., 0., 0.]),
                np.asarray([0., 1., 0.]),
                np.asarray([0., -1., 0.]),
                np.asarray([0., 0., 1.]),
                np.asarray([0., 0., -1.]),
            )
            approach_index = {}

            for body_name, entity in task_geometry.items():
                for geom in entity.get("geoms", []):
                    geom_name = str(geom.get("name", ""))
                    if not geom.get("collision") and geom.get("position") is None:
                        continue
                    center = np.asarray(geom.get("position"), dtype=float)
                    size = np.asarray(geom.get("size", [0., 0., 0.]), dtype=float)
                    extent = max(float(np.linalg.norm(size)), tool_clearance)
                    options = []
                    for direction in directions:
                        start = center + direction * (extent + tool_clearance)
                        samples = np.linspace(center, start, 17)
                        blocked_by = []
                        for envelope in envelopes:
                            other = str(envelope.get("name", ""))
                            if other == body_name or other.startswith(body_name + "_"):
                                continue
                            lower = np.asarray(
                                envelope.get("inflated_bounds_min",
                                            envelope.get("bounds_min")),
                                dtype=float,
                            )
                            upper = np.asarray(
                                envelope.get("inflated_bounds_max",
                                            envelope.get("bounds_max")),
                                dtype=float,
                            )
                            if lower.shape != (3,) or upper.shape != (3,):
                                continue
                            if np.any(np.all((samples >= lower) & (samples <= upper), axis=1)):
                                blocked_by.append(other)
                        options.append({
                            "axis_world": direction.tolist(),
                            "approach_position_world": start.tolist(),
                            "blocked": bool(blocked_by),
                            "blocked_by": blocked_by[:3],
                        })
                    approach_index[f"{body_name}:{geom_name}"] = options
            self.state["routing_constraints"]["tool_clearance_m"] = round(
                tool_clearance, 4)
            self.state["routing_constraints"]["hand_radius_m"] = round(palm_clearance, 4)
            self.state["routing_constraints"]["approach_directions"] = approach_index
            if not self.entity_reference_positions:
                self.entity_reference_positions = {
                    name: np.asarray(entities[name]["position"], dtype=float).copy()
                    for name in task_names if name in entities
                }
            finger_geoms = self._topology_cache[1]
            pad_geoms = {
                index for index in finger_geoms
                if "pad" in model.geom(index).name.lower()
                and bool(model.geom_contype[index] or model.geom_conaffinity[index])
            }
            gripper_geometry = [
                {
                    "name": model.geom(index).name,
                    "role": "pad" if index in pad_geoms else "finger",
                    "side": ("left" if "finger1" in model.geom(index).name.lower()
                              or "left" in model.geom(index).name.lower() else
                             "right" if "finger2" in model.geom(index).name.lower()
                             or "right" in model.geom(index).name.lower() else None),
                    "position": np.asarray(data.geom_xpos[index]).tolist(),
                    "rotation": np.asarray(data.geom_xmat[index]).reshape(3, 3).tolist(),
                    "size": np.asarray(model.geom_size[index]).tolist(),
                    "collision": bool(model.geom_contype[index] or model.geom_conaffinity[index]),
                }
                for index in sorted(finger_geoms)
            ][:24]
            pads = self._measured_pads(model, data, self.state['eef_position'])
            pad_records = pads['pads']
            gripper_geometry.append(pads)
            self.state["gripper_geometry"] = gripper_geometry
            entity_geoms = {
                name: {
                    index for index in range(model.ngeom)
                    if model.geom(index).name in {
                        geom["name"] for geom in entities[name]["geoms"]
                    }
                }
                for name in task_names if name in entities
            }
            grasp_observations = {}
            for name, geom_ids in entity_geoms.items():
                finger_contacts = []
                for contact in data.contact[:data.ncon]:
                    pair = {int(contact.geom1), int(contact.geom2)}
                    if pair & finger_geoms and pair & geom_ids:
                        finger_contacts.append({
                            "geoms": [
                                model.geom(int(contact.geom1)).name,
                                model.geom(int(contact.geom2)).name,
                            ],
                            "distance_m": float(contact.dist),
                        })
                position = np.asarray(entities[name]["position"], dtype=float)
                eef = np.asarray(self.state["eef_position"], dtype=float)
                collision_geoms = [
                    geom for geom in entities[name]["geoms"] if geom["collision"]
                ]
                if collision_geoms:
                    collision_positions = np.asarray(
                        [geom["position"] for geom in collision_geoms], dtype=float)
                    collision_sizes = np.asarray(
                        [geom["size"] for geom in collision_geoms], dtype=float)
                    target_bounds_min = np.min(collision_positions - collision_sizes, axis=0)
                    target_bounds_max = np.max(collision_positions + collision_sizes, axis=0)
                else:
                    target_bounds_min = target_bounds_max = position.copy()
                pad_distances = {}
                for pad in pad_records:
                    pad_position = np.asarray(pad["position"], dtype=float)
                    if collision_geoms:
                        outside = np.maximum(
                            np.maximum(target_bounds_min - pad_position, 0.),
                            pad_position - target_bounds_max,
                        )
                        nearest = float(np.linalg.norm(outside))
                    else:
                        nearest = float(np.linalg.norm(pad_position - position))
                    pad_distances[pad["side"] or pad["name"]] = nearest
                grasp_observations[name] = {
                    "finger_contact": bool(finger_contacts),
                    "finger_contacts": finger_contacts[:8],
                    "eef_to_entity_distance_m": float(np.linalg.norm(position - eef)),
                    "displacement_from_initial_m": float(np.linalg.norm(
                        position - self.entity_reference_positions.get(name, position)
                    )),
                    "position": position.tolist(),
                    "gripper_opening_m": self.state["gripper_opening_m"],
                    "target_collision_bounds": {
                        "min": target_bounds_min.tolist(),
                        "max": target_bounds_max.tolist(),
                    },
                    "target_collision_size_m": (
                        target_bounds_max - target_bounds_min).tolist(),
                    "pad_positions": {
                        pad["side"] or pad["name"]: pad["position"]
                        for pad in pad_records
                    },
                    "pad_to_target_distance_m": pad_distances,
                    "pad_span_m": pads['pad_span_m'],
                    "closing_axis_world": pads['closing_axis_world'],
                }
            self.state["grasp_observations"] = grasp_observations
            self.state["rejected_paths"] = list(self.rejected_paths)[-4:]
            self.state["last_path_diagnostic"] = self.last_path_diagnostic
            self.snapshot = np.empty(mujoco.mj_stateSize(model._model, mujoco.mjtState.mjSTATE_INTEGRATION))
            mujoco.mj_getState(model._model, data._data, self.snapshot,
                               mujoco.mjtState.mjSTATE_INTEGRATION)
            self.gripper_snapshot = self.env.robots[0].gripper["right"].current_action.copy()
            self.controller_snapshot = controller_snapshot(self.env)
            if callable(getattr(self.env, 'capture_task_state', None)):
                self.native_task_state = self.env.capture_task_state()
                self.state['native_task_state'] = self.env.task_state_summary()

    def _entity(self, name):
        if name not in self.entities:
            return {"error": "Unknown body"}
        pending, geoms = [name], []
        while pending:
            entry = self.entities[pending.pop()]
            geoms.extend(entry["geoms"])
            pending.extend(entry["children"])
        related = set()
        current = name
        while current and current not in related:
            related.add(current)
            current = self.entities.get(current, {}).get('parent')
        related.discard('world')
        return {**self.entities[name], "geoms": geoms,
            'joints': [j for j in self.state.get('joints', [])
                if j.get('body_name') in related or self._related_name(j.get('body_name', ''), {name})]}

    @staticmethod
    def _agent_entity_result(result):
        """Return the useful collision envelope without flooding the prompt."""
        if not isinstance(result, dict) or "geoms" not in result:
            return result
        geoms = result["geoms"]
        selected = [
            geom for geom in geoms
            if geom.get("collision") or geom.get("position") is not None
        ]
        if not selected:
            selected = geoms[:24]
        selected = selected[:48]
        # Routing and grasp decisions use measured world positions, sizes and
        # collision flags. Repeating a 3x3 rotation matrix for every visual
        # geom dominates the planner context; the body rotation remains
        # available above and inspect_entity can be requested again if a
        # particular oriented geom is genuinely needed.
        selected = [
            {
                "name": geom.get("name"),
                "type": geom.get("type"),
                "size": geom.get("size"),
                "position": geom.get("position"),
                "collision": geom.get("collision"),
            }
            for geom in selected
        ]
        return {
            **{key: value for key, value in result.items() if key != "geoms"},
            "geoms": selected,
            "geom_count": len(geoms),
            "omitted_geoms": max(0, len(geoms) - len(selected)),
        }

    def _measured_progress(self, env, bridge, native_success=None):
        state = bridge.state(measured_success=native_success)
        state['control'].update(mobile_control(env))
        return self._agent_progress_state(state)

    @traced('render')
    def _render(self, main=True):
        render_started = time.monotonic()
        # Four camera identities match the existing Eval contract.
        cameras = {"agentview": "robot0_agentview_left",
                   "rightview": "robot0_agentview_right", "wrist": "robot0_eye_in_hand"}
        frames = {}
        for key, source in cameras.items():
            image = self.env.sim.render(width=320, height=240, camera_name=source)[::-1].copy()
            frames[key] = image
        # Main has an independent interactive camera, never changes record cameras.
        renderer = self.env.sim._render_context_offscreen
        if self.camera_request is None:
            camera_id = self.env.sim.model.camera_name2id("robot0_agentview_left")
            self.main_camera = mujoco.MjvCamera()
            self.main_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            position = self.env.sim.data.cam_xpos[camera_id]
            rotation = self.env.sim.data.cam_xmat[camera_id].reshape(3, 3)
            forward = -rotation[:, 2]
            self.main_camera.lookat[:] = position + 1.5 * forward
            self.main_camera.distance = 1.5
            self.main_camera.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
            self.main_camera.elevation = np.degrees(np.arcsin(forward[2]))
            self.camera_request = {}
        with self.lock:
            request = self.pending_camera
            self.pending_camera = None
        if request:
            self.camera_request = request
            self.camera_revision = int(request.get("revision", 0))
            self.main_camera.lookat[:] = request["target"]
            self.main_camera.distance = request["distance"]
            self.main_camera.azimuth = np.degrees(request["yaw"]) + 90
            self.main_camera.elevation = -np.degrees(request["pitch"])
            self.env.sim.model.vis.global_.fovy = request["fov"]
            main = True
        if main:
            renderer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            renderer.cam.lookat[:] = self.main_camera.lookat
            renderer.cam.distance = self.main_camera.distance
            renderer.cam.azimuth = self.main_camera.azimuth
            renderer.cam.elevation = self.main_camera.elevation
            renderer.render(640, 480, camera_id=-1)
            frames["main"] = renderer.read_pixels(640, 480, depth=False)[::-1].copy()
        with self.lock:
            for key, pixels in frames.items():
                output = io.BytesIO()
                Image.fromarray(pixels).save(output, format="JPEG", quality=85)
                self.images[key] = output.getvalue()
            self.rgb = frames
            if main:
                self.frame_sequence = getattr(self, "frame_sequence", 0) + 1
                self.frame_set = self._frame_metadata()
                self.frame_history.append((self.frame_set, dict(self.images)))
        self.render_seconds += time.monotonic() - render_started

    def _frame_metadata(self):
        conversion = self.env.conversion
        scene_path = self.directory / 'scene.json'
        scene = json.loads(scene_path.read_text()) if scene_path.is_file() else {'currentVersionId':'native-local-episode'}
        identity = {
            "taskFilter": self.env.task_name, "taskName": self.env.task_name,
            "taskDescription": str(conversion.get('environment', {}).get('description', '')),
            "layoutId": int(self.env.layout_id),
            "styleId": int(self.env.style_id), "seed": 0,
            "projectionVersionId": scene["currentVersionId"],
        }
        sequence = self.frame_sequence
        captured_at = int(time.time() * 1000)
        model = self.env.sim.model._model
        data = self.env.sim.data
        body_transforms = []
        for index in range(1, model.nbody):
            name = model.body(index).name
            if not name:
                continue
            w, x, y, z = data.xquat[index]
            body_transforms.append({
                "name": name,
                "position": data.xpos[index].tolist(),
                "quaternion": [float(x), float(y), float(z), float(w)],
            })
        snapshot = {
            "type": "robocasaState", "envId": 0, "sequence": sequence,
            "steps": self.steps, "modelDigest": self.digest, "sceneIdentity": identity,
            "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(),
            "bodyTransforms": body_transforms,
            "success": self.native_success, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        camera = self.camera_request or {
            "target": self.main_camera.lookat.tolist(), "distance": self.main_camera.distance,
            "yaw": np.radians(self.main_camera.azimuth - 90),
            "pitch": -np.radians(self.main_camera.elevation),
            "fov": float(self.env.sim.model.vis.global_.fovy), "revision": self.camera_revision,
        }
        return {
            "type": "cameraFrames", "envId": 0, "sequence": sequence,
            "steps": self.steps, "cameraRevision": self.camera_revision, "camera": camera,
            "modelDigest": self.digest, "simulationSnapshot": snapshot,
            "subscription": {"enabled": True},
            "frames": [{
                "cameraId": key, "sequence": sequence, "steps": self.steps,
                "capturedAtUnixMs": captured_at,
                "width": 640 if key == "main" else 320,
                "height": 480 if key == "main" else 240, "mimeType": "image/jpeg",
            } for key in ("main", "agentview", "wrist", "rightview")],
        }

    @traced('runtime_lifecycle')
    def _run(self):
        planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-planner")
        writer = None
        live_step = None
        if self.trace is None:
            self.trace=ExecutionTrace(self.run_dir/'execution.jsonl',self.id,self.directory.name)
        try:
            with self.trace.span('environment_init'):
                self.env = (self.env_factory or PackagedRoboCasaEnv)(self.directory, images=False)
                self.env.reset()
            # Render context is created and used only by this owner thread.
            from robosuite.utils.binding_utils import MjRenderContextOffscreen
            MjRenderContextOffscreen(self.env.sim, device_id=-1)
            self.env.sim._render_context_offscreen.vopt.geomgroup[0] = 0
            self.env.sim._render_context_offscreen.vopt.geomgroup[1] = 1
            self.bridge = RoboCasaRuntimeBridge(self.env)
            self.task_metadata = self.env.get_ep_meta()
            self.guard = NativePhysicsGuard(self.env)
            self.transfer_monitor = TransferMonitor(self.env)
            self.contact_feedback = ContactFeedback(self.env)
            self.data_quality = dict(self.env.data_quality)
            self.digest = hashlib.sha256(self.env.xml.encode()).hexdigest()
            self._cache_state()
            # Original reset only; no scene mutation, new IK search or API call.
            # Missing diagnostic evidence must not prevent a valid task running.
            try:
                self.feasibility_evidence = measure_feasibility(self.env,self.state)
            except Exception as diagnostic_error:
                self.feasibility_evidence = {'available':False,
                    'error':self.trace.clean(f'{type(diagnostic_error).__name__}: {diagnostic_error}')}
            if self.state["native_success"]:
                raise RuntimeError("Task already successful at initial state; no demonstration")
            self._render()
            self.status, self.phase = "ready", "ready"
            self._publish_progress(force=True)
            self.trace.emit('runtime_ready')
            self.ready_event.set()
            while not self.execute_event.is_set() and not self.stop_event.is_set():
                if self.pending_camera:
                    self._render()
                self.stop_event.wait(.02)
            if self.stop_event.is_set():
                self.status, self.phase = "cancelled", "released"
                return
            # Bind the action provider only when execution is consumed. A
            # prepared scene remains controller-neutral while still rendering
            # the same native viewer and camera frames.
            self.executor = RobotActionExecutor(self.env, source=self.model)
            self.run_timing['startedAtUnix'] = time.time()
            self.status, self.phase = "running", "planning"
            self._publish_progress(force=True)
            future = planner.submit(self._plan_parallel, self.generation)
            self.planning_hold_steps = 0
            hold = AgentTarget(self.state["eef_position"], self.state["eef_rotation"], -1)
            deadline = time.monotonic()
            held_success = 0
            initial_warnings = self.env.sim.data._data.warning.number.copy()
            contacts = []
            while not self.stop_event.is_set():
                self._publish_progress()
                if future is not None and future.done():
                    planned = future.result()
                    future = None
                    self.planning_hold_steps = 0
                    if planned.get("generation") == self.generation and planned.get("program"):
                        self._adopt_rehearsal(planned)
                        if writer is None:
                            writer = self._begin_recording()
                        self._resume_recording_after_recovery()
                        self.run_timing.setdefault('firstExecutionAtUnix', time.time())
                        self.execution_source=planned.get('source',{})
                        contacts = planned["contacts"]
                        self.programs += 1
                        self.phase = "executing"
                        self._save_receipt()
                if not self.commands and future is None and not self.native_success:
                    self.phase = "planning"
                    self._cache_state()
                    future = planner.submit(self._plan_parallel, self.generation)
                    self.planning_hold_steps = 0
                # Planning is asynchronous, but a pending plan must not be
                # converted into fake 20 Hz control samples.  Advancing the
                # simulator with the last target while the API is thinking
                # created episodes where 80-100% of the dataset was static.
                # Keep the native scene and viewer alive, then resume physics
                # only after a complete program has been validated.
                if not self.commands:
                    if future is not None and not future.done():
                        wait_started = time.monotonic()
                        self.planning_hold_steps += 1
                        if (self.max_planning_hold_steps is not None
                                and self.planning_hold_steps > self.max_planning_hold_steps):
                            self.planning_watchdog_triggered = True
                            self.generation += 1
                            self.status = "failed"
                            self.phase = "planning_timeout"
                            self.error = (
                                "Agent planning exceeded the native hold "
                                f"budget ({self.max_planning_hold_steps} polling steps); "
                                "no idle control samples were recorded."
                            )
                            self.stop_event.set()
                            break
                        if self.pending_camera:
                            self._render(main=True)
                        self.stop_event.wait(.01)
                        self.planning_wait_seconds += time.monotonic() - wait_started
                        continue
                    # A future can finish between the poll above and here;
                    # collect its result at the top, never pop an empty tape.
                    if future is not None:
                        continue
                    raise RuntimeError('No certified actions available for execution')
                execution_started = time.monotonic()
                item = self.commands.popleft()
                live_step={'controlStep':self.steps,'program':self.programs,
                    'source':getattr(self,'execution_source',{}),
                    'segment':item.get('segment_index'),'stage':item.get('stage','unknown'),
                    'simTime':float(self.env.sim.data.time),'target':item,
                    'started':execution_started,'spanId':uuid.uuid4().hex,'substage':'contact_feedback_before',
                    'perfBefore':{k:getattr(self,k) for k in ('action_seconds','physics_seconds','render_seconds','record_seconds')}}
                self.trace.emit('control_start',**{k:v for k,v in live_step.items() if k not in ('started','perfBefore')})
                segment_key = (self.programs, item.get('segment_index'), item.get('stage'), item.get('gripper'))
                if not self.execution_segments or self.execution_segments[-1]['key'] != segment_key:
                    self.execution_segments.append({'key': segment_key, 'stage': item.get('stage', 'unknown'),
                        'program': self.programs, 'startStep': self.steps,
                        'startedAtUnix': time.time(), 'processingSeconds': 0., 'controlSteps': 0})
                if item and "base_velocity" not in item:
                    resolved = self.contact_feedback.before(item)
                    hold = AgentTarget(resolved["position_world"], resolved["rotation_world"], resolved["gripper"])
                action_started = time.monotonic()
                live_step['substage']='action_conversion'
                sample = self.replay_samples.popleft()
                action = sample.replay(self.env)
                self.action_seconds += time.monotonic() - action_started
                qpos_before = self.env.sim.data.qpos.copy()
                self._append(writer, "actions/native", action)
                self._append(writer, "actions/time", self.env.sim.data.time)
                self._append(writer, "actions/planning_hold", False)
                physics_started = time.monotonic()
                live_step['substage']='physics_and_contact_guard'
                self._physics_step(writer, action, initial_warnings, item.get('contact_body_names', contacts))
                live_step['substage']='grasp_transfer_check'
                try:
                    self.transfer_monitor.check(item)
                    live_step['substage'] = 'rehearsal_replay_check'
                    sample.check(self.env, self.steps + 1)
                    if item and "base_velocity" not in item:
                        live_step['substage']='tracking_check'
                        self._lightweight_execution_check(hold)
                except RuntimeError as error:
                    # Physics already advanced: retain an aligned failed sample,
                    # never splice an unvalidated live correction into this tape.
                    fault = {**error_evidence(error), 'substage': live_step['substage']}
                    hold = self._finish_control_step(writer, action, qpos_before, item,
                                                      hold, execution_started, live_step,
                                                      fault=fault)
                    live_step['ended'] = True
                    if isinstance(error, TransferLostError) and self._request_execution_recovery(error, item):
                        held_success = 0
                        self.phase = 'recovering'
                        future = planner.submit(self._plan_parallel, self.generation)
                        live_step = None
                        continue
                    raise
                self.physics_seconds += time.monotonic() - physics_started
                live_step['substage']='success_predicate'
                hold = self._finish_control_step(writer, action, qpos_before, item,
                                                  hold, execution_started, live_step)
                # _finish_control_step already checked the predicate and saved
                # the observation boundary. Another check here adds a semantic
                # operation AFTER the final frame, invalidating the whole log.
                held_success = held_success + 1 if self.native_success else 0
                live_step=None
                # Do not cut off Agent-authored release/settling once the task
                # predicate first becomes true. Physical cleanup is part of
                # this program, not an optional unrecorded post-processing step.
                if not self.commands:
                    if held_success < 20:
                        raise RuntimeError('Certified tape ended without stable live native success')
                    self.status, self.phase = "validating", "replaying"
                    break
                if (self.max_execution_steps is not None
                        and self.steps >= self.max_execution_steps):
                    raise RuntimeError("Local execution time budget reached")
                deadline += .05
                self.stop_event.wait(max(0., deadline - time.monotonic()))
                if deadline < time.monotonic() - .25:
                    deadline = time.monotonic()
            if self.status == "running":
                self.status, self.phase = "cancelled", "stopped"
            self.run_timing['executionEndedAtUnix'] = time.time()
            if self.stop_event.is_set():
                for agent in self.planning_agents:
                    agent.client.cancel()
                planner.shutdown(wait=True, cancel_futures=True)
            # The last recorded observation is the episode boundary. State
            # refresh calls controller.update()/forward for diagnostics only;
            # recording that extra forward creates an orphan replay operation.
            self._stop_physics_trace()
            if writer is not None:
                self._close_recording(writer, complete=True)
                writer = None
            self._render()
            self._cache_state()
            if self.pending_call and self.agent:
                self.agent.result(self.pending_call, self.state)
                self.pending_call = None
            # A planning timeout/cancellation intentionally produces no
            # control samples.  Do not pass that empty file to the replay
            # validator, which expects physics/ctrl and reports a misleading
            # HDF5 component-not-found error.
            if self.steps and self.status == "validating":
                self._publish_progress(force=True)
                self.run_timing['validationStartedAtUnix'] = time.time()
                with self.trace.span('final_physics_validation') as details:
                    if self.initial_task_state is not None:
                        replay = self.env_factory(self.directory, images=False)
                        try:
                            replay.reset()
                            if replay.reset_identity != self.env.reset_identity:
                                raise RuntimeError('Native replay reset does not match recorded model identity')
                            replay.restore_task_state(self.initial_task_state)
                            self.validation = validate_native_episode(self.run_dir / 'episode.h5',
                                replay.sim.model._model, native_env=replay)
                        finally:
                            replay.close()
                    else:
                        self.validation = validate_native_episode(self.run_dir / 'episode.h5',
                            self.env.sim.model._model, goal=self.env.replay_goal)
                    details['result']=self.validation
                self.run_timing['validationEndedAtUnix'] = time.time()
            else:
                self.validation = {
                    "passed": False,
                    "error": "No executable control samples were recorded",
                    "steps": self.steps,
                }
            succeeded = self.status == "validating" and self.validation["passed"]
            self.accepted = succeeded and self.env.data_quality["trainingVisualsVerified"]
            if succeeded:
                self.status, self.phase = "succeeded", (
                    "verified_success" if self.accepted else "physical_success_visuals_incomplete")
            elif self.status == 'validating':
                self.status, self.phase = 'failed', 'validation_failed'
                self.error = self.validation.get('error') or 'Recorded physics validation did not pass'
            self._save_receipt()
        except Exception as error:
            if self.phase=='replaying':
                self.validation={'passed':False,'error':f'{type(error).__name__}: {error}'}
            self.failure_detail=self.trace.clean({'phase':self.phase,'controlStep':self.steps,
                'operation':{k:v for k,v in (live_step or {}).items() if k not in ('started','perfBefore')},
                **error_evidence(error)})
            if live_step and not live_step.get('ended'):
                self.trace.emit('control_end',spanId=live_step['spanId'],status='error',
                    controlStep=live_step['controlStep'],substage=live_step['substage'],
                    stage=live_step['stage'],program=live_step['program'],
                    durationSeconds=round(time.monotonic()-live_step['started'],6),error=error_evidence(error),
                    timings={k:round(getattr(self,k)-v,6) for k,v in live_step['perfBefore'].items()})
            self.trace.emit('run_error',**self.failure_detail)
            self.status, self.phase = ('cancelled','stopped') if self.explicit_stop else ('failed','failed')
            self.error = 'Stopped by caller' if self.explicit_stop else self.trace.clean(f"{type(error).__name__}: {error}")
        finally:
            self._stop_physics_trace()
            if writer is not None:
                try:
                    self._close_recording(writer, complete=False)
                except Exception as error:
                    self.trace.emit('recording_error',operation='close',error=error_evidence(error))
                    self.recording.update(status='error', exportError=f'{type(error).__name__}: {error}')
                    writer.close()
            # Capture is now closed, regardless of success/failure/stop.
            # Encoding reads only recorded pixels; it never steps simulation.
            if self.recording.get('startedAtUnix'):
                try:
                    with h5py.File(self.run_dir / 'episode.h5', 'r+') as saved:
                        saved.attrs.update(accepted=bool(self.accepted), task_status=self.status,
                                           termination_reason=self.error or '', validation=json.dumps(self.validation))
                    self.recording.update(status='exporting', taskStatus=self.status, accepted=bool(self.accepted))
                    self._save_receipt()
                    with self.trace.span('recording_finalize') as details:
                        self.recording = export_recording(self.run_dir, self.status,
                                                          accepted=self.accepted, reason=self.error)
                        details['result']=dict(self.recording)
                    self._save_receipt()
                except Exception as error:
                    self.trace.emit('recording_error',operation='finalize',error=error_evidence(error))
                    self.recording.update(status='error', taskStatus=self.status, accepted=bool(self.accepted),
                                          exportError=f'{type(error).__name__}: {error}')
                    save_manifest(self.run_dir, self.recording)
                    self._save_receipt()
            else:
                self.recording = {'schemaVersion': 1, 'id': self.id, 'taskId': self.directory.name,
                    'status': 'not_started', 'taskStatus': self.status, 'accepted': False,
                    'createdAtUnix':self.started_at,'runStartedAtUnix':self.run_started_at,
                    'reason': self.error, 'startedAtUnix': None, 'frameCount': 0,
                    'note': 'No live motion; planning/preview is not a recording.'}
                save_manifest(self.run_dir, self.recording)
            self.run_timing['finishedAtUnix'] = time.time()
            try:
                self.failure_analysis = diagnose_failure({**self.summary(),
                    'candidateEvents':list(self.candidate_events)},self.feasibility_evidence)
                if self.failure_analysis:
                    self._attach_agent_failure_explanation()
                    self.failure_analysis = self.trace.clean(self.failure_analysis)
                    save_failure_report(self.run_dir,self.failure_analysis)
                    self.recording['failureAnalysis']=self.failure_analysis
                    save_manifest(self.run_dir,self.recording)
                    self.trace.emit('failure_attribution',report=self.failure_analysis)
            except Exception as diagnostic_error:
                # Reporting never rewrites physical outcome or suppresses replay.
                self.trace.emit('failure_attribution_error',error=error_evidence(diagnostic_error))
                self.failure_analysis={'schemaVersion':1,'runId':self.id,'taskId':self.directory.name,
                    'category':'undetermined','certainty':'insufficient_evidence','feasibility':'unknown',
                    'summary':'失败归因模块未完成分析，不能推断任务或 Agent 原因。',
                    'checks':[{'kind':'analysis','status':'error','reason':self.trace.clean(str(diagnostic_error))}]}
                try:save_failure_report(self.run_dir,self.failure_analysis)
                except OSError:pass  # receipt/trace still carry the failed report
            self.trace.emit('task_result',status=self.status,phase=self.phase,
                accepted=self.accepted,nativeSuccess=self.native_success,
                reason=self.error,controlSteps=self.steps,validation=self.validation,
                failureAnalysis=self.failure_analysis)
            self._save_receipt()
            try:
                # A model/API failure ends control, not the existing viewer.
                # Retain the same final scene and EGL owner for orbit requests.
                # Initialization failures have no native preview to retain.
                while self.keep_preview and self.frame_set and not self.preview_release_event.is_set():
                    if self.pending_camera:
                        self._render()
                    self.preview_release_event.wait(.02)
            finally:
                self.stop_event.set()
                for agent in self.planning_agents:
                    agent.client.cancel()
                # The planner may still be inside a Responses request or a
                # speculative native preflight.  Always join it before
                # releasing ``probe`` and the live MuJoCo/EGL owner; letting
                # that worker outlive the native objects can race HDF5/MuJoCo
                # destructors and leave a corrupt receipt (or segfault at
                # interpreter shutdown).  Cancellation still prevents queued
                # work, while the generation token prevents any late result
                # from committing an action.
                planner.shutdown(wait=True, cancel_futures=True)
                self.trace.finish(self.status,self.error)
                if self.probe is not None:
                    self.probe.close()
                    self.probe = None
                if hasattr(self, "env"):
                    if getattr(self, "guard", None) is not None:
                        self.physics_summary = self.guard.summary()
                    if getattr(self.env, "data_quality", None) is not None:
                        self.data_quality = dict(self.env.data_quality)
                    # robosuite's MjSim.free() removes the offscreen context,
                    # but the context may still be referenced by the owner
                    # thread until interpreter teardown.  Detach it before
                    # freeing the MuJoCo model, then let its destructor run
                    # while EGL is still initialized.  This avoids deferred
                    # EGL/MuJoCo destruction (and the resulting exit-time
                    # segfault) after a long rendered episode.
                    sim = getattr(self.env, "sim", None)
                    render_context = getattr(sim, "_render_context_offscreen", None)
                    if sim is not None and render_context is not None:
                        try:
                            render_context.gl_ctx.make_current()
                        except Exception:
                            pass
                        sim._render_context_offscreen = None
                    self.env.close()
                    # Keep destruction deterministic.  Calling a full cyclic
                    # GC here can finalize MuJoCo/EGL and h5py extension
                    # objects in an order chosen by the collector, which is
                    # the source of exit-time ObjectID/segmentation faults
                    # after a long native episode.  The owner thread has
                    # already joined the planner and explicitly closed both
                    # native environments, so normal reference counting is
                    # the safer release path.
                    self.env = None
                    render_context = None
                    # The runtime keeps these adapters for status reporting,
                    # but each of them owns a strong reference to the native
                    # RoboCasa environment.  Leaving that reference reachable
                    # until interpreter shutdown defers MuJoCo/EGL destruction
                    # to extension-module finalization (which is the source
                    # of the long-episode exit-time segfault).  The owner
                    # thread has finished all rendering and planning work, so
                    # release the adapters explicitly while their native
                    # dependencies are still initialized.
                    self.bridge = None
                    self.executor = None
                    self.guard = None

    @staticmethod
    def _append(writer, key, value):
        value = np.asarray(value)
        if key not in writer:
            writer.create_dataset(key, shape=(0, *value.shape), maxshape=(None, *value.shape),
                                  dtype=value.dtype, chunks=(1, *value.shape), compression="lzf")
        dataset = writer[key]
        dataset.resize(len(dataset) + 1, axis=0)
        dataset[-1] = value

    @traced('recording_start')
    def _begin_recording(self):
        writer = h5py.File(self.run_dir / 'episode.h5', 'x')
        self.recording = {'schemaVersion': 1, 'id': self.id, 'taskId': self.directory.name,
            'taskName': self.env.task_name, 'robotName': self.env.robots[0].robot_model.__class__.__name__,
            'model': self.agent.reported_model if self.agent else None, 'source': self.model,
            'status': 'recording', 'taskStatus': 'running', 'accepted': False,
            'createdAtUnix':self.started_at,'runStartedAtUnix':self.run_started_at,
            'startedAtUnix': time.time(), 'outputDirectory': str(self.run_dir), 'frameCount': 0}
        if self.native_task_state is not None:
            self.recording.update(actualInstruction=self.env.get_ep_meta().get('lang'),
                category=self.env.admission['category'], episodeOrigin='native-local-reset',
                catalogInstruction=self.env.admission['source'].get('instruction'),
                nativeModelDigest=self.env.reset_identity)
        save_manifest(self.run_dir, self.recording)
        try:
            model = self.env.sim.model
            schema = [{'name': model.joint(i).name or f'joint_{i}',
                       'type': int(model.jnt_type[i]), 'qposIndex': int(model.jnt_qposadr[i]),
                       'qvelIndex': int(model.jnt_dofadr[i]),
                       'unit': 'rad' if int(model.jnt_type[i]) == 3 else
                               'm' if int(model.jnt_type[i]) == 2 else 'mixed'}
                      for i in range(model.njnt)]
            writer.attrs.update(schema='synreal-local-native/3', accepted=False, complete=False,
                task=self.directory.name, action_source='agent', controller='robosuite-native',
                model_digest=self.digest, data_quality=json.dumps(self.env.data_quality),
                joint_schema=json.dumps(schema),
                actuator_schema=json.dumps([{'name': model.actuator(i).name,
                    'ctrlrange': model.actuator_ctrlrange[i].tolist()} for i in range(model.nu)]),
                action_schema=json.dumps(dict(self.env.robots[0].composite_controller._action_split_indexes)),
                control_frequency_hz=20, physics_timestep=float(model.opt.timestep),
                recording_started_at=self.recording['startedAtUnix'])
            writer.attrs['interactive_replay_schema'] = 'synreal-interactive-replay/1'
            writer.attrs['body_schema'] = json.dumps([
                {'id': int(i), 'name': model.body(i).name or f'body_{i}'}
                for i in range(model.nbody)
            ])
            writer.attrs['scene_identity'] = json.dumps({
                'taskFilter': self.env.task_name, 'taskName': self.env.task_name,
                'layoutId': int(self.env.layout_id), 'styleId': int(self.env.style_id),
                'seed': 0, 'modelDigest': self.digest,
            })
            camera = self._frame_metadata()['camera']
            scene = save_scene(self.run_dir,model._model,json.loads(writer.attrs['scene_identity']),camera)
            writer.attrs['scene_digest'] = scene['modelDigest']
            writer.attrs['scene_identity'] = json.dumps(scene['sceneIdentity'])
            self.recording.update(recordingMode='state',sceneFile='scene.mjb')
            self._render(main=True)
            self._trace_physics()
            self._record_observation(writer)
            if callable(getattr(self.env, 'capture_task_state', None)):
                self.initial_task_state = self.env.capture_task_state()
            return writer
        except Exception:
            self._stop_physics_trace()
            writer.close()
            raise

    @traced('recording_close')
    def _close_recording(self, writer, *, complete):
        self._stop_physics_trace()
        writer.attrs.update(complete=complete, native_success=self.native_success,
                            predicate_bindings=json.dumps(self.env.predicate_bindings),
                            recording_stopped_at=time.time())
        writer.create_dataset('physics/operations', data=np.asarray(self.physics_operations, dtype=np.uint8))
        writer.create_dataset('physics/operation_ctrl', data=np.asarray(self.physics_operation_controls))
        if self.initial_task_state is not None:
            writer.attrs['native_semantic_operations'] = json.dumps(self.semantic_operations)
        frames = len(writer.get('observations/time', []))
        writer.close()
        self.recording.update(status='captured', stoppedAtUnix=time.time(), frameCount=frames)
        save_manifest(self.run_dir, self.recording)

    @traced('record_observation')
    def _record_observation(self, writer):
        # The owner measured the predicate at this boundary. Evaluating it
        # again just to record it can advance a stateful task twice per step.
        if hasattr(self.env, '_check_success'):
            self._append(writer, 'observations/native_success', self.native_success)
        for name in ("qpos", "qvel"):
            self._append(writer, "observations/" + name, getattr(self.env.sim.data, name))
        self._append(writer, "observations/time", self.env.sim.data.time)
        self._append(writer, "observations/physics_offset", len(writer.get("physics/ctrl", [])))
        self._append(writer, "observations/operation_offset", len(self.physics_operations))
        self._append(writer, "observations/image_time", self.env.sim.data.time)
        for name in ('ctrl', 'qfrc_actuator', 'actuator_force', 'qacc'):
            self._append(writer, 'observations/' + name, getattr(self.env.sim.data, name))
        model, data = self.env.sim.model._model, self.env.sim.data._data
        state = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        self._append(writer, "observations/integration_state", state)
        self._append(writer, "observations/body_xpos", data.xpos)
        self._append(writer, "observations/body_xquat", data.xquat)
        state_only = writer.attrs.get('schema') == 'synreal-local-native/3'
        if state_only:
            for field in VISUAL_FIELDS:
                value = getattr(model,field)
                if value.size: self._append(writer,'observations/'+field,value)
        else:
            for camera in ("agentview", "wrist", "rightview"):
                self._append(writer, "observations/" + camera + "_rgb", self.rgb[camera])
        if 'main' in self.rgb:
            if not state_only: self._append(writer, 'observations/main_rgb', self.rgb['main'])
            self._append(writer, 'observations/main_camera', [*self.main_camera.lookat,
                self.main_camera.distance, self.main_camera.azimuth, self.main_camera.elevation,
                float(self.env.sim.model.vis.global_.fovy)])

    def _trace_physics(self):
        """Capture the actual split-step/forward order, including controllers."""
        sim = self.env.sim
        self._physics_trace_originals = {}
        for name, kind in (("forward", 1), ("step1", 2), ("step2", 3)):
            original = getattr(sim, name)
            self._physics_trace_originals[name] = original
            def traced(original=original, kind=kind):
                self.physics_operations.append(kind)
                self.physics_operation_controls.append(sim.data.ctrl.copy())
                return original()
            setattr(sim, name, traced)
        if callable(getattr(self.env, 'capture_task_state', None)):
            native = self.env.native
            self._semantic_originals = {name:getattr(native,name) for name in ('_post_action','_check_success')}
            depth = [0]
            for name,kind in (('_post_action',4),('_check_success',5)):
                original = self._semantic_originals[name]
                def semantic(*args, original=original, kind=kind, **kwargs):
                    if depth[0]: return original(*args,**kwargs)
                    index=len(self.physics_operations)
                    self.physics_operations.append(kind)
                    self.physics_operation_controls.append(sim.data.ctrl.copy())
                    self.semantic_operations.append({'operation':index,'action':np.asarray(args[0]).tolist() if kind==4 else None})
                    # Forward calls inside semantics are replayed by the native
                    # method, not twice as separate primitive operations.
                    active={n:getattr(sim,n) for n in self._physics_trace_originals}
                    for n,fn in self._physics_trace_originals.items():setattr(sim,n,fn)
                    depth[0]+=1
                    try:return original(*args,**kwargs)
                    finally:
                        depth[0]-=1
                        for n,fn in active.items():setattr(sim,n,fn)
                setattr(native,name,semantic)

    def _stop_physics_trace(self):
        """Restore simulator hooks after the final recorded observation."""
        for name, original in getattr(self, '_physics_trace_originals', {}).items():
            setattr(self.env.sim, name, original)
        self._physics_trace_originals = {}
        for name,original in getattr(self,'_semantic_originals',{}).items():
            setattr(self.env.native,name,original)
        self._semantic_originals = {}

    @traced('physics_control')
    def _physics_step(self, writer, action, initial_warnings, allowed):
        sim = self.env.sim
        self.guard.allow(allowed)
        original = sim.step2
        def step2():
            self._append(writer, "physics/ctrl", sim.data.ctrl.copy())
            self._append(writer, "physics/time", sim.data.time)
            original()
            self.guard.check()
        sim.step2 = step2
        try:
            self.executor.step(action)
        finally:
            sim.step2 = original

    @traced('tracking_check')
    def _lightweight_execution_check(self, target):
        """Check only live tracking while NativePhysicsGuard checks physics.

        Full route legality is certified once in the independent preflight.
        During execution we avoid another expensive copy and inspect only the
        measured EEF error; contacts, limits, finite-state and force checks
        remain in NativePhysicsGuard on every native physics substep.
        """
        site = self.env.robots[0].eef_site_id["right"]
        position_error = float(np.linalg.norm(
            self.env.sim.data.site_xpos[site] - target.position_world))
        self.lightweight_checks += 1
        self.max_tracking_error = max(self.max_tracking_error, position_error)
        if position_error > .08:
            raise RuntimeError(
                f"Live EEF tracking error {position_error:.3f} m exceeds 0.08 m")
