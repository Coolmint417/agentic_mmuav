"""Single-owner simulation thread; runners never call env.step()."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
import queue
import threading
import time

from agent.state_machine import AgentState, ThinkOutcome
from env.flight_state_machine import FlightState
from env.scenes import get_scene, load_scene_model
from env.mmuav_env import MMUAVEnv, POSITION_AUTO_NONE
from observations import MuJoCoObservationProvider, ObservationConfig, collect_for_agent
from observations.process import ProcessObservation
from tools import AggressivePerchTool, AggressiveTakeoffTool, CrawlTool, FlyWaypointTool, LandTool, TakeoffTool, DetectPlanesConfig, DetectPlanesTool
from tools.tasks import PlanningRequest, ComputationRequest, attach_energy
from .events import EventBus, describe_error
from .preview import PreviewRenderer, WorldCamera


@dataclass(frozen=True)
class RuntimeConfig:
    realtime: bool = True
    preview_enabled: bool = True
    preview_fps: float = 30.0
    preview_width: int = 1280
    preview_height: int = 960
    observation_width: int = 224
    observation_height: int = 224

    def __post_init__(self):
        if not 0 < self.preview_fps <= 60:
            raise ValueError("preview_fps must be in (0, 60]")
        ObservationConfig(self.preview_width, self.preview_height)
        ObservationConfig(self.observation_width, self.observation_height)


class EnvironmentRuntime:
    """Own environment, state machines, render contexts and cooperative tools.

    Public operations are marshalled to the owner thread. Trajectory solving
    uses a separate worker so RC polling and physical control remain active.
    Only this service advances the simulation in the interactive application.
    """

    def __init__(self, config=None, *, events=None, environment_factory=MMUAVEnv):
        self.config = config or RuntimeConfig()
        self.events = events or EventBus()
        self._factory = environment_factory
        self._commands = queue.Queue()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._status = {"ready": False, "authorized": False, "error": None}
        self._frame = None
        self._camera = "fpv_camera"
        self._cancel_callback = None
        self._active = None
        self._process_pending = None
        self._plane_pending = None
        self._plane_cache = None  # Only the latest observation's masks/boundaries.
        self._plane_config = DetectPlanesConfig()
        self._process_interval = 1.0
        self._thread = None

    def start(self):
        if self._thread is not None:
            raise RuntimeError("EnvironmentRuntime can only be started once")
        self._thread = threading.Thread(
            target=self._run, name="environment-runtime", daemon=True
        )
        self._thread.start()

    def wait_ready(self, timeout=15):
        if not self._ready.wait(timeout):
            raise TimeoutError("Environment initialization timed out")
        if self.get_status().get("error"):
            raise RuntimeError(self.get_status()["error"])

    def get_status(self):
        with self._lock:
            return dict(self._status)

    def get_preview(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def set_cancel_callback(self, callback):
        self._cancel_callback = callback

    def set_sucker_states(self, states):
        """Change adhesion commands on the owner thread, without a turn gate."""
        states = tuple(states) if isinstance(states, (list, tuple)) else states

        def change():
            result = self._env.set_sucker_states(states)
            self._publish_snapshot()
            return result

        return self._post(change)

    def _post(self, function):
        if self._stop.is_set() or self._thread is None or not self._thread.is_alive():
            raise RuntimeError("Environment runtime is not running")
        future = Future()
        self._commands.put((function, future))
        return future

    def _invoke(self, function, timeout=15):
        future = self._post(function)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()  # Do not execute a delayed request after its caller gives up.
            raise

    def _validate_turn(self, turn_id):
        self._env.require_agent_control()
        agent = self._env.agent_state_machine
        if (
            agent.turn_id != turn_id
            or agent.termination_requested
            or agent.state is AgentState.END
        ):
            raise RuntimeError("Agent turn was cancelled or replaced")

    def begin_turn(self, *, include_depth=False, depth_size=56, process_sample_interval=1.0,
                   save_annotated_rgb=True, plane_detection_width=640, plane_detection_height=480):
        # Validate before changing any turn state.
        ProcessObservation.validate_interval(process_sample_interval)
        plane_config = replace(self._plane_config, width=plane_detection_width,
                               height=plane_detection_height, save_annotated_rgb=save_annotated_rgb)
        def begin():
            self._env.require_agent_control()  # Read Axis4 before any prompt is sent.
            config = replace(
                self._observer.config,
                include_depth=include_depth,
                depth_size=depth_size,
            )
            if config != self._observer.config:
                new_observer = MuJoCoObservationProvider(self._env, config)
                self._observer.close()
                self._observer = new_observer
            agent = self._env.agent_state_machine
            agent.start_turn()
            self._process_pending = None
            self._plane_pending = self._plane_cache = None
            self._plane_config = plane_config
            self._process_interval = process_sample_interval
            return agent.turn_id, self._observer.collect()

        return self._invoke(begin)

    def validate_turn(self, turn_id):
        return self._invoke(lambda: self._validate_turn(turn_id))

    def finish_turn(self, turn_id):
        def finish():
            self._validate_turn(turn_id)
            self._env.agent_state_machine.complete_think(ThinkOutcome.FINAL)
            self._publish_snapshot()

        return self._invoke(finish)

    def collect_observation(self, turn_id):
        def collect():
            self._validate_turn(turn_id)
            plane_pending, self._plane_pending = self._plane_pending, None
            packet = collect_for_agent(
                self._observer, self._env,
                packet=plane_pending[1] if plane_pending is not None and plane_pending[0] == turn_id else None)
            pending, self._process_pending = self._process_pending, None
            if pending is not None and pending[0] == turn_id:
                packet = pending[1].attach(packet)
            return packet

        return self._invoke(collect)

    def execute_tool(self, command, turn_id):
        completion = Future()

        def start():
            self._validate_turn(turn_id)
            if self._active is not None:
                raise RuntimeError("Another tool is running")
            registry = {
                tool.name: tool for tool in (TakeoffTool, LandTool, FlyWaypointTool, CrawlTool, AggressivePerchTool, AggressiveTakeoffTool, DetectPlanesTool)
            }
            Tool = registry[command["tool"]]
            cancel_event = threading.Event()
            if Tool is DetectPlanesTool:
                tool = Tool(self._env, self._env.agent_state_machine,
                            capture=self._observer.capture_rgbd, deliver=self._deliver_planes,
                            config=self._plane_config, cancel_event=cancel_event)
            else:
                tool = Tool(self._env, self._env.agent_state_machine)
            self._env.agent_state_machine.complete_think(ThinkOutcome.TOOL)
            self._process_pending = None
            self._plane_pending = None
            energy_meter = getattr(self._env, "energy_meter", None)
            energy_span = energy_meter.start_span() if energy_meter is not None else None
            start_energy = energy_span.start if energy_span is not None else None
            self._active = {
                "turn_id": turn_id,
                "process": None if Tool is DetectPlanesTool else ProcessObservation(
                    command["tool"],
                    self._env.observe()["time"],
                    self._process_interval,
                    start_energy=start_energy,
                ),
                "cancel_event": cancel_event,
                "task": tool.iter_execute(command),
                "completion": completion,
                "planning": None,
                "energy_span": energy_span,
            }

        self._invoke(start)
        return completion

    def _deliver_planes(self, turn_id, packet, detection):
        self._validate_turn(turn_id)
        self._plane_pending = (turn_id, packet)
        self._plane_cache = detection

    def cancel_turn(self, reason="用户终止任务"):
        # Nonblocking: a busy UI/model thread must never block RC handover.
        if (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop.is_set()
        ):
            future = Future()
            self._commands.put((lambda: self._cancel_now(reason), future))

    def set_camera(self, camera):
        if camera not in {"fpv_camera", "world_camera", "depth_camera"}:
            raise ValueError("Unsupported preview camera")
        return self._post(lambda: self._change_camera(camera))

    def reload_scene(self, scene_id):
        """Reload between turns, on the same GL/physics owner thread."""
        get_scene(scene_id)

        def reload():
            if (
                self._active is not None
                or self._env.agent_state_machine.state is not AgentState.END
            ):
                raise RuntimeError("请先终止当前任务，等待模型退出后再重载环境。")
            # A malformed map leaves the current environment and renderers usable.
            model = load_scene_model(scene_id)
            observer_config = self._observer.config
            if self._preview is not None:
                self._preview.close()
                self._preview = None
            self._observer.close()
            self._process_pending = None
            self._plane_pending = self._plane_cache = None
            self._env.reload_scene(scene_id, scene_model=model)
            self._world_camera = WorldCamera(self._env.model, self._env.data)
            self._observer = MuJoCoObservationProvider(self._env, observer_config)
            with self._lock:
                self._frame = None
            self._publish_snapshot()
            self.events.publish("scene_changed", {"scene_id": scene_id})

        return self._invoke(reload, timeout=60)

    def _change_camera(self, camera):
        self._camera = camera
        with self._lock:
            self._frame = None
        self._publish_snapshot()

    def move_world_camera(self, action, dx, dy):
        def move():
            if self._camera == "world_camera":
                self._world_camera.move(action, dx, dy)
                self._publish_snapshot()

        return self._post(move)

    def set_world_camera_fov(self, value):
        def change():
            self._world_camera.set_fov(value)
            self._publish_snapshot()

        return self._post(change)

    def reset_world_camera(self):
        def reset():
            self._world_camera.reset()
            self._publish_snapshot()

        return self._post(reset)

    def _cancel_task(self, reason):
        self._process_pending = None
        self._plane_pending = self._plane_cache = None
        active, self._active = self._active, None
        if active is not None:
            active["cancel_event"].set()
            if active["planning"] is not None:
                active["planning"].cancel()
            # A require_agent_control() inside the generator may detect the
            # RC edge reentrantly. Do not close a currently executing generator.
            if not active["task"].gi_running:
                active["task"].close()
            delta = None
            span = active.get("energy_span")
            if span is not None and self._env is not None:
                active["energy_span"] = None
                delta = self._env.energy_meter.finish_span(span)
            if not active["completion"].done():
                active["completion"].set_result(
                    attach_energy({"status": "terminated", "reason": reason}, delta)
                )

    def _cancel_now(self, reason):
        agent = self._env.agent_state_machine
        was_moving = (
            self._env.flight_state_machine.state is FlightState.FLY_AGENT
            or self._env.get_position_auto_mode() != POSITION_AUTO_NONE
        )
        agent.terminate(reason)
        if self._env.agent_control_enabled:
            self._env.hold_position()
            if was_moving:
                self._env.flight_state_machine.transition_to(FlightState.HOVERING)
        self._cancel_task(reason)
        self._publish_snapshot()

    def _authority_revoked(self):
        self._cancel_task("Axis4 已撤销 agent 授权")
        self._publish_snapshot()
        if self._cancel_callback is not None:
            self._cancel_callback("Axis4 已撤销 agent 授权，已恢复手动控制。")

    def _advance_task(self):
        active = self._active
        if active is None:
            return
        try:
            if (active["process"] is not None and self._env.agent_control_enabled
                    and self._env.agent_state_machine.state is AgentState.EXECUTE):
                active["process"].sample(self._observer, self._env.observe()["time"])
            planning = active["planning"]
            if planning is not None:
                if not planning.done():
                    return
                active["planning"] = None
                try:
                    result = planning.result()
                except Exception as exc:
                    request = active["task"].throw(exc)
                else:
                    request = active["task"].send(result)
            else:
                request = next(active["task"])
            if self._active is not active:
                active["task"].close()
                return
            if isinstance(request, (PlanningRequest, ComputationRequest)):
                active["planning"] = self._planner.submit(request.compute)
        except StopIteration as done:
            delta = None
            span = active.get("energy_span")
            if span is not None and self._env is not None:
                active["energy_span"] = None
                delta = self._env.energy_meter.finish_span(span)
            if self._active is active:
                if active["process"] is not None:
                    active["process"].end_time = self._env.observe()["time"]
                    self._process_pending = (active["turn_id"], active["process"])
                self._active = None
            if not active["completion"].done():
                active["completion"].set_result(attach_energy(done.value, delta))
        except Exception as exc:
            span = active.get("energy_span")
            if span is not None and self._env is not None:
                active["energy_span"] = None
                self._env.energy_meter.cancel_span(span)
            self._active = None
            if not active["completion"].done():
                active["completion"].set_exception(exc)
            self._cancel_now(str(exc))

    def _publish_snapshot(self):
        state = self._env.observe()
        agent = self._env.agent_state_machine
        energy_meter = getattr(self._env, "energy_meter", None)
        status = {
            "ready": True,
            "scene_id": self._env.scene_id,
            "error": None,
            "authorized": self._env.agent_control_enabled,
            "authority_source": self._env.control_authority_source,
            "agent_state": agent.state.value,
            "flight_state": self._env.flight_state_machine.state.value,
            "sucker_states": list(self._env.flight_state_machine.sucker_states),
            "nominal_specific_thrust_m_s2": self._env.flight_state_machine.nominal_specific_thrust,
            "control_mode": self._env.flight_state_machine.control_mode.value,
            "sim_time": state["time"],
            "position": state["position"].tolist(),
            "yaw": state["yaw"],
            "camera": self._camera,
            "world_camera": self._world_camera.state(),
        }
        if energy_meter is not None:
            status["energy"] = energy_meter.snapshot().to_dict()
        with self._lock:
            self._status = status

    def _render_preview(self):
        if not self.config.preview_enabled:
            return
        try:
            if self._preview is None:
                self._preview = PreviewRenderer(
                    self._env,
                    self._world_camera,
                    self.config.preview_width,
                    self.config.preview_height,
                )
            image = self._preview.render(self._camera)
            with self._lock:
                self._frame = image
        except Exception as exc:
            self.events.publish(
                "chat", {"role": "error", "text": "预览失败：" + describe_error(exc)}
            )
            self.config = RuntimeConfig(
                **{**vars(self.config), "preview_enabled": False}
            )

    def _run(self):
        self._env = self._observer = self._preview = None
        self._planner = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="trajectory-planner"
        )
        try:
            self._env = self._factory()
            self._world_camera = WorldCamera(self._env.model, self._env.data)
            self._env.set_model_stop_callback(self._authority_revoked)
            self._observer = MuJoCoObservationProvider(
                self._env,
                ObservationConfig(
                    width=self.config.observation_width,
                    height=self.config.observation_height,
                ),
            )
            self._publish_snapshot()
            self._ready.set()
            deadline = time.monotonic()
            next_publish = next_preview = 0.0
            while not self._stop.is_set():
                for _ in range(32):
                    try:
                        function, future = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    if future.set_running_or_notify_cancel():
                        try:
                            future.set_result(function())
                        except Exception as exc:
                            future.set_exception(exc)
                self._env.step()
                self._advance_task()
                now = time.monotonic()
                if now >= next_publish:
                    self._publish_snapshot()
                    next_publish = now + 0.05
                if now >= next_preview:
                    self._render_preview()
                    next_preview = now + 1 / self.config.preview_fps
                if self.config.realtime:
                    deadline += float(self._env.model.opt.timestep)
                    delay = deadline - time.monotonic()
                    if delay > 0:
                        self._stop.wait(delay)
                    elif delay < -0.1:
                        deadline = (
                            time.monotonic()
                        )  # Avoid catch-up bursts after rendering.
        except Exception as exc:
            error = describe_error(exc)
            with self._lock:
                self._status.update(ready=False, error=error)
            self.events.publish("chat", {"role": "error", "text": "环境运行错误：" + error})
            if self._cancel_callback is not None:
                self._cancel_callback("环境运行错误，本轮已终止。")
        finally:
            self._stop.set()
            self._ready.set()
            self._cancel_task("环境已关闭")
            while True:
                try:
                    _, future = self._commands.get_nowait()
                except queue.Empty:
                    break
                if not future.done():
                    future.set_exception(RuntimeError("Environment closed"))
            for resource in (self._preview, self._observer, self._env):
                if resource is not None:
                    resource.close()
            self._planner.shutdown(wait=False, cancel_futures=True)
            with self._lock:
                self._status["ready"] = False

    def close(self, *, wait=True):
        self._stop.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                raise TimeoutError("Environment did not stop")
