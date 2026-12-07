"""Physics-based 500 Hz energy metering for multimodal MMUAV locomotion.

Integrates rotor propulsion, crawling servo, suction adhesion, and onboard
avionics power over each real simulation step without mutating physics state.
Default constants come from ``env/mmuav.xml`` (F80 KV2200 + T6143 6.1-inch
propellers, Jetson onboard compute) combined with standard actuator efficiency
assumptions; real hardware measurements can override ``EnergyConfig`` directly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import mujoco
import numpy as np


ROTOR_ACTUATOR_NAMES = (
    "motor_upleft",
    "motor_bottomleft",
    "motor_bottomright",
    "motor_upright",
)
ADHESION_ACTUATOR_NAMES = (
    "adhesionUpLeft",
    "adhesionBottomLeft",
    "adhesionBottomRight",
    "adhesionUpRight",
)
SERVO_ACTUATOR_NAME = "servo"
FLIGHT_STATE_KEYS = ("on_ground", "hovering", "fly_agent", "crawling")

_ADHESION_MODE_DEFAULTS = {
    "low_power_hold": (0.5, 1.0),  # (hold W/cup, switch pulse J/cup)
    "active_pump": (3.5, 0.0),
    "passive": (0.0, 0.0),
}
_VALID_ROTOR_MODELS = ("momentum_fom", "xml_torque")
_KRPM_TO_RAD_S = 1000.0 * 2.0 * math.pi / 60.0


def _require_positive_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")


def _require_nonnegative_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")


@dataclass(frozen=True)
class EnergyConfig:
    """Immutable physical and electrical power parameters for EnergyMeter."""

    # Rotor propulsion (default: momentum theory + FoM + motor/ESC efficiency)
    rotor_model: str = "momentum_fom"
    propeller_radius_m: float = 0.07747  # T6143 6.1-inch prop radius
    air_density_kg_m3: float = 1.225
    figure_of_merit: float = 0.65
    motor_esc_efficiency: float = 0.80

    # Crawling linkage servo (joint_upper_link)
    servo_idle_power_w: float = 0.5
    servo_efficiency: float = 0.60
    servo_stall_loss_coef: float = 0.15  # W / (N*m)^2 copper/holding loss

    # Four-cup adhesion subsystem
    adhesion_mode: str = "low_power_hold"
    adhesion_hold_power_per_cup_w: float | None = None
    adhesion_switch_energy_j: float | None = None
    adhesion_switch_duration_s: float = 0.2  # used only for smooth peak power reporting

    # Onboard compute and sensors (Jetson module in env/mmuav.xml)
    avionics_power_w: float = 15.0
    is_estimated: bool = True

    def __post_init__(self) -> None:
        if self.rotor_model not in _VALID_ROTOR_MODELS:
            raise ValueError(f"rotor_model must be one of {_VALID_ROTOR_MODELS}")
        if self.adhesion_mode not in _ADHESION_MODE_DEFAULTS:
            raise ValueError(
                f"adhesion_mode must be one of {tuple(_ADHESION_MODE_DEFAULTS)}"
            )
        _require_positive_finite("propeller_radius_m", self.propeller_radius_m)
        _require_positive_finite("air_density_kg_m3", self.air_density_kg_m3)
        _require_positive_finite("figure_of_merit", self.figure_of_merit)
        if self.figure_of_merit > 1.0:
            raise ValueError("figure_of_merit must be in (0, 1]")
        _require_positive_finite("motor_esc_efficiency", self.motor_esc_efficiency)
        if self.motor_esc_efficiency > 1.0:
            raise ValueError("motor_esc_efficiency must be in (0, 1]")
        _require_nonnegative_finite("servo_idle_power_w", self.servo_idle_power_w)
        _require_positive_finite("servo_efficiency", self.servo_efficiency)
        if self.servo_efficiency > 1.0:
            raise ValueError("servo_efficiency must be in (0, 1]")
        _require_nonnegative_finite("servo_stall_loss_coef", self.servo_stall_loss_coef)
        if self.adhesion_hold_power_per_cup_w is not None:
            _require_nonnegative_finite(
                "adhesion_hold_power_per_cup_w", self.adhesion_hold_power_per_cup_w
            )
        if self.adhesion_switch_energy_j is not None:
            _require_nonnegative_finite(
                "adhesion_switch_energy_j", self.adhesion_switch_energy_j
            )
        _require_positive_finite("adhesion_switch_duration_s", self.adhesion_switch_duration_s)
        _require_nonnegative_finite("avionics_power_w", self.avionics_power_w)
        if not isinstance(self.is_estimated, bool):
            raise ValueError("is_estimated must be a boolean")

    @property
    def effective_adhesion_hold_power_w(self) -> float:
        if self.adhesion_hold_power_per_cup_w is not None:
            return float(self.adhesion_hold_power_per_cup_w)
        return _ADHESION_MODE_DEFAULTS[self.adhesion_mode][0]

    @property
    def effective_adhesion_switch_energy_j(self) -> float:
        if self.adhesion_switch_energy_j is not None:
            return float(self.adhesion_switch_energy_j)
        return _ADHESION_MODE_DEFAULTS[self.adhesion_mode][1]

    @property
    def rotor_disk_area_m2(self) -> float:
        return math.pi * (self.propeller_radius_m ** 2)


@dataclass(frozen=True)
class EnergySnapshot:
    """Immutable point-in-time cumulative energy and instantaneous power reading."""

    sim_time_seconds: float
    total_j: float
    actuation_j: float
    rotors_j: float
    servo_j: float
    adhesion_j: float
    avionics_j: float
    instant_total_w: float
    instant_actuation_w: float
    instant_rotors_w: float
    instant_servo_w: float
    instant_adhesion_w: float
    instant_avionics_w: float
    by_flight_state_j: dict[str, float]
    actuation_by_flight_state_j: dict[str, float]
    rotor_model: str
    adhesion_mode: str
    avionics_power_w: float
    is_estimated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_j": self.total_j,
            "actuation_j": self.actuation_j,
            "sim_time_seconds": self.sim_time_seconds,
            "breakdown_j": {
                "rotors": self.rotors_j,
                "servo": self.servo_j,
                "adhesion": self.adhesion_j,
                "avionics": self.avionics_j,
            },
            "instant_power_w": {
                "total": self.instant_total_w,
                "actuation": self.instant_actuation_w,
                "rotors": self.instant_rotors_w,
                "servo": self.instant_servo_w,
                "adhesion": self.instant_adhesion_w,
                "avionics": self.instant_avionics_w,
            },
            "by_flight_state_j": dict(self.by_flight_state_j),
            "actuation_by_flight_state_j": dict(self.actuation_by_flight_state_j),
            "model": {
                "rotor_model": self.rotor_model,
                "adhesion_mode": self.adhesion_mode,
                "avionics_power_w": self.avionics_power_w,
                "is_estimated": self.is_estimated,
            },
        }


@dataclass(frozen=True)
class EnergyDelta:
    """Energy and power summary over a finite execution span."""

    total_j: float
    actuation_j: float
    elapsed_seconds: float
    mean_power_w: float
    mean_actuation_power_w: float
    peak_power_w: float
    peak_actuation_power_w: float
    rotors_j: float
    servo_j: float
    adhesion_j: float
    avionics_j: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_j": self.total_j,
            "actuation_j": self.actuation_j,
            "elapsed_seconds": self.elapsed_seconds,
            "mean_power_w": self.mean_power_w,
            "mean_actuation_power_w": self.mean_actuation_power_w,
            "peak_power_w": self.peak_power_w,
            "peak_actuation_power_w": self.peak_actuation_power_w,
            "breakdown_j": {
                "rotors": self.rotors_j,
                "servo": self.servo_j,
                "adhesion": self.adhesion_j,
                "avionics": self.avionics_j,
            },
        }


class _ActiveSpan:
    __slots__ = ("start", "peak_total_w", "peak_actuation_w", "stepped")

    def __init__(self, start: EnergySnapshot) -> None:
        self.start = start
        self.peak_total_w = start.instant_total_w
        self.peak_actuation_w = start.instant_actuation_w
        self.stepped = False

    def observe(self, total_w: float, actuation_w: float) -> None:
        if not self.stepped:
            self.peak_total_w = total_w
            self.peak_actuation_w = actuation_w
            self.stepped = True
        else:
            if total_w > self.peak_total_w:
                self.peak_total_w = total_w
            if actuation_w > self.peak_actuation_w:
                self.peak_actuation_w = actuation_w


class EnergyMeter:
    """Owner-thread energy integrator attached to a single MMUAVEnv instance."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: EnergyConfig | None = None,
    ) -> None:
        self.config = config if config is not None else EnergyConfig()
        self._rotor_ids: tuple[int, ...] = ()
        self._rotor_kt: tuple[float, ...] = ()
        self._rotor_km: tuple[float, ...] = ()
        self._adhesion_ids: tuple[int, ...] = ()
        self._servo_id: int = -1
        self._servo_qvel_adr: int = -1
        self._momentum_denom = (
            self.config.figure_of_merit
            * self.config.motor_esc_efficiency
            * math.sqrt(2.0 * self.config.air_density_kg_m3 * self.config.rotor_disk_area_m2)
        )
        self._active_spans: list[_ActiveSpan] = []
        self.reset(model, data)

    def _bind_model(self, model: mujoco.MjModel) -> None:
        rotor_ids = []
        rotor_kt = []
        rotor_km = []
        for name in ROTOR_ACTUATOR_NAMES:
            act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if act_id < 0:
                raise ValueError(f"Rotor actuator not found in model: {name}")
            gear = model.actuator_gear[act_id]
            kt = float(gear[2])
            km = abs(float(gear[5]))
            if kt <= 0.0:
                raise ValueError(f"Rotor actuator {name} must have positive thrust constant gear[2]")
            rotor_ids.append(act_id)
            rotor_kt.append(kt)
            rotor_km.append(km)
        self._rotor_ids = tuple(rotor_ids)
        self._rotor_kt = tuple(rotor_kt)
        self._rotor_km = tuple(rotor_km)

        adhesion_ids = []
        for name in ADHESION_ACTUATOR_NAMES:
            act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if act_id < 0:
                raise ValueError(f"Adhesion actuator not found in model: {name}")
            adhesion_ids.append(act_id)
        self._adhesion_ids = tuple(adhesion_ids)

        servo_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, SERVO_ACTUATOR_NAME)
        if servo_id < 0:
            raise ValueError(f"Servo actuator not found in model: {SERVO_ACTUATOR_NAME}")
        self._servo_id = servo_id
        joint_id = int(model.actuator_trnid[servo_id, 0])
        if joint_id < 0:
            raise ValueError("Servo actuator is not bound to a valid joint")
        self._servo_qvel_adr = int(model.jnt_dofadr[joint_id])

    def _read_sucker_active(self, data: mujoco.MjData) -> tuple[bool, ...]:
        return tuple(bool(float(data.ctrl[idx]) > 0.5) for idx in self._adhesion_ids)

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._bind_model(model)
        self._sim_time = float(data.time)
        self._rotors_j = 0.0
        self._servo_j = 0.0
        self._adhesion_j = 0.0
        self._avionics_j = 0.0
        self._by_flight_state_j = {state: 0.0 for state in FLIGHT_STATE_KEYS}
        self._actuation_by_flight_state_j = {state: 0.0 for state in FLIGHT_STATE_KEYS}
        self._prev_sucker_active = self._read_sucker_active(data)
        self._active_spans.clear()

        p_rotors, p_servo, p_adhesion, p_avionics = self._instantaneous_power(data, switches=0)
        self._instant_rotors_w = p_rotors
        self._instant_servo_w = p_servo
        self._instant_adhesion_w = p_adhesion
        self._instant_avionics_w = p_avionics

    def _rotor_power(self, data: mujoco.MjData) -> float:
        total = 0.0
        if self.config.rotor_model == "momentum_fom":
            denom = self._momentum_denom
            for act_id, kt in zip(self._rotor_ids, self._rotor_kt):
                u = float(data.ctrl[act_id])
                if u > 0.0:
                    thrust = kt * u
                    total += (thrust * math.sqrt(thrust)) / denom
        else:
            eff = self.config.motor_esc_efficiency
            for act_id, km in zip(self._rotor_ids, self._rotor_km):
                u = float(data.ctrl[act_id])
                if u > 0.0:
                    omega = _KRPM_TO_RAD_S * math.sqrt(u)
                    total += (km * u * omega) / eff
        return total

    def _servo_power(self, data: mujoco.MjData) -> float:
        tau = float(data.actuator_force[self._servo_id])
        qdot = float(data.qvel[self._servo_qvel_adr])
        mech = max(0.0, tau * qdot) / self.config.servo_efficiency
        stall = self.config.servo_stall_loss_coef * (tau * tau)
        return self.config.servo_idle_power_w + mech + stall

    def _instantaneous_power(
        self, data: mujoco.MjData, *, switches: int
    ) -> tuple[float, float, float, float]:
        p_rotors = self._rotor_power(data)
        p_servo = self._servo_power(data)
        active_cups = sum(1 for idx in self._adhesion_ids if float(data.ctrl[idx]) > 0.5)
        p_adhesion = active_cups * self.config.effective_adhesion_hold_power_w
        if switches > 0:
            switch_j = self.config.effective_adhesion_switch_energy_j
            if switch_j > 0.0:
                p_adhesion += switches * (switch_j / self.config.adhesion_switch_duration_s)
        p_avionics = self.config.avionics_power_w
        return p_rotors, p_servo, p_adhesion, p_avionics

    def step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        dt: float | None = None,
        flight_state: str | None = None,
    ) -> None:
        step_dt = float(model.opt.timestep) if dt is None else float(dt)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            return
        current_suckers = self._read_sucker_active(data)
        switches = sum(
            1 for prev, curr in zip(self._prev_sucker_active, current_suckers) if prev != curr
        )
        self._prev_sucker_active = current_suckers

        p_rotors = self._rotor_power(data)
        p_servo = self._servo_power(data)
        active_cups = sum(1 for active in current_suckers if active)
        p_adhesion_hold = active_cups * self.config.effective_adhesion_hold_power_w
        switch_j = switches * self.config.effective_adhesion_switch_energy_j
        p_adhesion_instant = p_adhesion_hold + (
            (switch_j / self.config.adhesion_switch_duration_s) if switch_j > 0.0 else 0.0
        )
        p_avionics = self.config.avionics_power_w

        d_rotors_j = p_rotors * step_dt
        d_servo_j = p_servo * step_dt
        d_adhesion_j = p_adhesion_hold * step_dt + switch_j
        d_avionics_j = p_avionics * step_dt
        d_actuation_j = d_rotors_j + d_servo_j + d_adhesion_j
        d_total_j = d_actuation_j + d_avionics_j

        self._sim_time = float(data.time)
        self._rotors_j += d_rotors_j
        self._servo_j += d_servo_j
        self._adhesion_j += d_adhesion_j
        self._avionics_j += d_avionics_j

        if flight_state is not None:
            self._by_flight_state_j[flight_state] = (
                self._by_flight_state_j.get(flight_state, 0.0) + d_total_j
            )
            self._actuation_by_flight_state_j[flight_state] = (
                self._actuation_by_flight_state_j.get(flight_state, 0.0) + d_actuation_j
            )

        self._instant_rotors_w = p_rotors
        self._instant_servo_w = p_servo
        self._instant_adhesion_w = p_adhesion_instant
        self._instant_avionics_w = p_avionics

        if self._active_spans:
            actuation_w = p_rotors + p_servo + p_adhesion_instant
            total_w = actuation_w + p_avionics
            for span in self._active_spans:
                span.observe(total_w, actuation_w)

    def snapshot(self) -> EnergySnapshot:
        actuation_j = self._rotors_j + self._servo_j + self._adhesion_j
        total_j = actuation_j + self._avionics_j
        instant_actuation_w = (
            self._instant_rotors_w + self._instant_servo_w + self._instant_adhesion_w
        )
        instant_total_w = instant_actuation_w + self._instant_avionics_w
        return EnergySnapshot(
            sim_time_seconds=self._sim_time,
            total_j=total_j,
            actuation_j=actuation_j,
            rotors_j=self._rotors_j,
            servo_j=self._servo_j,
            adhesion_j=self._adhesion_j,
            avionics_j=self._avionics_j,
            instant_total_w=instant_total_w,
            instant_actuation_w=instant_actuation_w,
            instant_rotors_w=self._instant_rotors_w,
            instant_servo_w=self._instant_servo_w,
            instant_adhesion_w=self._instant_adhesion_w,
            instant_avionics_w=self._instant_avionics_w,
            by_flight_state_j=dict(self._by_flight_state_j),
            actuation_by_flight_state_j=dict(self._actuation_by_flight_state_j),
            rotor_model=self.config.rotor_model,
            adhesion_mode=self.config.adhesion_mode,
            avionics_power_w=self.config.avionics_power_w,
            is_estimated=self.config.is_estimated,
        )

    def start_span(self) -> _ActiveSpan:
        span = _ActiveSpan(self.snapshot())
        self._active_spans.append(span)
        return span

    def cancel_span(self, span: _ActiveSpan) -> None:
        try:
            self._active_spans.remove(span)
        except ValueError:
            pass

    def finish_span(self, span: _ActiveSpan) -> EnergyDelta:
        self.cancel_span(span)
        end = self.snapshot()
        return self.delta(
            span.start,
            end,
            peak_power_w=span.peak_total_w,
            peak_actuation_power_w=span.peak_actuation_w,
        )

    @staticmethod
    def delta(
        start: EnergySnapshot,
        end: EnergySnapshot,
        *,
        peak_power_w: float | None = None,
        peak_actuation_power_w: float | None = None,
    ) -> EnergyDelta:
        elapsed = max(0.0, end.sim_time_seconds - start.sim_time_seconds)
        rotors_j = max(0.0, end.rotors_j - start.rotors_j)
        servo_j = max(0.0, end.servo_j - start.servo_j)
        adhesion_j = max(0.0, end.adhesion_j - start.adhesion_j)
        avionics_j = max(0.0, end.avionics_j - start.avionics_j)
        actuation_j = rotors_j + servo_j + adhesion_j
        total_j = actuation_j + avionics_j
        mean_power_w = total_j / elapsed if elapsed > 0.0 else 0.0
        mean_actuation_power_w = actuation_j / elapsed if elapsed > 0.0 else 0.0
        resolved_peak_total = (
            max(mean_power_w, float(peak_power_w))
            if peak_power_w is not None
            else max(mean_power_w, start.instant_total_w, end.instant_total_w)
        )
        resolved_peak_actuation = (
            max(mean_actuation_power_w, float(peak_actuation_power_w))
            if peak_actuation_power_w is not None
            else max(
                mean_actuation_power_w,
                start.instant_actuation_w,
                end.instant_actuation_w,
            )
        )
        return EnergyDelta(
            total_j=total_j,
            actuation_j=actuation_j,
            elapsed_seconds=elapsed,
            mean_power_w=mean_power_w,
            mean_actuation_power_w=mean_actuation_power_w,
            peak_power_w=resolved_peak_total,
            peak_actuation_power_w=resolved_peak_actuation,
            rotors_j=rotors_j,
            servo_j=servo_j,
            adhesion_j=adhesion_j,
            avionics_j=avionics_j,
        )
