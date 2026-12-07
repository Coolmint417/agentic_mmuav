"""Headless MuJoCo multimodal energy & locomotion calibration benchmark.

Measures real simulated time, displacement, actuation energy, and total energy
across every locomotion primitive in agentic_mmuav:
  1. Takeoff, steady hover, and landing (map1)
  2. Horizontal cruise speed sweep: 0.4 / 0.8 / 1.2 m/s over 4.0 m (map1)
  3. Ground crawling: 1 / 3 / 5 steps (attached=True/False) with exact m/step
  4. Aggressive perch + 10 s perched dwell + aggressive takeoff (map6: 45/60/90 deg)
  5. Diagnostic probe: crawling directly on perched 45/60/90 deg surfaces (map6)

Writes machine-readable calibration output to:
  artifacts/diagnostics/energy_calibration.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.state_machine import AgentStateMachine, ThinkOutcome
from env.energy import EnergyConfig
from env.flight_state_machine import FlightState, FlightStateMachine
from env.mmuav_env import AgentOnlyInput, MMUAVEnv
from tools import (
    AggressivePerchTool,
    AggressiveTakeoffTool,
    CrawlTool,
    FlyWaypointTool,
    LandTool,
    TakeoffTool,
)


_AuthorizedJoystick = AgentOnlyInput


def _step_seconds(env: MMUAVEnv, seconds: float) -> None:
    steps = max(1, int(round(seconds / float(env.model.opt.timestep))))
    for _ in range(steps):
        env.step()


def _run_tool(tool, command: dict) -> dict:
    agent = tool.agent
    if agent.state.value == "end":
        agent.start_turn()
    elif agent.state.value == "observation":
        agent.complete_observation()
    agent.complete_think(ThinkOutcome.TOOL)
    result = tool.execute(command)
    if agent.state.value == "observation":
        agent.complete_observation()
    return result


def _set_hover_pose(env: MMUAVEnv, pos: list[float], yaw: float) -> None:
    env.data.qpos[:3] = np.asarray(pos, dtype=float)
    env.data.qpos[3:7] = np.array(
        [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=float
    )
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env.hold_position(pos, yaw)


def benchmark_takeoff_hover_land(config: EnergyConfig) -> dict:
    agent = AgentStateMachine()
    with MMUAVEnv(
        FlightStateMachine(FlightState.ON_GROUND),
        agent_state_machine=agent,
        joystick_reader=_AuthorizedJoystick(),
        scene_id="map1",
        energy_config=config,
    ) as env:
        env.data.qpos[:3] = [-2.0, 3.5, 0.04]
        mujoco.mj_forward(env.model, env.data)
        env.energy_meter.reset(env.model, env.data)

        takeoff_res = _run_tool(TakeoffTool(env, agent), {"tool": "takeoff"})

        # Settle 1.0 s, then measure 10.0 s steady hover.
        _step_seconds(env, 1.0)
        hover_start_pos = env.observe()["position"].copy()
        hover_span = env.energy_meter.start_span()
        _step_seconds(env, 10.0)
        hover_delta = env.energy_meter.finish_span(hover_span)
        hover_end_pos = env.observe()["position"].copy()

        land_res = _run_tool(LandTool(env, agent), {"tool": "land"})

    return {
        "takeoff": {
            "status": takeoff_res["status"],
            "elapsed_seconds": takeoff_res.get("elapsed_seconds"),
            "final_z_m": takeoff_res.get("position", [None, None, None])[2],
            "energy": takeoff_res["energy"],
        },
        "hover_10s": {
            "elapsed_seconds": hover_delta.elapsed_seconds,
            "position_drift_m": float(np.linalg.norm(hover_end_pos - hover_start_pos)),
            "energy": hover_delta.to_dict(),
        },
        "land": {
            "status": land_res["status"],
            "elapsed_seconds": land_res.get("elapsed_seconds"),
            "final_z_m": land_res.get("position", [None, None, None])[2],
            "energy": land_res["energy"],
        },
    }


def benchmark_cruise_speeds(config: EnergyConfig, distance_m: float = 4.0) -> list[dict]:
    results = []
    for speed_mps in (0.4, 0.8, 1.2):
        duration_s = round(distance_m / speed_mps, 3)
        agent = AgentStateMachine()
        with MMUAVEnv(
            FlightStateMachine(FlightState.HOVERING),
            agent_state_machine=agent,
            joystick_reader=_AuthorizedJoystick(),
            scene_id="map1",
            energy_config=config,
        ) as env:
            start_pos = [-2.0, 3.5, 1.5]
            goal_pos = [-2.0, 3.5 + distance_m, 1.5]
            _set_hover_pose(env, start_pos, yaw=math.pi / 2.0)
            _step_seconds(env, 1.0)
            env.energy_meter.reset(env.model, env.data)
            p0 = env.observe()["position"].copy()

            fly_res = _run_tool(
                FlyWaypointTool(env, agent),
                {
                    "tool": "fly_waypoint",
                    "waypoint": [
                        {
                            "time": duration_s,
                            "position": goal_pos,
                            "yaw": math.pi / 2.0,
                        }
                    ],
                },
            )
            p1 = env.observe()["position"].copy()
            actual_dist = float(np.linalg.norm(p1 - p0))
            energy = fly_res["energy"]
            results.append(
                {
                    "nominal_speed_mps": speed_mps,
                    "commanded_duration_s": duration_s,
                    "status": fly_res["status"],
                    "elapsed_seconds": fly_res.get("elapsed_seconds", energy["elapsed_seconds"]),
                    "actual_distance_m": actual_dist,
                    "effective_speed_mps": (
                        actual_dist / energy["elapsed_seconds"]
                        if energy["elapsed_seconds"] > 0
                        else 0.0
                    ),
                    "total_j_per_m": energy["total_j"] / actual_dist if actual_dist > 1e-6 else None,
                    "actuation_j_per_m": (
                        energy["actuation_j"] / actual_dist if actual_dist > 1e-6 else None
                    ),
                    "energy": energy,
                }
            )
    return results


def benchmark_ground_crawl(config: EnergyConfig) -> list[dict]:
    cases = [
        (1, True),
        (3, True),
        (5, True),
        (3, False),
    ]
    results = []
    for steps, attached in cases:
        agent = AgentStateMachine()
        with MMUAVEnv(
            FlightStateMachine(FlightState.ON_GROUND),
            agent_state_machine=agent,
            joystick_reader=_AuthorizedJoystick(),
            scene_id="map1",
            energy_config=config,
        ) as env:
            env.data.qpos[:3] = [-2.0, 3.5, 0.04]
            env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            _step_seconds(env, 0.2)
            env.energy_meter.reset(env.model, env.data)

            obs0 = env.observe()
            p0 = obs0["position"].copy()
            yaw0 = float(obs0["yaw"])

            crawl_res = _run_tool(
                CrawlTool(env, agent),
                {"tool": "crawl", "steps": steps, "attached": attached},
            )
            obs1 = env.observe()
            p1 = obs1["position"].copy()
            yaw1 = float(obs1["yaw"])
            delta_xy = p1[:2] - p0[:2]
            forward_dir = np.array([math.cos(yaw0), math.sin(yaw0)])
            left_dir = np.array([-math.sin(yaw0), math.cos(yaw0)])
            forward_m = float(np.dot(delta_xy, forward_dir))
            lateral_m = float(np.dot(delta_xy, left_dir))
            euclidean_m = float(np.linalg.norm(delta_xy))
            yaw_drift_deg = math.degrees(math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0)))
            energy = crawl_res["energy"]
            elapsed = energy["elapsed_seconds"]
            results.append(
                {
                    "steps": steps,
                    "attached_end": attached,
                    "status": crawl_res["status"],
                    "elapsed_seconds": elapsed,
                    "seconds_per_step": elapsed / steps,
                    "forward_displacement_m": forward_m,
                    "lateral_drift_m": lateral_m,
                    "euclidean_displacement_m": euclidean_m,
                    "meters_per_step": forward_m / steps,
                    "effective_speed_mps": forward_m / elapsed if elapsed > 0 else 0.0,
                    "yaw_drift_deg": yaw_drift_deg,
                    "total_j_per_step": energy["total_j"] / steps,
                    "actuation_j_per_step": energy["actuation_j"] / steps,
                    "total_j_per_m": energy["total_j"] / forward_m if forward_m > 1e-4 else None,
                    "actuation_j_per_m": (
                        energy["actuation_j"] / forward_m if forward_m > 1e-4 else None
                    ),
                    "energy": energy,
                }
            )
    return results


MAP6_PLATES = (
    {
        "name": "blue_tile_45deg",
        "angle_deg": 45.0,
        "hover_pos": [1.444365, 2.0, 3.555635],
        "target_pos": [3.0, 2.0, 2.0],
        "yaw": 0.0,
        "perch_time_s": 1.8,
    },
    {
        "name": "wood_60deg",
        "angle_deg": 60.0,
        "hover_pos": [-2.0, 5.094744, 3.1],
        "target_pos": [-2.0, 7.0, 2.0],
        "yaw": math.pi / 2.0,
        "perch_time_s": 1.8,
    },
    {
        "name": "brick_90deg",
        "angle_deg": 90.0,
        "hover_pos": [-4.444365, -0.444365, 2.0],
        "target_pos": [-6.0, -2.0, 2.0],
        "yaw": -3.0 * math.pi / 4.0,
        "perch_time_s": 1.8,
    },
)


def benchmark_perch_and_surface_crawl(
    config: EnergyConfig, hover_power_total_w: float, hover_power_act_w: float
) -> list[dict]:
    results = []
    for plate in MAP6_PLATES:
        # 1) Perch -> 10 s dwell -> aggressive takeoff
        agent = AgentStateMachine()
        with MMUAVEnv(
            FlightStateMachine(FlightState.HOVERING),
            agent_state_machine=agent,
            joystick_reader=_AuthorizedJoystick(),
            scene_id="map6",
            energy_config=config,
        ) as env:
            _set_hover_pose(env, plate["hover_pos"], plate["yaw"])
            _step_seconds(env, 1.0)
            env.energy_meter.reset(env.model, env.data)

            perch_res = _run_tool(
                AggressivePerchTool(env, agent),
                {
                    "tool": "aggressive_perch",
                    "position": plate["target_pos"],
                    "yaw": plate["yaw"],
                    "wall_angle_deg": plate["angle_deg"],
                    "time": plate["perch_time_s"],
                },
            )
            dwell_delta = None
            takeoff_res = None
            if perch_res["status"] == "success":
                dwell_pos0 = env.observe()["position"].copy()
                dwell_span = env.energy_meter.start_span()
                _step_seconds(env, 10.0)
                dwell_delta = env.energy_meter.finish_span(dwell_span)
                dwell_pos1 = env.observe()["position"].copy()
                dwell_slip_m = float(np.linalg.norm(dwell_pos1 - dwell_pos0))
                takeoff_res = _run_tool(
                    AggressiveTakeoffTool(env, agent),
                    {"tool": "aggressive_takeoff"},
                )
            else:
                dwell_slip_m = None

        # Compute break-even observation window T* where perch + dwell + detach beats hover(T*).
        breakeven_total_window_s = None
        breakeven_dwell_only_s = None
        if perch_res["status"] == "success" and takeoff_res and takeoff_res["status"] == "success" and dwell_delta:
            t_trans = perch_res["energy"]["elapsed_seconds"] + takeoff_res["energy"]["elapsed_seconds"]
            e_trans_total = perch_res["energy"]["total_j"] + takeoff_res["energy"]["total_j"]
            p_hold_total = dwell_delta.mean_power_w
            if hover_power_total_w > p_hold_total:
                # Hover(t_trans + t_dwell) = Perch + TakeOff + Hold(t_dwell)
                t_dwell_star = (e_trans_total - hover_power_total_w * t_trans) / (
                    hover_power_total_w - p_hold_total
                )
                breakeven_dwell_only_s = max(0.0, t_dwell_star)
                breakeven_total_window_s = t_trans + breakeven_dwell_only_s

        # 2) Separate probe: after perching on the same plate, try crawling 2 steps with attached=True.
        crawl_probe = {"attempted": False}
        if perch_res["status"] == "success":
            probe_agent = AgentStateMachine()
            with MMUAVEnv(
                FlightStateMachine(FlightState.HOVERING),
                agent_state_machine=probe_agent,
                joystick_reader=_AuthorizedJoystick(),
                scene_id="map6",
                energy_config=config,
            ) as env:
                _set_hover_pose(env, plate["hover_pos"], plate["yaw"])
                _step_seconds(env, 1.0)
                p_res = _run_tool(
                    AggressivePerchTool(env, probe_agent),
                    {
                        "tool": "aggressive_perch",
                        "position": plate["target_pos"],
                        "yaw": plate["yaw"],
                        "wall_angle_deg": plate["angle_deg"],
                        "time": plate["perch_time_s"],
                    },
                )
                if p_res["status"] == "success":
                    p_before = env.observe()["position"].copy()
                    c_res = _run_tool(
                        CrawlTool(env, probe_agent),
                        {"tool": "crawl", "steps": 2, "attached": True},
                    )
                    p_after = env.observe()["position"].copy()
                    disp = p_after - p_before
                    fell_off = bool(p_after[2] < 0.35)
                    crawl_probe = {
                        "attempted": True,
                        "status": c_res["status"],
                        "start_pos": p_before.tolist(),
                        "end_pos": p_after.tolist(),
                        "displacement_xyz_m": disp.tolist(),
                        "displacement_norm_m": float(np.linalg.norm(disp)),
                        "fell_to_floor": fell_off,
                        "energy": c_res["energy"],
                    }

        results.append(
            {
                "plate": plate["name"],
                "angle_deg": plate["angle_deg"],
                "perch": {
                    "status": perch_res["status"],
                    "energy": perch_res["energy"],
                    "nominal_specific_thrust_m_s2": perch_res.get("nominal_specific_thrust_m_s2"),
                },
                "dwell_10s": (
                    {
                        "slip_m": dwell_slip_m,
                        "energy": dwell_delta.to_dict(),
                    }
                    if dwell_delta is not None
                    else None
                ),
                "aggressive_takeoff": (
                    {
                        "status": takeoff_res["status"],
                        "energy": takeoff_res["energy"],
                    }
                    if takeoff_res is not None
                    else None
                ),
                "breakeven_dwell_seconds": breakeven_dwell_only_s,
                "breakeven_total_window_seconds": breakeven_total_window_s,
                "surface_crawl_2steps_probe": crawl_probe,
            }
        )
    return results


def main() -> None:
    config = EnergyConfig()
    print("[1/4] Benchmarking takeoff, 10 s steady hover, and land (map1)...")
    thl = benchmark_takeoff_hover_land(config)
    hover_total_w = thl["hover_10s"]["energy"]["mean_power_w"]
    hover_act_w = thl["hover_10s"]["energy"]["mean_actuation_power_w"]
    print(
        f"  Takeoff: {thl['takeoff']['energy']['elapsed_seconds']:.2f} s, "
        f"total={thl['takeoff']['energy']['total_j']:.1f} J, act={thl['takeoff']['energy']['actuation_j']:.1f} J"
    )
    print(
        f"  Hover 10s: total={hover_total_w:.1f} W, act={hover_act_w:.1f} W "
        f"(drift={thl['hover_10s']['position_drift_m']:.4f} m)"
    )
    print(
        f"  Land: {thl['land']['energy']['elapsed_seconds']:.2f} s, "
        f"total={thl['land']['energy']['total_j']:.1f} J, act={thl['land']['energy']['actuation_j']:.1f} J"
    )

    print("[2/4] Benchmarking horizontal cruise at 0.4 / 0.8 / 1.2 m/s over 4.0 m (map1)...")
    cruise = benchmark_cruise_speeds(config, distance_m=4.0)
    for row in cruise:
        print(
            f"  v={row['nominal_speed_mps']:.1f} m/s: status={row['status']}, "
            f"dist={row['actual_distance_m']:.3f} m in {row['elapsed_seconds']:.2f} s "
            f"({row['effective_speed_mps']:.2f} m/s), "
            f"total={row['total_j_per_m']:.1f} J/m, act={row['actuation_j_per_m']:.1f} J/m"
        )

    print("[3/4] Benchmarking ground crawl 1 / 3 / 5 steps (map1)...")
    crawl = benchmark_ground_crawl(config)
    for row in crawl:
        t_jpm = f"{row['total_j_per_m']:.1f}" if row["total_j_per_m"] is not None else "N/A"
        a_jpm = f"{row['actuation_j_per_m']:.1f}" if row["actuation_j_per_m"] is not None else "N/A"
        print(
            f"  steps={row['steps']} (att={row['attached_end']}): status={row['status']}, "
            f"fwd={row['forward_displacement_m']:.4f} m ({row['meters_per_step']:.4f} m/step), "
            f"lat={row['lateral_drift_m']:.4f} m, yaw={row['yaw_drift_deg']:+.2f} deg, "
            f"t={row['elapsed_seconds']:.2f} s ({row['effective_speed_mps']:.4f} m/s), "
            f"total={t_jpm} J/m, act={a_jpm} J/m"
        )

    print("[4/4] Benchmarking map6 aggressive_perch + 10s dwell + aggressive_takeoff + wall crawl probe...")
    perch = benchmark_perch_and_surface_crawl(config, hover_total_w, hover_act_w)
    for row in perch:
        be_str = (
            f"{row['breakeven_dwell_seconds']:.2f} s dwell / {row['breakeven_total_window_seconds']:.2f} s total"
            if row["breakeven_dwell_seconds"] is not None
            else "N/A"
        )
        probe = row["surface_crawl_2steps_probe"]
        probe_str = (
            f"status={probe.get('status')}, disp={probe.get('displacement_norm_m', 0.0):.3f} m, fell={probe.get('fell_to_floor')}"
            if probe.get("attempted")
            else "skipped"
        )
        print(
            f"  {row['plate']} ({row['angle_deg']:.0f} deg): perch={row['perch']['status']} "
            f"({row['perch']['energy']['total_j']:.1f} J), "
            f"dwell={row['dwell_10s']['energy']['mean_power_w']:.1f} W if ok, "
            f"takeoff={row['aggressive_takeoff']['status'] if row['aggressive_takeoff'] else 'N/A'} "
            f"({row['aggressive_takeoff']['energy']['total_j']:.1f} J), "
            f"breakeven={be_str} | crawl2: {probe_str}"
            if row["dwell_10s"] and row["aggressive_takeoff"]
            else f"  {row['plate']}: perch={row['perch']['status']}"
        )

    payload = {
        "energy_config": {
            "rotor_model": config.rotor_model,
            "propeller_radius_m": config.propeller_radius_m,
            "air_density_kg_m3": config.air_density_kg_m3,
            "figure_of_merit": config.figure_of_merit,
            "motor_esc_efficiency": config.motor_esc_efficiency,
            "servo_idle_power_w": config.servo_idle_power_w,
            "servo_efficiency": config.servo_efficiency,
            "servo_stall_loss_coef": config.servo_stall_loss_coef,
            "adhesion_mode": config.adhesion_mode,
            "adhesion_hold_power_per_cup_w": config.effective_adhesion_hold_power_w,
            "adhesion_switch_energy_j": config.effective_adhesion_switch_energy_j,
            "avionics_power_w": config.avionics_power_w,
            "is_estimated": config.is_estimated,
        },
        "takeoff_hover_land": thl,
        "horizontal_cruise": cruise,
        "ground_crawl": crawl,
        "perch_and_surface_crawl": perch,
    }

    out_path = REPO_ROOT / "artifacts" / "diagnostics" / "energy_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved calibration report to {out_path}")


if __name__ == "__main__":
    main()
