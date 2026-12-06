"""Unit tests for CP1: physics-based EnergyMeter and MMUAVEnv integration."""
import math
import unittest

import numpy as np

from agent.state_machine import AgentStateMachine, ThinkOutcome
from env.energy import EnergyConfig, EnergyMeter
from env.flight_state_machine import FlightState, FlightStateMachine
from env.mmuav_env import MMUAVEnv
from observations import MuJoCoObservationProvider
from tests.support import FakeJoystick
from tools import CrawlTool, LandTool, TakeoffTool


class EnergyConfigTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        cfg = EnergyConfig()
        self.assertEqual(cfg.rotor_model, "momentum_fom")
        self.assertEqual(cfg.adhesion_mode, "low_power_hold")
        self.assertAlmostEqual(cfg.effective_adhesion_hold_power_w, 0.5)
        self.assertAlmostEqual(cfg.effective_adhesion_switch_energy_j, 1.0)
        self.assertAlmostEqual(cfg.avionics_power_w, 15.0)
        self.assertTrue(cfg.is_estimated)

        pump = EnergyConfig(adhesion_mode="active_pump")
        self.assertAlmostEqual(pump.effective_adhesion_hold_power_w, 3.5)
        self.assertAlmostEqual(pump.effective_adhesion_switch_energy_j, 0.0)

        passive = EnergyConfig(adhesion_mode="passive")
        self.assertAlmostEqual(passive.effective_adhesion_hold_power_w, 0.0)
        self.assertAlmostEqual(passive.effective_adhesion_switch_energy_j, 0.0)

        with self.assertRaises(ValueError):
            EnergyConfig(rotor_model="invalid")
        with self.assertRaises(ValueError):
            EnergyConfig(adhesion_mode="invalid")
        with self.assertRaises(ValueError):
            EnergyConfig(figure_of_merit=1.2)
        with self.assertRaises(ValueError):
            EnergyConfig(avionics_power_w=-1.0)


class EnergyMeterPhysicsTests(unittest.TestCase):
    @staticmethod
    def _advance(env: MMUAVEnv, seconds: float) -> None:
        steps = max(1, int(round(seconds / float(env.model.opt.timestep))))
        for _ in range(steps):
            env.step()

    def test_idle_on_ground_zero_rotor_and_no_observation_side_effects(self):
        remote = FakeJoystick()
        with MMUAVEnv(
            FlightStateMachine(FlightState.ON_GROUND), joystick_reader=remote
        ) as env:
            self._advance(env, 1.0)
            snap = env.get_energy_snapshot()
            self.assertAlmostEqual(snap.sim_time_seconds, 1.0, places=6)
            self.assertEqual(snap.rotors_j, 0.0)
            self.assertAlmostEqual(snap.adhesion_j, 0.0, places=6)
            self.assertAlmostEqual(snap.avionics_j, 15.0, places=4)
            self.assertGreaterEqual(snap.servo_j, 0.49)
            self.assertAlmostEqual(
                snap.total_j,
                snap.rotors_j + snap.servo_j + snap.adhesion_j + snap.avionics_j,
                places=9,
            )
            self.assertAlmostEqual(
                snap.actuation_j,
                snap.rotors_j + snap.servo_j + snap.adhesion_j,
                places=9,
            )
            self.assertAlmostEqual(snap.by_flight_state_j["on_ground"], snap.total_j, places=9)
            self.assertEqual(snap.by_flight_state_j["hovering"], 0.0)

            # Collecting observations repeatedly must not mutate energy counters.
            with MuJoCoObservationProvider(env) as observer:
                for _ in range(25):
                    observer.collect()
            after_obs = env.get_energy_snapshot()
            self.assertEqual(after_obs, snap)

    def test_hovering_power_in_physical_range_and_reload_resets_counters(self):
        remote = FakeJoystick()
        with MMUAVEnv(
            FlightStateMachine(FlightState.HOVERING), joystick_reader=remote
        ) as env:
            env.data.qpos[2] = 1.5
            env.hold_position()
            # Let controller settle briefly then measure a 2-second steady hover span.
            self._advance(env, 1.0)
            span = env.energy_meter.start_span()
            self._advance(env, 2.0)
            delta = env.energy_meter.finish_span(span)

            self.assertAlmostEqual(delta.elapsed_seconds, 2.0, places=4)
            self.assertGreater(delta.rotors_j, 700.0)
            self.assertLess(delta.rotors_j, 1100.0)
            # Total steady hover power should be ~430-490 W (rotors ~439 W + avionics 15 W)
            self.assertGreater(delta.mean_power_w, 380.0)
            self.assertLess(delta.mean_power_w, 550.0)
            self.assertGreaterEqual(delta.peak_power_w, delta.mean_power_w)
            self.assertGreaterEqual(delta.peak_actuation_power_w, delta.mean_actuation_power_w)

            # Compare momentum_fom vs xml_torque sanity
            self.assertGreater(env.get_energy_snapshot().by_flight_state_j["hovering"], 0.0)

            # Reloading scene must reset all energy accumulators cleanly to zero.
            env.reload_scene("map1")
            reset_snap = env.get_energy_snapshot()
            self.assertEqual(reset_snap.total_j, 0.0)
            self.assertEqual(reset_snap.actuation_j, 0.0)
            self.assertEqual(reset_snap.rotors_j, 0.0)
            self.assertEqual(reset_snap.avionics_j, 0.0)
            self.assertEqual(reset_snap.sim_time_seconds, 0.0)
            self.assertTrue(all(v == 0.0 for v in reset_snap.by_flight_state_j.values()))

    def test_crawl_zero_rotors_positive_servo_and_adhesion_switch_pulses(self):
        remote = FakeJoystick()
        with MMUAVEnv(
            FlightStateMachine(FlightState.ON_GROUND), joystick_reader=remote
        ) as env:
            span = env.energy_meter.start_span()
            env.start_crawl(steps=1, attached=True)
            for _ in range(5000):
                env.step()
                if not env.get_crawl_progress()["running"]:
                    break
            delta = env.energy_meter.finish_span(span)
            self.assertFalse(env.get_crawl_progress()["running"])
            self.assertEqual(delta.rotors_j, 0.0)
            self.assertGreater(delta.servo_j, 0.5)
            self.assertGreater(delta.adhesion_j, 2.0)
            # Switching pulses must not create bogus >500 W spikes from 2 ms dt division.
            self.assertLess(delta.peak_actuation_power_w, 150.0)
            self.assertAlmostEqual(
                delta.total_j,
                delta.rotors_j + delta.servo_j + delta.adhesion_j + delta.avionics_j,
                places=9,
            )

            # Verify perched/attached hold power on ground is ~2 W adhesion + ~0.5 W servo + 15 W avionics.
            hold_span = env.energy_meter.start_span()
            self._advance(env, 1.0)
            hold_delta = env.energy_meter.finish_span(hold_span)
            self.assertEqual(hold_delta.rotors_j, 0.0)
            self.assertAlmostEqual(hold_delta.adhesion_j, 2.0, places=3)
            self.assertAlmostEqual(hold_delta.avionics_j, 15.0, places=3)
            self.assertLess(hold_delta.mean_actuation_power_w, 5.0)

    def test_span_conservation_equals_snapshot_difference(self):
        remote = FakeJoystick()
        with MMUAVEnv(
            FlightStateMachine(FlightState.HOVERING), joystick_reader=remote
        ) as env:
            env.data.qpos[2] = 1.2
            env.hold_position()
            start = env.get_energy_snapshot()
            span1 = env.energy_meter.start_span()
            self._advance(env, 0.5)
            d1 = env.energy_meter.finish_span(span1)
            span2 = env.energy_meter.start_span()
            self._advance(env, 0.7)
            d2 = env.energy_meter.finish_span(span2)
            end = env.get_energy_snapshot()
            total_delta = EnergyMeter.delta(start, end)

            self.assertAlmostEqual(d1.total_j + d2.total_j, total_delta.total_j, places=9)
            self.assertAlmostEqual(d1.actuation_j + d2.actuation_j, total_delta.actuation_j, places=9)
            self.assertAlmostEqual(d1.rotors_j + d2.rotors_j, total_delta.rotors_j, places=9)
            self.assertTrue(all(math.isfinite(v) for v in total_delta.to_dict()["breakdown_j"].values()))


class EnergyIntegrationTests(unittest.TestCase):
    def test_sync_tools_report_conserved_energy_and_observations_include_energy(self):
        remote = FakeJoystick()
        agent = AgentStateMachine()
        with MMUAVEnv(
            FlightStateMachine(FlightState.ON_GROUND),
            agent_state_machine=agent,
            joystick_reader=remote,
        ) as env, MuJoCoObservationProvider(env) as observer:
            init_obs = observer.collect().data
            self.assertIn("energy", init_obs)
            self.assertEqual(init_obs["energy"]["total_j"], 0.0)
            self.assertTrue(init_obs["energy"]["model"]["is_estimated"])

            agent.start_turn()
            agent.complete_think(ThinkOutcome.TOOL)
            crawl_res = CrawlTool(env, agent).execute(
                {"tool": "crawl", "steps": 1, "attached": False}
            )
            self.assertEqual(crawl_res["status"], "success")
            self.assertIn("energy", crawl_res)
            self.assertEqual(crawl_res["energy"]["breakdown_j"]["rotors"], 0.0)
            self.assertGreater(crawl_res["energy"]["breakdown_j"]["servo"], 0.0)
            self.assertGreater(crawl_res["energy"]["breakdown_j"]["adhesion"], 0.0)
            agent.complete_observation()

            agent.complete_think(ThinkOutcome.TOOL)
            takeoff_res = TakeoffTool(env, agent).execute({"tool": "takeoff"})
            self.assertEqual(takeoff_res["status"], "success")
            self.assertGreater(takeoff_res["energy"]["breakdown_j"]["rotors"], 100.0)
            agent.complete_observation()

            agent.complete_think(ThinkOutcome.TOOL)
            land_res = LandTool(env, agent).execute({"tool": "land"})
            self.assertEqual(land_res["status"], "success")
            self.assertGreater(land_res["energy"]["breakdown_j"]["rotors"], 100.0)
            agent.complete_observation()

            final_obs = observer.collect().data
            summed_total = (
                crawl_res["energy"]["total_j"]
                + takeoff_res["energy"]["total_j"]
                + land_res["energy"]["total_j"]
            )
            summed_actuation = (
                crawl_res["energy"]["actuation_j"]
                + takeoff_res["energy"]["actuation_j"]
                + land_res["energy"]["actuation_j"]
            )
            self.assertAlmostEqual(summed_total, final_obs["energy"]["total_j"], places=6)
            self.assertAlmostEqual(
                summed_actuation, final_obs["energy"]["actuation_j"], places=6
            )

    def test_runtime_runner_process_frames_and_replay_log_include_energy(self):
        import json
        from pathlib import Path
        import tempfile
        from agent.replay import ReplayLog
        from agent.runner import RunnerConfig
        from tests.test_runner import ScriptedModel, running_system, wait_until

        model = ScriptedModel(['{"tool":"takeoff"}', '{"tool":"land"}', '{"final":"完成"}'])
        with running_system(
            model, config=RunnerConfig(process_sample_interval=0.25)
        ) as (runtime, runner, remote, events):
            runner.submit("起飞然后降落")
            wait_until(lambda: not runner.get_status()["busy"], timeout=45.0)
            status = runtime.get_status()
            self.assertIn("energy", status)
            self.assertGreater(status["energy"]["total_j"], 500.0)
            self.assertGreater(status["energy"]["actuation_j"], 400.0)

            # Check model received observation.energy, tool_result.energy, and process frame energy.
            self.assertEqual(len(model.calls), 3)
            second_user = json.loads(model.calls[1]["messages"][-1]["content"])
            self.assertIn("energy", second_user["tool_result"])
            self.assertIn("energy", second_user["observation"])
            self.assertGreater(second_user["tool_result"]["energy"]["total_j"], 100.0)
            frames = second_user["observation"]["process"]["frames"]
            self.assertGreater(len(frames), 0)
            for frame in frames:
                self.assertIn("energy_j", frame)
                self.assertIn("actuation_energy_j", frame)
                self.assertIn("power_w", frame)
                self.assertGreaterEqual(frame["energy_j"], 0.0)
                self.assertGreater(frame["power_w"], 0.0)

            # Verify JSONL agent_log stream stays 100% compatible with ReplayLog.load.
            log_records = [e.data for e in events if e.kind == "agent_log"]
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "energy_session.jsonl"
                log_path.write_text(
                    "\n".join(json.dumps(rec, ensure_ascii=False) for rec in log_records) + "\n",
                    encoding="utf-8",
                )
                replay = ReplayLog.load(log_path)
            tool_results = [r["data"] for r in replay.records if r["kind"] == "tool_result"]
            self.assertEqual(len(tool_results), 2)
            self.assertTrue(all("energy" in tr for tr in tool_results))


if __name__ == "__main__":
    unittest.main()
