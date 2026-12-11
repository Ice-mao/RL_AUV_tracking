from types import SimpleNamespace

import torch

from utracker import stress
from utracker.sim.vehicle import VehicleCfg


def _cfg():
    """The fields the scenarios touch, with the env defaults (Track3DStudentEnvCfg needs Isaac Lab to build)."""
    sensors = SimpleNamespace(sonar_noise_db=(-62.0, -52.0), sonar_gain_db=(10.0, 18.0), sonar_delay=(0, 2), cam_delay=(0, 2),
                              sonar_rate=(6.0, 15.0), cam_rate=(10.0, 15.0), frame_drop_p=0.02, sonar_rpy=(0.0, 0.0, 0.0),
                              dvl_rate=(4.0, 15.0), sonar_s2r=False, cam_s2r=False, s2r_target_db=(-12.0, 0.0),
                              s2r_beam_width=(0.8, 1.8), s2r_pulse_res=(0.03, 0.08), s2r_multipath_p=0.5,
                              s2r_multipath_db=(-12.0, -3.0), s2r_ring_p=(0.0, 0.3),
                              mount_pos_jitter=0.0, mount_rpy_jitter=0.0)
    return SimpleNamespace(vehicle=VehicleCfg(), sensors=sensors, kicks=False,
                           kick_levels=((0.0, 0.0), (0.0, 0.0), (0.02, 0.2), (0.04, 0.35), (0.06, 0.5)), clarity=(0.35, 1.0),
                           dvl_sd=0.01, dvl_scale=0.01, gyro_sd=0.008, att_sd=0.01, depth_sd=0.01, altitude_sd=0.02,
                           episode_length_s=150.0)


def _env(E=4):
    lv = torch.tensor([[0.1, 0.25], [0.15, 0.35], [0.2, 0.45], [0.25, 0.55], [0.3, 0.6]])
    return SimpleNamespace(current_range=torch.tensor([[0.0, 0.1], [0.0, 0.5], [0.0, 0.5], [0.0, 0.1]]),
                           lv_current=torch.tensor([0.5, 0.7, 0.85, 1.0, 1.0]),
                           lv_vx=lv.clone(), lv_vy=lv.clone() / 2, lv_vz=lv.clone() / 2, lv_wz=lv.clone() * 1.3)


def test_suite_names_are_known():
    assert set(stress.SUITE) <= set(stress.SCENARIOS)
    assert stress.parse(None) == [] and stress.parse("current05,turbid") == ["current05", "turbid"]
    try:
        stress.parse("current05,nope")
    except AssertionError:
        pass
    else:
        raise AssertionError("an unknown scenario must be refused")


def test_every_scenario_applies_to_the_default_fields():
    for name in stress.SCENARIOS:  # no attribute errors, and the nominal objects stay untouched
        cfg, env = _cfg(), _env()
        stress.apply_cfg(cfg, [name])
        stress.apply_env(env, [name])
    assert _cfg().vehicle.latency_ticks == VehicleCfg().latency_ticks


def test_current_is_fixed_in_every_scene_and_level():
    env = _env()
    stress.apply_env(env, ["current075"])
    assert torch.all(env.current_range == 0.75) and torch.all(env.lv_current == 1.0)
    # the env draws lo + (hi - lo) * u, scaled by the level's factor
    cur = (env.current_range[:, 0] + (env.current_range[:, 1] - env.current_range[:, 0]) * torch.rand(4)) * env.lv_current[4]
    assert torch.allclose(cur, torch.full((4,), 0.75))


def test_cfg_scenarios_set_their_fields():
    cfg = _cfg()
    stress.apply_cfg(cfg, ["kicks2x", "latency200", "turbid", "sensor_lag", "long300"])
    assert cfg.kicks and cfg.kick_levels[4] == (0.12, 1.0)
    assert cfg.vehicle.latency_ticks == (15, 25)
    assert cfg.clarity[0] > 1.0  # attenuation factor: above 1 is murkier than the water type
    assert cfg.sensors.sonar_delay == (2, 4) and cfg.sensors.frame_drop_p == 0.1
    assert cfg.episode_length_s == 300.0


def test_target_fast_scales_every_level():
    env, ref = _env(), _env()
    stress.apply_env(env, ["target_fast"])
    for k in ("lv_vx", "lv_vy", "lv_vz", "lv_wz"):
        assert torch.allclose(getattr(env, k), getattr(ref, k) * 1.25)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
