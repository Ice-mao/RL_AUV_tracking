"""Stress scenarios for the closed-loop evaluation (sim_eval/eval_student.py --stress a,b,...): conditions at the edge of
or beyond the training distribution that a sea trial can meet, one factor at a time, so that a policy's failure rates
under each can be read against the nominal run of the same level and seed.

Each scenario changes the env config before the env is built (``apply_cfg``) and / or the env's per-level tables after
it is built and before its first reset (``apply_env``). Both vehicles of an env share the plant config, so the plant
scenarios (latency, thrust, tether) slow the target down as well; the table notes say where that matters.
"""

from __future__ import annotations


def _current(v: float):
    def env_fn(env):  # a fixed mean speed in every scene (direction random per episode, Gauss-Markov fluctuation kept)
        env.current_range[:] = v
        env.lv_current[:] = 1.0
    return env_fn


def _scale_target(f: float):
    def env_fn(env):  # the target pilot's speed limits at every level
        for t in (env.lv_vx, env.lv_vy, env.lv_vz, env.lv_wz):
            t.mul_(f)
    return env_fn


def _kicks(f_rate: float, f_acc: float):
    def cfg_fn(cfg):
        cfg.kicks = True
        cfg.kick_levels = tuple((r * f_rate, a * f_acc) for r, a in cfg.kick_levels)
    return cfg_fn


def _set(path: str, value):
    def cfg_fn(cfg):
        *head, last = path.split(".")
        obj = cfg
        for h in head:
            obj = getattr(obj, h)
        assert hasattr(obj, last), path
        setattr(obj, last, value)
    return cfg_fn


def _all(*fns):
    def cfg_fn(cfg):
        for f in fns:
            f(cfg)
    return cfg_fn


# name: (cfg_fn or None, env_fn or None, what it tests; training range in brackets)
SCENARIOS = {
    "current0": (None, _current(0.0), "still water [0-0.5 m/s by scene]"),
    "current025": (None, _current(0.25), "0.25 m/s current in every scene"),
    "current05": (None, _current(0.5), "0.5 m/s in every scene (the training maximum, open water only)"),
    "current075": (None, _current(0.75), "0.75 m/s: beyond training, about the tracker's top surge speed"),
    "kicks2x": (_kicks(2.0, 2.0), None, "disturbance kicks twice as often and twice as strong [L4: 0.06/s, 0.5 m/s^2]"),
    "latency200": (_set("vehicle.latency_ticks", (15, 25)), None, "command latency 150-250 ms [20-100 ms]; target too"),
    "low_thrust": (_set("vehicle.thrust_gain", (0.6, 0.75)), None, "battery sag: thrust x0.6-0.75 [0.75-1.10]; target too"),
    "tether40": (_set("vehicle.tether_force", (20.0, 40.0)), None, "tether drag 20-40 N [0-20 N]; target too"),
    # clarity scales the water type's attenuation (and divides the camera detection range): lower is clearer
    "turbid": (_set("clarity", (1.5, 2.5)), None, "murky water: attenuation x1.5-2.5 of the water type's [x0.35-1]"),
    # fixed attenuation factors for the turbidity sweep (every env the same factor; the water type still varies by scene)
    **{f"clar{int(round(c * 100)):03d}": (_set("clarity", (c, c)), None, f"water attenuation x{c} of the water type's in every env")
       for c in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)},
    "sonar_noisy": (_all(_set("sensors.sonar_noise_db", (-50.0, -44.0)), _set("sensors.sonar_gain_db", (6.0, 12.0))), None,
                    "sonar noise floor +8-12 dB, gain -4-6 dB [noise -62..-52, gain 10..18 dB]"),
    "sensor_lag": (_all(_set("sensors.sonar_delay", (2, 4)), _set("sensors.cam_delay", (2, 4)), _set("sensors.sonar_rate", (4.0, 8.0)),
                        _set("sensors.cam_rate", (5.0, 10.0)), _set("sensors.frame_drop_p", 0.1)), None,
                   "images 0.2-0.4 s late, sonar 4-8 Hz, camera 5-10 Hz, 10 % dropped [0-0.2 s, 6-15 / 10-15 Hz, 2 %]"),
    # mounting error: body FLU, +pitch turns the boresight down; the 20 deg vertical beam is the zone's elevation limit
    # sim-to-real artifacts (Track3DStudentEnv sonar_s2r / cam_s2r): the stage-2 training distribution, and a harder one
    "sonar_s2r": (_set("sensors.sonar_s2r", True), None, "sonar sim-to-real artifacts as in robust training [off]"),
    "sonar_s2r_hard": (_all(_set("sensors.sonar_s2r", True), _set("sensors.s2r_target_db", (-16.0, -8.0)),
                            _set("sensors.s2r_beam_width", (1.8, 3.0)), _set("sensors.s2r_pulse_res", (0.08, 0.15)),
                            _set("sensors.s2r_multipath_p", 1.0), _set("sensors.s2r_multipath_db", (-6.0, 0.0)),
                            _set("sensors.s2r_ring_p", (0.3, 0.5))), None,
                       "sonar artifacts beyond robust training: target -16..-8 dB, beam 1.8-3 deg, pulse 8-15 cm, "
                       "multipath always at -6..0 dB, rings in 30-50 % of frames"),
    # the target contrast measured on RGBS50 (target box p95 / background: real median 5.1 vs 12.6 for the nominal model,
    # matched at -10 dB; sim_eval/sonar_s2r_calib.py --contrast), the other artifacts as in robust training
    "sonar_cal": (_all(_set("sensors.sonar_s2r", True), _set("sensors.s2r_target_db", (-13.0, -7.0))), None,
                  "sonar artifacts with the target echo at the strength measured on real frames: -13..-7 dB [off]"),
    "cam_s2r": (_set("sensors.cam_s2r", True), None, "camera blur, tone curve, JPEG q 40-95 [off]"),
    "sonar_tilt5": (_set("sensors.sonar_rpy", (0.0, 5.0, 0.0)), None, "sonar mounted 5 deg nose-down [level]"),
    "mount5": (_all(_set("sensors.mount_pos_jitter", 0.05), _set("sensors.mount_rpy_jitter", 5.0)), None,
               "each sensor's mount drawn per episode, independently: +-5 cm per axis, +-5 deg roll / pitch / yaw [nominal]"),
    "mount10": (_all(_set("sensors.mount_pos_jitter", 0.05), _set("sensors.mount_rpy_jitter", 10.0)), None,
                "each sensor's mount drawn per episode, independently: +-5 cm, +-10 deg [nominal]"),
    "dvl_sparse": (_set("sensors.dvl_rate", (1.0, 2.0)), None, "DVL velocity / altitude at 1-2 Hz (bottom lock lost often) [4-15 Hz]"),
    "nav_noisy": (_all(_set("dvl_sd", 0.05), _set("dvl_scale", 0.03), _set("gyro_sd", 0.02), _set("att_sd", 0.03),
                       _set("depth_sd", 0.05), _set("altitude_sd", 0.1)), None,
                  "DVL / IMU / depth noise x3-5 [DVL 0.01 m/s, gyro 0.008 rad/s]"),
    "target_fast": (None, _scale_target(1.25), "target speed limits x1.25: its top surge reaches the tracker's"),
    "long300": (_set("episode_length_s", 300.0), None, "300 s episodes [150 s]: drift of the memory"),
}

SUITE = ("current0", "current025", "current05", "current075", "kicks2x", "latency200", "low_thrust", "tether40", "turbid",
         "sonar_noisy", "sensor_lag", "sonar_tilt5", "dvl_sparse", "nav_noisy", "target_fast", "long300")


def parse(spec: str | None) -> list[str]:
    names = [s for s in (spec or "").split(",") if s]
    unknown = [s for s in names if s not in SCENARIOS]
    assert not unknown, f"unknown stress scenarios {unknown}; known: {sorted(SCENARIOS)}"
    return names


def apply_cfg(cfg, names: list[str]):
    for n in names:
        if SCENARIOS[n][0] is not None:
            SCENARIOS[n][0](cfg)


def apply_env(env, names: list[str]):
    for n in names:
        if SCENARIOS[n][1] is not None:
            SCENARIOS[n][1](env)
