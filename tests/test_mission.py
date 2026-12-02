import math

import numpy as np

from plumenav import MissionConfig, run_mission, sample_scenario


def test_scenarios_are_reproducible_and_valid():
    a, b = sample_scenario("multirotor", 11), sample_scenario("multirotor", 11)
    assert a == b
    for seed in range(20):
        for platform in ("multirotor", "fixedwing"):
            s = sample_scenario(platform, seed)
            assert s.site.contains(s.source.x, s.source.y)
            assert s.fence.contains(*s.start)
            lo, hi = s.profile.q_range_kgph
            assert lo <= s.source.q_kgph <= hi


def test_mission_runs_end_to_end_and_is_deterministic():
    sc = sample_scenario("multirotor", 3)
    cfg = MissionConfig(n_particles=800, max_time=90.0)
    r1 = run_mission(sc, "infotaxis", cfg)
    r2 = run_mission(sc, "infotaxis", cfg)
    row1, row2 = r1.row(), r2.row()
    row1.pop("wall_time_s")
    row2.pop("wall_time_s")
    assert row1 == row2
    assert r1.n_measurements == 90
    assert math.isfinite(r1.pos_error) and r1.est_q_kgph > 0
    assert r1.flight_distance > 100.0


def test_mass_balance_mission_produces_a_flux_estimate():
    sc = sample_scenario("multirotor", 5)
    r = run_mission(sc, "mass_balance", MissionConfig(n_particles=500, record=True))
    assert r.mass_balance is not None
    assert r.mass_balance.samples_used > 50
    assert r.mass_balance.q_kgph > 0
    assert r.trace is not None and r.trace["traj"].shape[1] == 4
    assert np.isfinite(r.trace["meas"]).all()


def test_recording_does_not_change_the_mission():
    sc = sample_scenario("multirotor", 4)
    plain = run_mission(sc, "infotaxis", MissionConfig(n_particles=800, max_time=120.0)).row()
    recorded = run_mission(sc, "infotaxis", MissionConfig(n_particles=800, max_time=120.0, record=True)).row()
    plain.pop("wall_time_s")
    recorded.pop("wall_time_s")
    assert plain == recorded
