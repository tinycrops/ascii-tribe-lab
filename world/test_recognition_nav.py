"""world/test_recognition_nav.py — the navigation primitive == the measurement.
Run: python3 world/test_recognition_nav.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recognition_nav as RN
from perception import Perceiver


def test_step_bounds():
    s = RN.NavState(x=0.0, z=RN.Z_NEAR)
    s = RN.step(s, "approach")          # cannot go nearer than Z_NEAR
    assert s.z == RN.Z_NEAR, s.z
    s = RN.NavState(x=RN.X_LIM, z=8.0)
    s = RN.step(s, "right")             # cannot strafe past X_LIM
    assert s.x == RN.X_LIM, s.x
    print("ok  step respects bounds")


def test_approach_increases_resolution():
    # approaching (z down) must add columns — depth is resolution
    s = RN.NavState(z=11.0)
    c0 = RN.cols_at(s.z)
    s = RN.step(s, "approach")
    assert RN.cols_at(s.z) > c0, "approach did not increase cols"
    print(f"ok  approach grows resolution ({c0} → {RN.cols_at(s.z)} cols)")


def test_recognition_at_matches_perceiver():
    perc = Perceiver("cat")
    s = RN.NavState(z=6.0)
    r = RN.recognition_at(perc, s)
    assert r.cols == RN.cols_at(s.z)
    assert r is not None and r.band in ("alive", "uncanny", "dissolved")
    print(f"ok  recognition_at(z=6) → cols {r.cols}, band {r.band}")


def test_horizon_is_reward_zero_crossing():
    # the cat starts far (not alive, reward<0) and ends near (alive, reward>0);
    # the band must flip to 'alive' exactly when reward crosses 0.
    perc, traj = RN.approach_trajectory("cat")
    assert traj[0]["reward"] < 0, f"expected far start below horizon, got {traj[0]['reward']}"
    assert traj[-1]["reward"] > 0, f"expected near end above horizon, got {traj[-1]['reward']}"
    crossing = next(i for i, r in enumerate(traj) if r["reward"] >= 0)
    assert traj[crossing]["band"] == "alive", "reward>0 must mean the 'alive' band"
    assert traj[crossing - 1]["band"] != "alive", "band must flip AT the crossing"
    z_h = traj[crossing]["z"]
    print(f"ok  horizon = reward zero-crossing (cat tips alive at z≈{z_h:.2f}, "
          f"cols {traj[crossing]['cols']})")


if __name__ == "__main__":
    test_step_bounds()
    test_approach_increases_resolution()
    test_recognition_at_matches_perceiver()
    test_horizon_is_reward_zero_crossing()
    print("recognition_nav tests done")
