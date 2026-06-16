"""generate/test_confusion_reward.py — crossover/flip/monotone logic (no API).
Run: python3 generate/test_confusion_reward.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confusion_reward as CR


def _synth(model_read, real_reads, distractor=-0.05):
    real = {k: {"read": v, "art": "x"} for k, v in zip(CR.REAL_COLS, real_reads)}
    return {"real": real, "model_read": model_read, "model_art": "m", "distractor_read": distractor}


def test_crossover_and_flip():
    # real degrades with resolution; model sits between @200 and @120
    out = _synth(0.025, [0.032, 0.020, 0.010, 0.006, 0.005, 0.004])
    a = CR.analyze(out)
    assert a["flips"][200] == "real", a["flips"]
    assert a["flips"][120] == "model", a["flips"]
    assert a["crossover_cols"] == 120, a["crossover_cols"]
    assert a["real_monotone"] is True
    assert abs(a["confusion_reward"] - (0.025 - 0.032)) < 1e-9
    print(f"ok  crossover at cols {a['crossover_cols']} (agent flips real→model), reward {a['confusion_reward']:+.3f}")


def test_model_dominates():
    # a strong model beats even the clean img2ascii → no real ever wins
    out = _synth(0.05, [0.032, 0.020, 0.010, 0.006, 0.005, 0.004])
    a = CR.analyze(out)
    assert a["crossover_cols"] == max(CR.REAL_COLS), a["crossover_cols"]
    assert a["confusion_reward"] > 0, a["confusion_reward"]
    print(f"ok  strong model wins at all resolutions, reward {a['confusion_reward']:+.3f} > 0")


def test_model_never_wins():
    out = _synth(-0.02, [0.032, 0.020, 0.010, 0.006, 0.005, 0.004])
    a = CR.analyze(out)
    assert a["crossover_cols"] is None, a["crossover_cols"]
    print("ok  weak model never overtakes the real (crossover None)")


if __name__ == "__main__":
    test_crossover_and_flip()
    test_model_dominates()
    test_model_never_wins()
    print("confusion_reward tests done")
