"""generate/test_cliff_reward.py — cliff reward + cascade wiring (no Gemini API).
Run: HF_HUB_OFFLINE=1 python3 generate/test_cliff_reward.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cliff_reward as CR


def test_render_at_resolution():
    art = "\n".join(["#" * 30 for _ in range(12)])
    near = CR.render_at(art, 150)
    far = CR.render_at(art, 25)
    assert near.strip() and far.strip(), "render_at produced empty views"
    # higher target cols → more characters across (the resolution axis is real)
    near_w = max(len(l) for l in near.split("\n"))
    far_w = max(len(l) for l in far.split("\n"))
    assert near_w > far_w, f"cliff view not higher-res ({near_w} vs {far_w})"
    print(f"ok  render_at: cols150 width {near_w} > cols25 width {far_w}")


def test_cascade_wiring_with_fake_scorer():
    # the cliff reward plugs into coherence_search via the injected scorer;
    # use a deterministic fake so the test is offline/free.
    def fake(art, label):
        return (len(set(art)) % 7) / 7.0
    CR.CS.TEMPS = [0.8]; CR.CS.N_PER_TEMP = 4
    rows = CR.CS.search(labels=["a cat"], scorer=fake,
                        holdout={"a cat": "#.#\n.#.\n#.#"}, seed=1)
    assert rows, "no rows"
    r = rows[0]
    assert r["gemini_calls"] <= CR.CS.M_FINALISTS, r["gemini_calls"]
    assert abs(r["best_coh"] - max(c for c, t in r["finalists"])) < 1e-9
    assert abs(r["lift_vs_rand"] - (r["best_coh"] - r["rand_coh"])) < 1e-9
    print(f"ok  cascade selects argmax cliff-coherence of {len(r['finalists'])} finalists "
          f"({r['gemini_calls']} reward calls / {r['pool_size']} pool)")


if __name__ == "__main__":
    test_render_at_resolution()
    test_cascade_wiring_with_fake_scorer()
    print("cliff_reward tests done")
