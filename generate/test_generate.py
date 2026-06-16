"""generate/test_generate.py — smoke tests for the generation loop.
Run: HF_HUB_OFFLINE=1 python3 generate/test_generate.py"""
import os, sys
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "generate"))
import charlm, critic


def test_example_framing():
    ex = charlm.load_examples(limit=20)
    assert ex, "no examples loaded"
    e = ex[0]
    assert e.startswith(charlm.SOL) and e.endswith(charlm.EOA) and charlm.SEP in e
    label, art = e[1:-1].split(charlm.SEP, 1)
    assert label and art, "framing lost label or art"
    print(f"ok  example framing ({len(ex)} loaded)")


def test_critic_discriminates():
    # a real cat art should read more as 'a cat' than as 'a sword'
    rb = critic.RetrievalBaseline()
    g = rb.generate("a cat")
    assert g and g["art"].strip(), "no cat retrieved"
    s_cat = critic.reads_as(g["art"], "a cat")
    s_sword = critic.reads_as(g["art"], "a sword")
    assert s_cat > s_sword, f"critic not discriminating: cat {s_cat:.3f} vs sword {s_sword:.3f}"
    print(f"ok  critic discriminates (cat-art: cat {s_cat:.2f} > sword {s_sword:.2f})")


def test_model_generates():
    ck = LAB / "generate" / "ckpt.pt"
    if not ck.exists():
        print("skip model gen (no ckpt — train first)"); return
    model, stoi, itos, dev = charlm.load_model()
    out = charlm.generate(model, stoi, itos, dev, "a cat", max_new=120)
    assert isinstance(out, str) and len(out) > 0
    print(f"ok  model generates ({len(out)} chars for 'a cat')")


if __name__ == "__main__":
    test_example_framing()
    test_critic_discriminates()
    test_model_generates()
    print("generation tests done")
