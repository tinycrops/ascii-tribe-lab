"""world/test_animal_recognition.py — recognition-matrix scoring (no API).
Run: python3 world/test_animal_recognition.py"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import animal_recognition as AR

A = ["a cat", "a dog", "a fish"]


def test_clean_diagonal():
    M = np.array([[0.4, 0.1, 0.1], [0.1, 0.4, 0.1], [0.1, 0.1, 0.4]])
    s = AR.scores(M, A)
    assert s["classification_acc"] == 1.0 and s["retrieval_acc"] == 1.0
    assert abs(s["mean_diag_margin"] - 0.3) < 1e-9
    print(f"ok  clean diagonal: class 100%, retrieval 100%, margin {s['mean_diag_margin']:+.2f}")


def test_rich_row_steals_column():
    # row 2 (fish) reads high on everything → wins the 'cat' column (retrieval miss)
    M = np.array([[0.35, 0.1, 0.1], [0.1, 0.4, 0.1], [0.40, 0.30, 0.45]])
    s = AR.scores(M, A)
    assert s["classification_acc"] == 1.0, "diagonals still each row's max"
    assert s["retrieval_acc"] < 1.0, "rich row should steal a column"
    assert s["col_pred"][0] == "a fish", s["col_pred"]
    print(f"ok  richness bias: classification 100% but retrieval {s['retrieval_acc']*100:.0f}% (fish steals cat column)")


if __name__ == "__main__":
    test_clean_diagonal()
    test_rich_row_steals_column()
    print("animal_recognition tests done")
