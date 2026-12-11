from project import chunk_document, calculate_similarity, select_relevant_chunks
import pytest


def main():
    ...


def test_chunk_document():
    assert (list(chunk_document("abcdefghijklmnop"))) == ["abcdefghijklmnop"]
    assert (list(chunk_document("x" * 450))) == ["x" * 450]
    assert (list(chunk_document("x" * 500))) == ["x" * 500]
    assert (list(chunk_document("x" * 700))) == ["x" * 500, "x" * 250]
    assert (list(chunk_document("x" * 900))) == ["x" * 500, "x" * 450]
    assert (list(chunk_document("x" * 950))) == ["x" * 500, "x" * 500]
    assert (list(chunk_document("x" * 1200))) == ["x" * 500, "x" * 500, "x" * 300]


def test_calculate_similarity():
    assert (calculate_similarity([0, 0], [1, 2])) == 0
    assert (calculate_similarity([1, 2], [0, 0])) == 0
    assert (calculate_similarity([1, 2], [1, 2])) == pytest.approx(1)
    assert (calculate_similarity([2, 1], [-1, 2])) == 0
    assert (calculate_similarity([2, 1], [-2, -1])) == pytest.approx(-1)


def test_select_relevant_chunks():
    assert (select_relevant_chunks(
        [("test_chunk_1", 0.89), ("test_chunk_2", 0.62), ("test_chunk_3", 0.19)])) == ["test_chunk_1"]
    assert (select_relevant_chunks([("test_chunk_1", 0.89), ("test_chunk_2", 0.62),
            ("test_chunk_3", 0.19), ("test_chunk_4", 0.99)])) == ["test_chunk_1", "test_chunk_4"]
    assert (select_relevant_chunks(
        [("test_chunk_1", 0.72), ("test_chunk_2", 0.62), ("test_chunk_3", 0.19)])) == ["test_chunk_1"]
    assert (select_relevant_chunks([("test_chunk_1", 0.62),
            ("test_chunk_2", 0.59)])) == ["test_chunk_1"]
    assert (select_relevant_chunks([("test_chunk_1", 0.19),
            ("test_chunk_2", 0.52)])) == ["test_chunk_2"]
    assert (select_relevant_chunks([("test_chunk_1", 0.19), ("test_chunk_2", 0.22)])) == []


if __name__ == "__main__":
    main()
