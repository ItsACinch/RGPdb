import os
import pytest
from rgdb_eval.metaqa import (
    load_kb, metaqa_kb_path, metaqa_qa_path, metaqa_qtype_path,
    assert_variant_aligned, load_ntm_questions,
)

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".metaqa")
pytestmark = pytest.mark.skipif(
    not os.path.exists(RAW), reason="raw .metaqa dataset not present")


def test_paths_point_at_raw_ntm_layout():
    p = metaqa_qa_path(3, "ntm", "test")
    assert p.endswith(os.path.join("3-hop", "ntm", "qa_test.txt"))
    assert os.path.exists(p)
    assert os.path.exists(metaqa_qtype_path(3, "test"))
    assert os.path.exists(metaqa_kb_path())


def test_alignment_guard_passes_on_real_data():
    # real ntm/vanilla pairs are aligned; must not raise
    assert_variant_aligned(3, "test")


def test_alignment_guard_raises_on_mismatch(tmp_path, monkeypatch):
    import rgdb_eval.metaqa as m
    ntm = tmp_path / "3-hop" / "ntm"; ntm.mkdir(parents=True)
    van = tmp_path / "3-hop" / "vanilla"; van.mkdir(parents=True)
    (ntm / "qa_test.txt").write_text("q one [A]\tX|Y\n", encoding="utf-8")
    (van / "qa_test.txt").write_text("q one [A]\tX|Z\n", encoding="utf-8")  # answer differs
    monkeypatch.setattr(m, "_RAW_METAQA", str(tmp_path))
    with pytest.raises(ValueError):
        m.assert_variant_aligned(3, "test")


def test_alignment_guard_raises_on_line_count_mismatch(tmp_path, monkeypatch):
    import rgdb_eval.metaqa as m
    # Answer columns identical ("X") so ONLY the line-count branch can raise.
    # Covers both directions, including ntm exactly one line longer (the zip bug).
    for na, nb in [(2, 1), (1, 2)]:
        base = tmp_path / f"case_{na}_{nb}"
        ntm = base / "3-hop" / "ntm"; ntm.mkdir(parents=True)
        van = base / "3-hop" / "vanilla"; van.mkdir(parents=True)
        (ntm / "qa_test.txt").write_text("q [A]\tX\n" * na, encoding="utf-8")
        (van / "qa_test.txt").write_text("q [A]\tX\n" * nb, encoding="utf-8")
        monkeypatch.setattr(m, "_RAW_METAQA", str(base))
        with pytest.raises(ValueError):
            m.assert_variant_aligned(3, "test")


def test_load_ntm_uses_ntm_text_but_vanilla_gold_relation():
    graph = load_kb(metaqa_kb_path())
    ntm_qs = load_ntm_questions(3, "test", graph, variant="ntm", limit=50)
    van_qs = load_ntm_questions(3, "test", graph, variant="vanilla", limit=50,
                                check_alignment=False)
    assert ntm_qs and len(ntm_qs) == len(van_qs)
    # same gold (answers + first-hop relation), possibly different surface text
    assert ntm_qs[0].answer_ids == van_qs[0].answer_ids
    assert ntm_qs[0].relation == van_qs[0].relation
    assert any(n.text != v.text for n, v in zip(ntm_qs, van_qs))  # phrasing differs somewhere
