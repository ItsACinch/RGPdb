from rgdb_eval.report_ntm import compose_report

PRED = {"per_hop": {"3": {"A": {"n": 100, "exact": 0.5, "first": 0.7, "confusion": {}},
                          "B": {"n": 100, "exact": 0.9, "first": 0.95, "confusion": {}}}}}
E2E = {"per_hop": {"3": {
    "none@predAk": {"hits1": 0.02, "mrr": 0.03, "recall20": 0.4, "n": 100},
    "none@goldk": {"hits1": 0.02, "mrr": 0.03, "recall20": 0.5, "n": 100},
    "predicted-A": {"hits1": 0.5, "mrr": 0.55, "recall20": 0.8, "n": 100},
    "predicted-B": {"hits1": 0.7, "mrr": 0.75, "recall20": 0.9, "n": 100},
    "gold": {"hits1": 0.77, "mrr": 0.8, "recall20": 0.92, "n": 100}}}}
RR = {"regimeA": {"schedule_alone": 0.5, "full": 0.55, "lean": 0.56, "n": 100},
      "regimeB": {"schedule_alone": 0.7, "full": 0.72, "lean": 0.73, "n": 100}}


def test_compose_report_has_sections_and_framing():
    md = compose_report(PRED, E2E, RR)
    assert "# " in md
    assert "predicted-A" in md and "gold" in md
    # mandatory honesty framing
    assert "bracket" in md.lower()
    assert "closed" in md.lower() and "relation" in md.lower()
    assert "whole-schedule" in md.lower()
    # numbers surfaced
    assert "0.5" in md and "0.77" in md
