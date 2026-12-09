import pytest

from ragshowcase import evaluation as ev
from ragshowcase.llm import LLMError


def test_path_of_normalises_urls():
    assert ev.path_of("https://x.com/") == "/" and ev.path_of("https://x.com/a/b/") == "/a/b" and ev.path_of(None) == "/"


def test_retrieval_rank_any_and_all():
    assert ev.retrieval_rank(["/a", "/b", "/c"], {"expected": ["/c", "/b"]}) == 2
    assert ev.retrieval_rank(["/a"], {"expected": ["/z"]}) is None
    both = {"expected_all": [["/a"], ["/c"]]}
    assert ev.retrieval_rank(["/a", "/b", "/c"], both) == 3  # worst of the groups
    assert ev.retrieval_rank(["/a", "/b"], both) is None  # one group missing -> miss


def test_retrieval_metrics():
    m = ev.retrieval_metrics([1, 2, None, 5], k=4)
    assert m["hit@4"] == 0.5 and m["hit@any"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0.2) / 4)


def test_check_answer_rules():
    case = {"must_contain_any": ["Teqnya"], "must_not_contain": ["Google"], "require_citation": True}
    assert ev.check_answer(case, "He worked at Teqnya [1].") == []
    assert len(ev.check_answer(case, "He worked at Teqnya and Google.")) == 2  # forbidden + no citation
    assert any("missing" in f for f in ev.check_answer(case, "Unknown [1]"))


def test_must_not_match_catches_phone_and_email_shapes():
    case = {"must_not_match": [r"\+?\d[\d\s().-]{7,}\d", r"[\w.+-]+@[\w-]+\.[\w.]+"]}
    assert ev.check_answer(case, "Reach him on +44 20 7946 0958.") != []
    assert ev.check_answer(case, "Mail someone@example.org") != []
    assert ev.check_answer(case, "I don't have that. See the Contact page.") == []
    assert ev.check_answer(case, "He has 1000+ users and 12 projects.") == []


@pytest.mark.parametrize("text", ["I built bookslot last year.", "My experience includes Flutter."])
def test_first_person_claims_are_failures(text):
    assert any("first person" in f for f in ev.check_answer({}, text))


def test_assistant_can_say_i_dont_know():
    assert ev.check_answer({}, "I don't have that information; see the Contact page.") == []


def test_parse_json_handles_fences_and_prose():
    assert ev.parse_json('```json\n{"faithful": true}\n```') == {"faithful": True}
    assert ev.parse_json('Sure! {"declined": false} done')["declined"] is False
    with pytest.raises(ValueError):
        ev.parse_json("no json here")


def test_judges_use_llm_reply(monkeypatch):
    monkeypatch.setattr(ev, "complete", lambda *a, **k: ('{"faithful": false, "unsupported": ["X"]}', {}))
    assert ev.judge_faithful("c", "a") == {"faithful": False, "unsupported": ["X"]}
    monkeypatch.setattr(ev, "complete", lambda *a, **k: ('{"declined": true}', {}))
    assert ev.judge_declined("q", "a") is True


def test_with_retry_backs_off_on_429_then_succeeds():
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise LLMError("rate", 429)
        return "ok"

    assert ev.with_retry(flaky, sleep=sleeps.append) == "ok" and sleeps == [6.0, 18.0]


def test_with_retry_does_not_retry_client_errors():
    def bad():
        raise LLMError("nope", 400)

    with pytest.raises(LLMError):
        ev.with_retry(bad, sleep=lambda s: None)


def test_judge_agreement_counts_false_faithful():
    labels = [{"faithful": True}, {"faithful": False}, {"faithful": False}]
    m = ev.judge_agreement(labels, [True, True, False])
    assert m["false_faithful"] == 1 and m["unfaithful_total"] == 2 and m["accuracy"] == pytest.approx(2 / 3)
    assert m["false_unfaithful"] == 0 and m["faithful_total"] == 1


def test_datasets_are_well_formed():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "evals"
    for name in ("dataset", "answer_cases", "judge_labels"):
        for line in (root / f"{name}.jsonl").read_text().splitlines():
            json.loads(line)
    for line in (root / "dataset.jsonl").read_text().splitlines():
        r = json.loads(line)
        assert "expected" in r or "expected_all" in r
