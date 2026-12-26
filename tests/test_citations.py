"""Citation prompt and tolerant-but-strict citation checking."""

import unicodedata

import httpx
import pytest

from production_rag.config import Settings
from production_rag.guardrails import check_output_guardrail
from production_rag.pipeline import _generate_answer, run_production_rag

VALID = {"trial_protocol#3", "adverse_events#3", "quy định nghỉ phép#2"}


@pytest.mark.parametrize(
    "answer, used",
    [
        ("25 mg [trial_protocol#3]", ["trial_protocol#3"]),
        ("25 mg [Trial_Protocol#3]", ["trial_protocol#3"]),
        ("x [trial_protocol#3, adverse_events#3]", ["trial_protocol#3", "adverse_events#3"]),
        ("x [trial_protocol#3 #adverse_events#3]", ["trial_protocol#3", "adverse_events#3"]),
        ("15 ngày [quy định nghỉ phép#2]", ["quy định nghỉ phép#2"]),
        (unicodedata.normalize("NFD", "15 ngày [quy định nghỉ phép#2]"), ["quy định nghỉ phép#2"]),
    ],
)
def test_valid_citations_are_recognized_and_normalized(answer, used):
    out = check_output_guardrail(answer, valid_chunk_ids=VALID)
    assert not out.refused
    assert out.citations_used == used
    assert all(f"[{cid}]" in out.sanitized_text for cid in used)


@pytest.mark.parametrize("cite", ["source#3", "SAE-REPORT-24H#1", "trial_protocol#4", "trial_protocl#3"])
def test_wrong_ids_still_fail_closed(cite):
    out = check_output_guardrail(f"25 mg [{cite}]", valid_chunk_ids=VALID)
    assert out.refused
    assert out.stripped_citations == [cite]


def test_mixed_bracket_keeps_valid_id_and_strips_fabricated_one():
    out = check_output_guardrail("x [trial_protocol#3, fake#9]", valid_chunk_ids=VALID)
    assert out.sanitized_text == "x [trial_protocol#3]"
    assert out.stripped_citations == ["fake#9"]


def test_ambiguous_case_is_not_guessed():
    assert check_output_guardrail("x [DOC#1]", valid_chunk_ids={"doc#1", "Doc#1"}).refused


def test_bracketed_prose_is_left_alone():
    out = check_output_guardrail("x [see item #3] [trial_protocol#3]", valid_chunk_ids=VALID)
    assert out.sanitized_text == "x [see item #3] [trial_protocol#3]"


def _patch_ollama(monkeypatch, reply: str) -> list[dict]:
    sent: list[dict] = []

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, json):
            sent.extend(json["messages"])
            return httpx.Response(200, json={"message": {"content": reply}}, request=httpx.Request("POST", "http://x"))

    monkeypatch.setattr(httpx, "Client", _Client)
    return sent


def test_prompt_lists_citable_ids_without_a_fake_example(monkeypatch):
    sent = _patch_ollama(monkeypatch, "ok")
    ctx = [{"chunk_id": cid, "source": "s.md", "text": "t"} for cid in ("a#1", "b#2")]
    _generate_answer("q", ctx, Settings(provider="ollama"))
    assert "Chunk IDs you may cite: [a#1] [b#2]" in sent[1]["content"]
    assert "source#1" not in sent[0]["content"]


@pytest.mark.parametrize(
    "question, hinted",
    [
        ("Nhân viên được nghỉ mấy ngày?", True),
        (unicodedata.normalize("NFD", "Nhân viên được nghỉ mấy ngày?"), True),
        ("How many days off?", False),
        ("Où est le café?", False),
    ],
)
def test_vietnamese_questions_get_a_language_hint(monkeypatch, question, hinted):
    sent = _patch_ollama(monkeypatch, "ok")
    _generate_answer(question, [{"chunk_id": "a#1", "source": "a.md", "text": "t"}], Settings(provider="ollama"))
    assert ("Trả lời bằng tiếng Việt" in sent[1]["content"]) is hinted


@pytest.mark.parametrize(
    "reply, refused",
    [("NOT_FOUND", True), ("NOT_FOUND [a#1]", True), ("[a#1]", True), ("25 mg [a#1]", False)],
)
def test_not_found_token_and_citation_only_replies_are_refused(monkeypatch, tmp_path, reply, refused):
    _patch_ollama(monkeypatch, reply)
    chunk = {"chunk_id": "a#1", "source": "a.md", "text": "Dose is 25 mg.", "stage1_score": 1.0}
    monkeypatch.setattr("production_rag.pipeline.retrieve_hybrid", lambda *a, **k: [chunk])
    settings = Settings(provider="ollama", traces_file=tmp_path / "t.jsonl")
    result = run_production_rag("What is the dose?", settings)
    assert result.refused is refused
    assert "NOT_FOUND" not in result.answer
