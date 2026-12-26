"""Citation prompt and tolerant-but-strict citation checking."""

import json
import unicodedata
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from production_rag.config import Settings
from production_rag.guardrails import REFUSAL_MESSAGE, check_output_guardrail
from production_rag.pipeline import _generate_answer, run_production_rag
from production_rag.store import build_index, retrieve_hybrid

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
    [
        ("NOT_FOUND", True),
        ("NOT_FOUND.", True),
        ("**NOT_FOUND** [a#1]", True),
        ("NOT_FOUND [a#1]", True),
        ("The context does not say. NOT_FOUND [a#1]", True),
        ("[a#1]", True),
        ("25 mg [a#1]", False),
    ],
)
def test_not_found_token_and_citation_only_replies_are_refused(monkeypatch, tmp_path, reply, refused):
    _patch_ollama(monkeypatch, reply)
    chunk = {"chunk_id": "a#1", "source": "a.md", "text": "Dose is 25 mg.", "stage1_score": 1.0}
    monkeypatch.setattr("production_rag.pipeline.retrieve_hybrid", lambda *a, **k: [chunk])
    settings = Settings(provider="ollama", traces_file=tmp_path / "t.jsonl")
    result = run_production_rag("What is the dose?", settings)
    assert result.refused is refused
    assert "NOT_FOUND" not in result.answer


def test_answer_that_explains_a_not_found_code_is_kept(monkeypatch, tmp_path):
    reply = "Error code NOT_FOUND means the shipment ID is unknown [a#1]"
    _patch_ollama(monkeypatch, reply)
    chunk = {"chunk_id": "a#1", "source": "a.md", "text": "NOT_FOUND: unknown shipment ID.", "stage1_score": 1.0}
    monkeypatch.setattr("production_rag.pipeline.retrieve_hybrid", lambda *a, **k: [chunk])
    result = run_production_rag("What does NOT_FOUND mean?", Settings(provider="ollama", traces_file=tmp_path / "t"))
    assert result.answer == reply and not result.refused


def test_output_guardrail_never_returns_ungrounded_text_without_contexts():
    out = check_output_guardrail("Dose is 999 mg, trust me", valid_chunk_ids=set())
    assert out.refused and out.sanitized_text == REFUSAL_MESSAGE


def _index(tmp_path, files: dict[str, str]) -> Settings:
    for name, text in files.items():
        path = tmp_path / "docs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    settings = Settings(docs_dir=tmp_path / "docs", index_dir=tmp_path / "idx", traces_file=tmp_path / "t.jsonl")
    build_index(settings)
    return settings


def test_files_with_the_same_name_get_distinct_ids_and_sources(tmp_path):
    names = ["eu/policy.md", "us/policy.md", "us/policy.txt", "us/Policy .md"]
    settings = _index(tmp_path, {name: "Refund window ZX-9" for name in names})
    hits = retrieve_hybrid("Refund window ZX-9", settings, top_k=9)
    assert {h["source"] for h in hits} == set(names)
    assert len({h["chunk_id"] for h in hits}) == 4
    assert "eu/policy#1" in {h["chunk_id"] for h in hits}


@pytest.mark.parametrize(
    "name", ["report [final].md", "invoice-2024010112345678.md", "patient 123-45-6789.md", "Quy định, bản 2.md", "!.md"]
)
def test_any_file_name_gives_a_citable_id(tmp_path, name):
    settings = _index(tmp_path, {name: "Refund window ZX-9 is 14 days."})
    result = run_production_rag("Refund window ZX-9", settings)
    assert not result.refused
    assert result.citations_used == [result.contexts[0]["chunk_id"]]
    # Several IDs in one bracket, as LLMs often write them
    cid = result.citations_used[0].removesuffix("#1")
    out = check_output_guardrail(f"x [{cid}#1, {cid}#2]", valid_chunk_ids={f"{cid}#1", f"{cid}#2"})
    assert len(out.citations_used) == 2


def test_index_built_from_another_docs_dir_asks_for_reingest(tmp_path):
    settings = Settings(docs_dir=Path("data/docs_vi"), index_dir=tmp_path)
    build_index(settings)
    with pytest.raises(ValueError, match="docs_vi.*ingest"):
        retrieve_hybrid("TRIAL-HB-402", replace(settings, docs_dir=Path("data/docs")), top_k=3)


@pytest.mark.parametrize(
    "docs_dir, eval_file, unrelated",
    [
        ("data/docs", "data/eval_set.json", ["What is the capital of France?", "How do I bake bread?"]),
        ("data/docs_vi", "data/eval_set_vi.json", ["Thủ đô của Pháp là gì?", "Thời tiết hôm nay ở Hà Nội thế nào?"]),
    ],
)
@pytest.mark.parametrize("reranker", ["none", "lexical"])
def test_offline_mode_answers_the_eval_set_and_refuses_unrelated_questions(
    tmp_path, docs_dir, eval_file, unrelated, reranker
):
    settings = Settings(docs_dir=Path(docs_dir), index_dir=tmp_path / "idx", traces_file=tmp_path / "t.jsonl")
    build_index(settings)
    for item in json.loads(Path(eval_file).read_text(encoding="utf-8")):
        assert not run_production_rag(item["question"], settings, reranker_override=reranker).refused, item
    for question in unrelated:
        assert run_production_rag(question, settings, reranker_override=reranker).refused, question
