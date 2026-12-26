import httpx
import pytest

from production_rag.config import ProviderError, Settings
from production_rag.pipeline import _generate_answer
from production_rag.store import UnsafePathError, build_index, collect_docs, embed_texts, retrieve_hybrid


def test_collect_docs_blocks_symlink_escape_hidden_target_disallowed_ext_broken_and_circular(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "valid.md").write_text("# Valid\n\nTRIAL-HB-402 is active.\n", encoding="utf-8")

    # Outside file
    outside = tmp_path / "outside.md"
    outside.write_text("secret outside", encoding="utf-8")
    escape_link = docs / "escape.md"
    escape_link.symlink_to(outside)
    with pytest.raises(UnsafePathError, match="outside"):
        collect_docs(docs)
    escape_link.unlink()

    # Symlink inside docs targeting hidden .env
    (docs / ".env").write_text("OPENAI_API_KEY=sk-proj-secret", encoding="utf-8")
    hidden_link = docs / "notes.md"
    hidden_link.symlink_to(docs / ".env")
    with pytest.raises(UnsafePathError, match="hidden"):
        collect_docs(docs)
    hidden_link.unlink()

    # Symlink inside docs targeting disallowed extension .json
    (docs / "creds.json").write_text('{"key": "secret"}', encoding="utf-8")
    ext_link = docs / "alias.md"
    ext_link.symlink_to(docs / "creds.json")
    with pytest.raises(UnsafePathError, match="disallowed"):
        collect_docs(docs)
    ext_link.unlink()

    # Broken .md symlink raises UnsafePathError (not FileNotFoundError)
    broken = docs / "dangling.md"
    broken.symlink_to(docs / "missing_target.md")
    with pytest.raises(UnsafePathError, match="Broken symlink"):
        collect_docs(docs)
    broken.unlink()

    # Circular symlink as docs_dir raises UnsafePathError (not FileNotFoundError)
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(UnsafePathError, match="Circular symlink"):
        collect_docs(loop_a)

    # Missing docs_dir raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        collect_docs(tmp_path / "does_not_exist")


def test_build_index_validates_embedding_count_and_retrieve_checks_provider_and_zero_signal(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sop.md").write_text("# SOP\n\nProtocol TRIAL-HB-402 administers 25 mg BID.\n", encoding="utf-8")
    index_dir = tmp_path / "index"

    # Embedding count mismatch fails cleanly with ProviderError
    monkeypatch.setattr("production_rag.store.embed_texts", lambda texts, settings: [])
    with pytest.raises(ProviderError, match="embedding"):
        build_index(Settings(provider="fake", docs_dir=docs, index_dir=index_dir))

    monkeypatch.undo()
    settings_fake = Settings(provider="fake", docs_dir=docs, index_dir=index_dir)
    info = build_index(settings_fake)
    assert info["chunks"] >= 1

    # Provider / model mismatch raises ValueError instructing re-ingest
    settings_ollama = Settings(provider="ollama", docs_dir=docs, index_dir=index_dir)
    with pytest.raises(ValueError, match="ingest"):
        retrieve_hybrid("TRIAL-HB-402", settings_ollama, top_k=3)

    # Completely unrelated query with zero semantic & lexical overlap returns []
    assert retrieve_hybrid("zzqxjkwvplmnbvcxz", settings_fake, top_k=3) == []


def test_live_http_errors_and_null_openai_content_raise_provider_error_without_secret_leak(monkeypatch):
    class _ErrClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            raise httpx.ConnectError("Connection refused Bearer sk-proj-SUPERSECRET123456")

    monkeypatch.setattr(httpx, "Client", _ErrClient)
    ollama_settings = Settings(provider="ollama")
    with pytest.raises(ProviderError) as exc_info:
        embed_texts(["hello"], ollama_settings)
    assert "SUPERSECRET123456" not in str(exc_info.value)

    with pytest.raises(ProviderError):
        _generate_answer("hello", [{"chunk_id": "a#1", "source": "a.md", "text": "ctx"}], ollama_settings)

    # OpenAI returning content: None must raise ProviderError (not coerce to "None")
    class _NullContentClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            req = httpx.Request("POST", f"https://api.openai.com/v1{url}")
            return httpx.Response(200, json={"choices": [{"message": {"content": None}}]}, request=req)

    monkeypatch.setattr(httpx, "Client", _NullContentClient)
    openai_settings = Settings(provider="openai", openai_api_key="sk-proj-fake1234567890-abcdef")
    with pytest.raises(ProviderError, match="empty|content"):
        _generate_answer("hello", [{"chunk_id": "a#1", "source": "a.md", "text": "ctx"}], openai_settings)
