import main


def test_store_chunks_repairs_lexical_index_after_vector_write_failure(monkeypatch):
    class Collection:
        def upsert(self, **kwargs):
            raise RuntimeError("simulated vector failure")

    repaired = []
    monkeypatch.setattr(main, "collection", Collection())
    monkeypatch.setattr(main, "embed_texts", lambda *args, **kwargs: [[0.1, 0.2]])
    monkeypatch.setattr(main, "_replace_lexical_rows", lambda *args: None)
    monkeypatch.setattr(main, "_ensure_lexical_index", lambda force=False: repaired.append(force))
    chunk = {"document": "sample.pdf", "section_number": 1, "section_title": "Identification",
             "chunk_index": 0, "page_start": 1, "page_end": 1, "text": "Sample chemical"}

    import pytest
    with pytest.raises(RuntimeError, match="simulated vector failure"):
        main.store_chunks([chunk])

    assert repaired == [True]
