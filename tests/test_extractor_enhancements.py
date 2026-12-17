"""Tests for sisyphus core extractor/paragraph enhancements."""
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from sisyphus.chain.extract import Extractor, _wrap_for_llm
from sisyphus.chain.paragraph import Paragraph, render_docs


class _DummyRecord(BaseModel):
    name: str
    value: float


def test_render_docs_preserves_tables_and_strips_boilerplate():
    docs = [
        Paragraph(Document("Short abstract.", metadata={"sub_titles": "Abstract", "title": "Paper"}), id_=0),
        Paragraph(Document("Body A " + ("x" * 300), metadata={"sub_titles": "1 Results"}), id_=1),
        Paragraph(Document("Body B " + ("y" * 300), metadata={"sub_titles": "2 Discussion"}), id_=2),
        Paragraph(Document("[1] Reference A\n[2] Reference B", metadata={"sub_titles": "References"}), id_=3),
        Paragraph(Document("Sample | Porosity(%)\nHA80 | 55.2", metadata={"sub_titles": "table"}), id_=4),
    ]
    rendered = render_docs(
        docs,
        "Paper Title",
        max_chars=260,
        preserve_tables=True,
        exclude_boilerplate=True,
    )
    assert "Short abstract." in rendered
    assert "HA80 | 55.2" in rendered
    assert "[1] Reference A" not in rendered


def test_wrap_for_llm_ignores_extra_fields():
    wrapped, was_list = _wrap_for_llm(list[_DummyRecord])
    assert was_list is True
    obj = wrapped.model_validate({"records": [{"name": "A", "value": 1.5}], "unexpected_null": None})
    assert len(obj.records) == 1
    assert obj.records[0].name == "A"


class _FakeStructuredModel:
    preferred_structured_methods = ("function_calling",)

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def with_structured_output(self, schema, method="function_calling"):
        def _invoke(_prompt_val):
            idx = self.calls
            self.calls += 1
            return self._responses[idx]

        return RunnableLambda(_invoke)


def test_extractor_retries_on_none_structured_output():
    wrapped, _ = _wrap_for_llm(list[_DummyRecord])
    good = wrapped.model_validate({"records": [{"name": "HA8", "value": 8.0}]})

    class _RetryingExtractor(Extractor):
        properties = ["structure"]
        schema = list[_DummyRecord]
        model = _FakeStructuredModel([None, good])
        prompt = ChatPromptTemplate([("user", "{text}")])
        max_retries = 3

    ext = _RetryingExtractor()
    p = Paragraph(Document("HA8 has 8% HA.", metadata={"sub_titles": "Results"}), id_=1, labels=["structure"])
    recs = ext.extract_one(p)
    assert ext.model.calls == 2
    assert len(recs) == 1
    assert recs[0].name == "HA8"


def test_extractor_prepare_includes_abstract_and_tables():
    class _CtxExtractor(Extractor):
        properties = ["mechanics"]
        include_abstract = True
        include_tables = True
        exclude_boilerplate = True
        preserve_tables = True
        max_chars = 500

    ext = _CtxExtractor()
    paras = [
        Paragraph(Document("Abstract info", metadata={"sub_titles": "Abstract", "title": "T"}), id_=0, labels=[]),
        Paragraph(Document("Compressive strength 12 MPa", metadata={"sub_titles": "Results"}), id_=1, labels=["mechanics"]),
        Paragraph(Document("Ref 1", metadata={"sub_titles": "References"}), id_=2, labels=["mechanics"]),
        Paragraph(Document("Table 1 data", metadata={"sub_titles": "table"}), id_=3, labels=[]),
    ]
    groups = ext.prepare(paras)
    assert len(groups) == 1
    txt = groups[0].page_content
    assert "Abstract info" in txt
    assert "Compressive strength 12 MPa" in txt
    assert "Table 1 data" in txt
    assert "Ref 1" not in txt
