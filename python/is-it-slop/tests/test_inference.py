"""Tests for the is_it_slop inference API."""

import copy
import dataclasses
import pickle
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys

import is_it_slop
import pytest
from is_it_slop import (
    BRANCH_SPLIT_GAP,
    DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD,
    MIN_JUDGED_TOKENS,
    MIXED_MIN_SHARE,
    MODEL_VERSION,
    SHORT_TEXT_WARNING_TOKENS,
    Analysis,
    Backend,
    BackendInfo,
    Basis,
    Chunk,
    Classification,
    SentenceScore,
    Span,
    SpanLabel,
    Strength,
    Truncation,
    analyze,
    analyze_batch,
    analyze_each,
    available_backends,
    backend_info,
    classify,
    fallback_report,
    warm_up,
)


class TestConstants:
    """Test module constants."""

    def test_doc_thresholds_valid_and_ordered(self) -> None:
        assert 0.0 < DOC_HUMAN_THRESHOLD < DOC_AI_THRESHOLD < 1.0
        assert SHORT_TEXT_WARNING_TOKENS == 64
        assert MIN_JUDGED_TOKENS == 16
        assert 0.0 < MIXED_MIN_SHARE < 0.5
        assert 0.0 < BRANCH_SPLIT_GAP < 0.5

    def test_model_version_format(self) -> None:
        assert isinstance(MODEL_VERSION, str)
        assert MODEL_VERSION
        parts = MODEL_VERSION.split(".")
        assert len(parts) >= 2
        for part in parts:
            assert part.isdigit(), f"Version part '{part}' should be numeric"


class TestAnalysis:
    """Test Analysis result object."""

    def test_analysis_attributes_and_branches(self) -> None:
        result = analyze("This is a test text for analysis.")

        assert isinstance(result, Analysis)
        assert abs(result.human_probability + result.ai_probability - 1.0) < 1e-6
        assert 0.0 <= result.human_probability <= 1.0
        assert 0.0 <= result.ai_probability <= 1.0
        assert 0.0 <= result.structure_ai_probability <= 1.0
        assert 0.0 <= result.word_choice_ai_probability <= 1.0
        assert abs(result.branch_gap - abs(result.structure_ai_probability - result.word_choice_ai_probability)) < 1e-6
        assert 0.0 <= result.raw_token_ai_mean <= 1.0
        assert result.classification in {"human", "ai", "mixed", "uncertain"}
        assert repr(result)
        assert str(result)

    def test_analysis_chunks_match_text(self) -> None:
        text = "héllo wörld ✓ some sample text for chunk slicing."
        result = analyze(text)
        assert len(result.chunks) == result.chunk_count == 1
        chunk = result.chunks[0]
        assert isinstance(chunk, Chunk)
        assert text[chunk.start : chunk.end] == text
        assert 0.0 <= chunk.ai_probability <= 1.0
        assert abs(chunk.ai_probability + chunk.human_probability - 1.0) < 1e-6

    def test_top_ai_sentences_slicing_and_ordering(self) -> None:
        text = (
            "First ordinary human sentence with unicode café. "
            "Furthermore, delving into this transformative paradigm shift fosters holistic synergy. "
            "Third short closing sentence."
        )
        assert analyze(text).top_ai_sentences == ()
        result = analyze(text, top_sentences=2)
        assert 1 <= len(result.top_ai_sentences) <= 2
        for s in result.top_ai_sentences:
            assert isinstance(s, SentenceScore)
            assert 0 <= s.start < s.end <= len(text)
            assert text[s.start : s.end].strip() == text[s.start : s.end]
            assert s.tokens > 0
            assert 0.0 <= s.ai_probability <= 1.0
        if len(result.top_ai_sentences) == 2:
            assert result.top_ai_sentences[0].ai_probability >= result.top_ai_sentences[1].ai_probability


class TestSingleInference:
    """Test single text inference (analyze, classify, warm_up)."""

    def test_warm_up_and_classify(self) -> None:
        warm_up()
        text = "This is a sample text for testing the inference pipeline."
        analysis = analyze(text)
        assert classify(text) == analysis.classification
        assert classify(text, threshold=0.0) is Classification.AI
        assert classify(text, threshold=1.0) is Classification.HUMAN

    def test_short_and_long_text_inference(self) -> None:
        assert isinstance(analyze("Hello world"), Analysis)
        long_text = "word example test sample " * 125
        result = analyze(long_text)
        assert isinstance(result, Analysis)
        assert result.chunk_count >= 2

    def test_truncation_reports_what_the_model_read(self) -> None:
        short = analyze("A short text.")
        assert not short.is_truncated
        assert short.truncation is None

        text = "The quick brown fox jumps over the lazy dog. " * 10_000
        result = analyze(text)
        assert result.is_truncated
        cut = result.truncation
        assert isinstance(cut, Truncation)
        assert cut.tokens_read == result.token_count
        assert 0 < cut.chars_read < cut.chars_total == len(text)

    def test_deterministic_inference(self) -> None:
        text = "Deterministic test text."
        assert analyze(text) == analyze(text)

    def test_threshold_edge_cases(self) -> None:
        text = "Boundary test for classification threshold."
        result = analyze(text)
        assert analyze(text, threshold=0.0).classification is Classification.AI
        assert analyze(text, threshold=1.0).classification is Classification.HUMAN
        assert analyze(text, threshold=result.ai_probability).classification == "ai"
        if result.ai_probability < 0.999:
            assert analyze(text, threshold=result.ai_probability + 0.001).classification == "human"

    def test_threshold_round_trip_and_reclassification(self) -> None:
        text = "Reclassify this analysis at other thresholds."
        result = analyze(text)
        assert result.threshold is None
        assert analyze(text, threshold=0.3).threshold == pytest.approx(0.3)
        for t in (0.0, 0.25, 0.3, result.ai_probability, 1.0):
            at = analyze(text, threshold=t)
            assert result.classification_at(t) is at.classification
            assert result.is_ai_at(t) == (at.classification is Classification.AI)
        with pytest.raises(ValueError, match="threshold"):
            result.classification_at(1.5)
        with pytest.raises(ValueError, match="threshold"):
            result.is_ai_at(-0.1)

    def test_token_probabilities(self) -> None:
        result = analyze("Every token the model reads gets its own probability.")
        probabilities = result.token_probabilities
        assert len(probabilities) == result.token_count > 0
        assert all(0.0 <= p <= 1.0 for p in probabilities)

    def test_analysis_is_plain_data(self) -> None:
        result = analyze("An analysis can be pickled, copied and turned into a dict.", spans=True)
        assert pickle.loads(pickle.dumps(result)) == result
        assert copy.deepcopy(result) == result
        assert dataclasses.asdict(result)["token_probabilities"] == result.token_probabilities


class TestBatchInference:
    """Test batch text inference (analyze_batch, analyze_each)."""

    def test_basic_batch_and_consistency(self) -> None:
        texts = ["First test text.", "Second test text.", "Third test text."]
        batch_results = analyze_batch(texts)
        single_results = [analyze(t) for t in texts]
        assert len(batch_results) == len(texts)
        for batch, single in zip(batch_results, single_results, strict=True):
            assert abs(batch.ai_probability - single.ai_probability) < 1e-6
            assert batch.classification == single.classification

    def test_batch_empty_list(self) -> None:
        with pytest.raises(ValueError, match="at least one text"):
            analyze_batch([])

    def test_batch_blank_error_names_the_first_blank_text(self) -> None:
        with pytest.raises(ValueError, match=r"text 1 is blank.*analyze_each"):
            analyze_batch(["Fine text.", "   ", ""])

    def test_bare_str_or_bytes_is_not_a_batch(self) -> None:
        for texts in ("Some text.", b"Some text."):
            with pytest.raises(TypeError, match="iterable of str"):
                analyze_batch(texts)  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]
            with pytest.raises(TypeError, match="iterable of str"):
                analyze_each(texts)  # ty: ignore[invalid-argument-type]  # pyright: ignore[reportArgumentType]

    def test_batch_with_custom_threshold_and_mixed_lengths(self) -> None:
        texts = ["Short", "Medium length text here", "Very long text " * 50]
        results = analyze_batch(texts, threshold=0.7)
        assert len(results) == 3
        for r in results:
            assert r.basis is Basis.THRESHOLD
            assert r.classification == ("ai" if r.ai_probability >= 0.7 else "human")

    def test_batch_accepts_any_iterable_and_fails_on_blank(self) -> None:
        assert len(analyze_batch(t for t in ("One text.", "Two text."))) == 2
        with pytest.raises(ValueError, match="blank"):
            analyze_batch(["Fine text.", ""])

    def test_each_blank_and_empty_and_consistency(self) -> None:
        assert analyze_each([]) == []
        results = analyze_each(["Fine text.", "", "More fine text."])
        assert len(results) == 3
        assert isinstance(results[0], Analysis)
        assert results[1] is None
        assert isinstance(results[2], Analysis)

        text = "Consistency between each and single."
        (each,) = analyze_each([text])
        assert each is not None
        assert abs(each.ai_probability - analyze(text).ai_probability) < 1e-4

    def test_strategy_options_keep_results(self) -> None:
        texts = ["First test text.", "A second, somewhat longer test text.", "Third."]
        default = analyze_batch(texts)
        for docs_per_forward, concurrent in ((1, False), (2, True), (None, False), (3, None)):
            tuned = analyze_batch(texts, docs_per_forward=docs_per_forward, concurrent=concurrent)
            for a, b in zip(tuned, default, strict=True):
                assert a.ai_probability == pytest.approx(b.ai_probability, abs=1e-5)
                assert a.classification == b.classification
        assert analyze(texts[0], docs_per_forward=1) == analyze(texts[0])
        for bad in (0, -1):
            with pytest.raises(ValueError, match="docs_per_forward"):
                analyze_batch(texts, docs_per_forward=bad)
            with pytest.raises(ValueError, match="docs_per_forward"):
                classify(texts[0], docs_per_forward=bad)

    def test_backend_selection(self) -> None:
        assert Backend.FLEX in available_backends()
        assert all(isinstance(backend, Backend) for backend in available_backends())
        assert "auto" not in available_backends()
        text = "Backend selection keeps the score."
        flex = analyze(text, backend="flex")
        assert flex == analyze(text, backend=Backend.FLEX)
        auto = analyze(text)
        assert auto.classification == flex.classification
        assert auto.ai_probability == pytest.approx(flex.ai_probability, abs=1e-4)
        batch_flex = analyze_batch([text], backend="flex")[0]
        assert batch_flex.classification == auto.classification
        assert batch_flex.ai_probability == pytest.approx(auto.ai_probability, abs=1e-4)
        with pytest.raises(ValueError, match="unknown backend"):
            analyze(text, backend="tpu")
        for backend in Backend:
            # Every member is a name Rust knows: it runs, or this build or host lacks it.
            if backend in {Backend.AUTO, *available_backends()}:
                backend_info(backend=backend)
            else:
                with pytest.raises(ValueError, match="unavailable"):
                    backend_info(backend=backend)
        if "cuda" not in available_backends():
            with pytest.raises(ValueError, match="unavailable"):
                analyze(text, backend="cuda")
            with pytest.raises(ValueError, match="unavailable"):
                backend_info(backend="cuda")
        assert backend_info(backend="flex") == BackendInfo(backend=Backend.FLEX, device="flex")
        assert fallback_report(backend="flex") is None
        warm_up(backend="flex")

    def test_backend_reads_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("IS_IT_SLOP_BACKEND", "bogus")
        with pytest.raises(ValueError, match="IS_IT_SLOP_BACKEND"):
            analyze("Some text.")
        with pytest.raises(ValueError, match="IS_IT_SLOP_BACKEND"):
            analyze_each([])
        assert backend_info(backend="flex").backend == "flex"
        monkeypatch.setenv("IS_IT_SLOP_BACKEND", "flex")
        assert backend_info().backend == "flex"

        monkeypatch.setenv("IS_IT_SLOP_CPU_FALLBACK", "0")
        assert analyze("Some text.").ai_probability >= 0.0
        monkeypatch.setenv("IS_IT_SLOP_CPU_FALLBACK", "maybe")
        with pytest.raises(ValueError, match="IS_IT_SLOP_CPU_FALLBACK"):
            analyze("Some text.")
        with pytest.raises(ValueError, match="IS_IT_SLOP_CPU_FALLBACK"):
            analyze_each([])
        assert analyze("Some text.", cpu_fallback=False).ai_probability >= 0.0
        assert backend_info().backend == "flex"
        assert fallback_report() is None

    def test_each_validates_backend_on_empty_input(self) -> None:
        with pytest.raises(ValueError, match="unknown backend"):
            analyze_each([], backend="tpu")

    def test_classification_values_match_the_cli(self) -> None:
        assert Classification.AI == "ai"
        assert Classification.AI.label == "AI"
        assert Classification.UNCERTAIN.label == "Uncertain"
        assert SpanLabel.AI_ASSISTED == "ai_assisted"
        assert str(analyze("Some text.", threshold=0.0)).startswith("AI (AI: ")

    def test_cpu_fallback_option_keeps_results(self) -> None:
        text = "A short sentence for the fallback option."
        base = analyze(text)
        assert analyze(text, cpu_fallback=False).ai_probability == base.ai_probability
        assert classify(text, cpu_fallback=False) == base.classification
        assert analyze_batch([text], cpu_fallback=False)[0].ai_probability == base.ai_probability
        each = analyze_each([text], cpu_fallback=False)[0]
        assert each is not None
        assert each.ai_probability == base.ai_probability


class TestPublicModule:
    """The public names report `is_it_slop`, not the private implementation module."""

    def test_public_objects_report_the_package(self) -> None:
        for name in is_it_slop.__all__:
            module = getattr(getattr(is_it_slop, name), "__module__", "is_it_slop")
            assert module == "is_it_slop", name

    def test_module_entry_point_runs_the_cli(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "is_it_slop", "--version"], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0
        assert result.stdout.startswith("is-it-slop ")


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_blank_inputs(self) -> None:
        for blank in ("", "   \n\t  "):
            with pytest.raises(ValueError, match="empty or only whitespace"):
                analyze(blank)
            with pytest.raises(ValueError, match="empty or only whitespace"):
                classify(blank)

    def test_unicode_and_html_entities(self) -> None:
        for text in (
            "Test with émojis 🚀 and spëcial çhars ñ",
            "日本語テキスト",
            "Текст на русском",
            "النص العربي",
            "Test&nbsp;with&mdash;HTML&quot;entities",
        ):
            assert isinstance(analyze(text), Analysis)

    def test_threshold_validation(self) -> None:
        text = "Threshold validation test"
        analyze(text, threshold=0.0)
        analyze(text, threshold=0.5)
        analyze(text, threshold=1.0)
        with pytest.raises(ValueError, match="threshold"):
            analyze(text, threshold=-0.1)
        with pytest.raises(ValueError, match="threshold"):
            analyze(text, threshold=1.5)
        with pytest.raises(ValueError, match="top_sentences"):
            analyze(text, top_sentences=-1)
        with pytest.raises(ValueError, match="top_sentences"):
            analyze("", top_sentences=-1)
        with pytest.raises(ValueError, match="top_sentences"):
            analyze_batch([text], top_sentences=-1)
        with pytest.raises(ValueError, match="top_sentences"):
            analyze_each([], top_sentences=-1)


class TestApiShapeAndTokens:
    """Enum labels, immutability, spans, and warnings."""

    TEXT = "This is a test text for the token analysis. " * 40

    def test_enums_and_immutability(self) -> None:
        result = analyze("A short note.")
        assert isinstance(result.classification, Classification)
        assert isinstance(result.basis, Basis)
        assert isinstance(result.strength, Strength)
        assert result.is_short_text
        assert result.strength is Strength.CLOSE
        assert result.classification is Classification.UNCERTAIN
        assert result.basis is Basis.TOO_SHORT
        assert SpanLabel.HUMAN.label == "Human"
        assert SpanLabel.AI_ASSISTED.label == "AI-assisted"
        assert SpanLabel.AI.label == "AI"
        assert 0.0 < result.ai_probability < 1.0
        assert analyze("Basis check text.", threshold=0.5).basis is Basis.THRESHOLD
        assert result == analyze("A short note.")
        assert hash(result) == hash(analyze("A short note."))
        with pytest.raises(AttributeError):
            result.ai_probability = 0.0  # ty: ignore[invalid-assignment]  # pyright: ignore[reportAttributeAccessIssue]

    def test_shares_and_spans(self) -> None:
        result = analyze(self.TEXT)
        assert result.token_count > 0
        assert abs(result.ai_share + result.ai_assisted_share + result.human_share - 1.0) < 1e-5
        assert result.spans is None

        text = "Ünïcödé ✓ " * 80
        spans = analyze(text, spans=True).spans
        assert spans is not None
        previous_end = 0
        for span in spans:
            assert isinstance(span, Span)
            assert previous_end <= span.start < span.end <= len(text)
            assert span.label in {SpanLabel.AI, SpanLabel.AI_ASSISTED, SpanLabel.HUMAN}
            previous_end = span.end

        texts = [self.TEXT, text]
        expected = [analyze(t, spans=True).spans for t in texts]
        assert [r.spans for r in analyze_batch(texts, spans=True)] == expected
        assert [r.spans for r in analyze_each([*texts, ""], spans=True) if r] == expected
        assert not analyze(self.TEXT).is_short_text
