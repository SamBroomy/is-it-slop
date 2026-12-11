"""Tests for the is_it_slop inference API.

This module tests the Python wrapper around the Rust inference engine,
including single and batch predictions, result structure, and edge cases.
"""

import pytest
from is_it_slop import (
    DOC_AI_THRESHOLD,
    DOC_HUMAN_THRESHOLD,
    MODEL_VERSION,
    Basis,
    Chunk,
    Classification,
    Hotspot,
    Prediction,
    Strength,
    Verdict,
    is_this_slop,
    is_this_slop_batch,
    is_this_slop_each,
)


class TestConstants:
    """Test module constants."""

    def test_doc_thresholds_valid_and_ordered(self) -> None:
        """Document thresholds should be ordered inside (0, 1)."""
        assert 0.0 < DOC_HUMAN_THRESHOLD < DOC_AI_THRESHOLD < 1.0

    def test_model_version_format(self) -> None:
        """Model version should follow semver format."""
        assert isinstance(MODEL_VERSION, str)
        assert MODEL_VERSION
        parts = MODEL_VERSION.split(".")
        assert len(parts) >= 2
        # Each part should be numeric
        for part in parts:
            assert part.isdigit(), f"Version part '{part}' should be numeric"


class TestPrediction:
    """Test Prediction result object."""

    def test_prediction_attributes(self) -> None:
        """Prediction should have required attributes."""
        result = is_this_slop("This is a test text for prediction.")

        assert hasattr(result, "human_probability")
        assert hasattr(result, "ai_probability")
        assert hasattr(result, "classification")

    def test_prediction_probabilities_sum_to_one(self) -> None:
        """Human and AI probabilities should sum to 1.0."""
        result = is_this_slop("Testing probability sum.")

        total = result.human_probability + result.ai_probability
        assert abs(total - 1.0) < 1e-6, f"Probabilities sum to {total}, expected 1.0"

    def test_prediction_probabilities_in_range(self) -> None:
        """Probabilities should be between 0 and 1."""
        result = is_this_slop("Valid probability range check.")

        assert 0.0 <= result.human_probability <= 1.0
        assert 0.0 <= result.ai_probability <= 1.0
        assert 0.0 <= result.syntactic_ai_probability <= 1.0
        assert 0.0 <= result.lexical_ai_probability <= 1.0
        assert 0.0 <= result.raw_token_ai_mean <= 1.0

    def test_prediction_classification_values(self) -> None:
        """Classification should be one of the four verdicts."""
        result = is_this_slop("Classification label test.")

        assert result.classification in {"Human", "AI", "Mixed", "Uncertain"}

    def test_prediction_chunks_match_text(self) -> None:
        """Chunks should expose character offsets covering the text."""
        text = "héllo wörld ✓ some sample text for chunk slicing."
        result = is_this_slop(text)
        assert len(result.chunks) == result.num_chunks == 1
        chunk = result.chunks[0]
        assert isinstance(chunk, Chunk)
        assert text[chunk.start : chunk.end] == text
        assert 0.0 <= chunk.ai_probability <= 1.0

    def test_prediction_classification_consistency(self) -> None:
        """Explicit binary threshold should collapse verdict to AI or Human."""
        text = "Consistency check between probability and label."
        assert is_this_slop(text, threshold=0.0).classification == Classification.AI
        assert is_this_slop(text, threshold=1.0).classification == Classification.HUMAN

    def test_prediction_repr(self) -> None:
        """Prediction should have string representation."""
        result = is_this_slop("Test repr method.")

        repr_str = repr(result)
        assert isinstance(repr_str, str)
        assert len(repr_str) > 0

    def test_prediction_str(self) -> None:
        """Prediction should have human-readable string."""
        result = is_this_slop("Test str method.")

        str_repr = str(result)
        assert isinstance(str_repr, str)
        assert len(str_repr) > 0


class TestSingleInference:
    """Test single text inference (is_this_slop)."""

    def test_basic_inference(self) -> None:
        """Basic inference should return valid result."""
        text = "This is a sample text for testing the inference pipeline."
        result = is_this_slop(text)

        assert isinstance(result, Prediction)
        assert result.classification in {"Human", "AI", "Mixed", "Uncertain"}

    def test_short_text_inference(self) -> None:
        """Short texts should be handled correctly."""
        result = is_this_slop("Hello world")

        assert isinstance(result, Prediction)
        assert 0.0 <= result.ai_probability <= 1.0

    def test_long_text_inference(self) -> None:
        """Long texts should be chunked and aggregated correctly."""
        # ~500 words to trigger chunking
        long_text = "word example test sample " * 125
        result = is_this_slop(long_text)

        assert isinstance(result, Prediction)
        assert result.classification in {"Human", "AI", "Mixed", "Uncertain"}

    def test_deterministic_inference(self) -> None:
        """Same input should produce identical results."""
        text = "Deterministic test text."

        result1 = is_this_slop(text)
        result2 = is_this_slop(text)

        assert result1.ai_probability == result2.ai_probability
        assert result1.human_probability == result2.human_probability
        assert result1.classification == result2.classification

    def test_custom_threshold_lower(self) -> None:
        """Lower threshold should classify more texts as AI."""
        text = "Test text for threshold sensitivity."

        # Very low threshold (0.0) - binary override to AI
        result_low = is_this_slop(text, threshold=0.0)
        assert result_low.classification == Classification.AI

    def test_custom_threshold_higher(self) -> None:
        """Higher threshold should classify more texts as Human."""
        text = "Test text for conservative classification."

        # Very high threshold (1.0) - binary override to Human
        result_high = is_this_slop(text, threshold=1.0)
        assert result_high.classification == Classification.HUMAN

    def test_threshold_edge_cases(self) -> None:
        """Test threshold boundary behavior."""
        text = "Boundary test for classification threshold."
        result = is_this_slop(text)

        # Test at exact threshold
        result_exact = is_this_slop(text, threshold=result.ai_probability)
        assert result_exact.classification == "AI"  # >= threshold

        # Test just above
        if result.ai_probability < 0.999:
            result_above = is_this_slop(text, threshold=result.ai_probability + 0.001)
            assert result_above.classification == "Human"


class TestBatchInference:
    """Test batch text inference (is_this_slop_batch)."""

    def test_basic_batch_inference(self) -> None:
        """Batch inference should return results for all inputs."""
        texts = ["First test text.", "Second test text.", "Third test text."]
        results = is_this_slop_batch(texts)

        assert len(results) == len(texts)
        assert all(isinstance(r, Prediction) for r in results)

    def test_batch_empty_list(self) -> None:
        """Empty batch raises ValueError."""
        with pytest.raises(ValueError, match="non-empty list"):
            is_this_slop_batch([])

    def test_batch_single_item(self) -> None:
        """Batch with single item should work."""
        texts = ["Single item batch test."]
        results = is_this_slop_batch(texts)

        assert len(results) == 1
        assert isinstance(results[0], Prediction)

    def test_batch_order_preserved(self) -> None:
        """Results should match input order."""
        texts = ["First", "Second", "Third"]
        results = is_this_slop_batch(texts)

        # Each result should correspond to its input
        # We can't test exact values, but we can verify length and type
        assert len(results) == len(texts)
        for result in results:
            assert isinstance(result, Prediction)

    def test_batch_vs_single_consistency(self) -> None:
        """Batch inference should produce same results as individual calls."""
        texts = ["Consistency test one.", "Consistency test two."]

        # Batch inference
        batch_results = is_this_slop_batch(texts)

        # Individual inference
        single_results = [is_this_slop(text) for text in texts]

        # Results should match
        for batch, single in zip(batch_results, single_results, strict=False):
            assert abs(batch.ai_probability - single.ai_probability) < 1e-6
            assert batch.classification == single.classification

    def test_batch_with_custom_threshold(self) -> None:
        """Batch inference should respect custom threshold."""
        texts = ["Test 1", "Test 2", "Test 3"]
        threshold = 0.7

        results = is_this_slop_batch(texts, threshold=threshold)

        # Verify threshold is applied to all results
        for result in results:
            if result.ai_probability >= threshold:
                assert result.classification == "AI"
            else:
                assert result.classification == "Human"

    def test_batch_large(self) -> None:
        """Large batch should be processed efficiently."""
        texts = [f"Test text number {i}" for i in range(100)]
        results = is_this_slop_batch(texts)

        assert len(results) == 100
        assert all(isinstance(r, Prediction) for r in results)

    def test_batch_mixed_lengths(self) -> None:
        """Batch with texts of varying lengths should work."""
        texts = ["Short", "Medium length text here", "Very long text " * 50]
        results = is_this_slop_batch(texts)

        assert len(results) == 3
        assert all(isinstance(r, Prediction) for r in results)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_string(self) -> None:
        """Empty string raises ValueError."""
        with pytest.raises(ValueError, match="non-empty"):
            is_this_slop("")

    def test_whitespace_only(self) -> None:
        """Whitespace-only text raises ValueError, same as empty string."""
        with pytest.raises(ValueError, match="non-empty"):
            is_this_slop("   \n\t  ")

    def test_special_characters(self) -> None:
        """Text with special characters should work."""
        text = "Test with émojis 🚀 and spëcial çhars ñ"
        result = is_this_slop(text)

        assert isinstance(result, Prediction)

    def test_unicode_text(self) -> None:
        """Unicode text in various scripts should work."""
        texts = [
            "日本語テキスト",  # Japanese
            "Текст на русском",  # Russian
            "النص العربي",  # Arabic
            "中文文本",  # Chinese
        ]

        for text in texts:
            result = is_this_slop(text)
            assert isinstance(result, Prediction)

    def test_html_entities(self) -> None:
        """Text with HTML entities should be cleaned."""
        text = "Test&nbsp;with&mdash;HTML&quot;entities"
        result = is_this_slop(text)

        assert isinstance(result, Prediction)

    def test_very_long_single_text(self) -> None:
        """Very long text should not cause issues."""
        # ~2000 words
        long_text = "word " * 2000
        result = is_this_slop(long_text)

        assert isinstance(result, Prediction)

    def test_threshold_validation(self) -> None:
        """Out-of-range threshold raises ValueError."""
        text = "Threshold validation test"

        # Valid thresholds should work
        is_this_slop(text, threshold=0.5)
        is_this_slop(text, threshold=0.0)
        is_this_slop(text, threshold=1.0)

        with pytest.raises(ValueError, match="threshold"):
            is_this_slop(text, threshold=-0.1)

        with pytest.raises(ValueError, match="threshold"):
            is_this_slop(text, threshold=1.5)


class TestApiShape:
    """Shape of the public API: enum labels, immutability, per-text batches."""

    def test_classification_is_enum_and_str_compatible(self) -> None:
        """Classification is an enum that still compares equal to its label."""
        result = is_this_slop("Enum check text.")

        assert isinstance(result.classification, Classification)
        assert result.classification == result.classification.value
        assert str(Classification.AI) == "AI"
        assert Classification.HUMAN == "Human"

    def test_basis_names_the_rule_behind_the_classification(self) -> None:
        """Bands give a score basis; a custom threshold gives a threshold basis."""
        text = "Basis check text with a handful of ordinary words."

        assert isinstance(is_this_slop(text).basis, Basis)
        assert is_this_slop(text, threshold=0.5).basis is Basis.THRESHOLD
        assert str(Basis.SPANS) == "spans"

    def test_short_text_is_a_close_call(self) -> None:
        """Strength is an enum, and a short text is never a clear call."""
        result = is_this_slop("A short note.")

        assert result.is_short_text
        assert result.strength is Strength.CLOSE
        assert str(Strength.CLEAR) == "clear"

    def test_prediction_is_frozen_and_comparable(self) -> None:
        """Prediction is immutable, hashable and has value equality."""
        a = is_this_slop("Equality check text.")
        b = is_this_slop("Equality check text.")

        assert a == b
        assert hash(a) == hash(b)
        with pytest.raises(AttributeError):
            a.ai_probability = 0.0  # ty: ignore[invalid-assignment]  # pyright: ignore[reportAttributeAccessIssue]

    def test_batch_accepts_any_iterable(self) -> None:
        """Batch takes generators and tuples, not just lists."""
        results = is_this_slop_batch(t for t in ("One text.", "Two text."))

        assert len(results) == 2

    def test_batch_blank_text_fails_whole_batch(self) -> None:
        """A blank text fails the all-or-nothing batch."""
        with pytest.raises(ValueError, match="empty"):
            is_this_slop_batch(["Fine text.", ""])

    def test_each_blank_text_gives_none(self) -> None:
        """is_this_slop_each reports blanks per text instead of failing."""
        results = is_this_slop_each(["Fine text.", "", "More fine text."])

        assert len(results) == 3
        assert isinstance(results[0], Prediction)
        assert results[1] is None
        assert isinstance(results[2], Prediction)

    def test_each_empty_list(self) -> None:
        """An empty input gives an empty result."""
        assert is_this_slop_each([]) == []

    def test_each_matches_single(self) -> None:
        """Per-text results agree with single predictions."""
        text = "Consistency between each and single."
        single = is_this_slop(text)
        (each,) = is_this_slop_each([text])

        assert each is not None
        assert abs(each.ai_probability - single.ai_probability) < 1e-4


class TestTokenAnalysis:
    """Test the per-token shares and hotspots."""

    TEXT = "This is a test text for the token analysis. " * 40

    def test_shares_add_up_to_one(self) -> None:
        """The three shares partition the tokens."""
        result = is_this_slop(self.TEXT)

        assert result.token_count > 0
        total = result.ai_share + result.ai_assisted_share + result.human_share
        assert abs(total - 1.0) < 1e-5
        assert all(0.0 <= share <= 1.0 for share in (result.ai_share, result.ai_assisted_share, result.human_share))

    def test_hotspots_only_on_request(self) -> None:
        """Hotspots cost a second tokenization, so they are opt in."""
        assert is_this_slop(self.TEXT).hotspots is None
        assert is_this_slop(self.TEXT, spans=True).hotspots is not None

    def test_hotspots_are_character_offsets_into_the_text(self) -> None:
        """`text[start:end]` is the stretch, even after multi-byte characters."""
        text = "Ünïcödé ✓ " * 80
        spots = is_this_slop(text, spans=True).hotspots

        assert spots is not None
        previous_end = 0
        for spot in spots:
            assert isinstance(spot, Hotspot)
            assert previous_end <= spot.start < spot.end <= len(text)
            assert spot.verdict in {Verdict.AI, Verdict.AI_ASSISTED, Verdict.HUMAN}
            previous_end = spot.end

    def test_batch_and_each_hotspots_match_single(self) -> None:
        """`spans=True` on the batch functions gives the same hotspots as the single call."""
        texts = [self.TEXT, "Ünïcödé ✓ " * 80]
        expected = [is_this_slop(t, spans=True).hotspots for t in texts]

        assert [r.hotspots for r in is_this_slop_batch(texts, spans=True)] == expected
        assert [r.hotspots for r in is_this_slop_each([*texts, ""], spans=True) if r] == expected
        assert all(r.hotspots is None for r in is_this_slop_batch(texts))


class TestWarnings:
    """Test the short-text and mixed-content flags."""

    def test_short_text_flag_follows_length(self) -> None:
        """A one-liner is short; a long document is not."""
        assert is_this_slop("Hello there.").is_short_text
        assert not is_this_slop("This is a test text for the token analysis. " * 40).is_short_text
        assert isinstance(is_this_slop("Hello there.").is_mixed_content, bool)
