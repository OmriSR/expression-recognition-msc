"""Unit tests for fer.data.label_map."""

import pytest
from fer.data.label_map import CLASS_NAMES, EXCLUDED_LABELS, RAFDB_TO_BINARY, map_label


class TestClassNames:
    def test_length_matches_num_classes(self):
        """CLASS_NAMES must have exactly 3 entries (one per new class)."""
        expected_num_classes = 3
        assert len(CLASS_NAMES) == expected_num_classes

    def test_class_names_are_strings(self):
        assert all(isinstance(name, str) for name in CLASS_NAMES)

    def test_expected_names(self):
        assert CLASS_NAMES == ["happy", "upset", "neutral"]


class TestRAFDBToBinary:
    def test_happiness_maps_to_happy(self):
        """Original label 4 (Happiness) -> 0 (happy)."""
        assert RAFDB_TO_BINARY[4] == 0

    def test_fear_maps_to_upset(self):
        """Original label 2 (Fear) -> 1 (upset)."""
        assert RAFDB_TO_BINARY[2] == 1

    def test_disgust_maps_to_upset(self):
        """Original label 3 (Disgust) -> 1 (upset)."""
        assert RAFDB_TO_BINARY[3] == 1

    def test_sadness_maps_to_upset(self):
        """Original label 5 (Sadness) -> 1 (upset)."""
        assert RAFDB_TO_BINARY[5] == 1

    def test_anger_maps_to_upset(self):
        """Original label 6 (Anger) -> 1 (upset)."""
        assert RAFDB_TO_BINARY[6] == 1

    def test_neutral_maps_to_neutral(self):
        """Original label 7 (Neutral) -> 2 (neutral)."""
        assert RAFDB_TO_BINARY[7] == 2

    def test_surprise_is_not_in_map(self):
        """Original label 1 (Surprise) must not appear in RAFDB_TO_BINARY."""
        assert 1 not in RAFDB_TO_BINARY

    def test_all_values_are_valid_class_indices(self):
        """Every mapped value must be a valid index into CLASS_NAMES."""
        for orig, new in RAFDB_TO_BINARY.items():
            assert 0 <= new < len(CLASS_NAMES), (
                f"Label {orig} maps to {new}, which is out of range for CLASS_NAMES."
            )


class TestExcludedLabels:
    def test_surprise_is_excluded(self):
        assert 1 in EXCLUDED_LABELS

    def test_excluded_labels_is_a_set(self):
        assert isinstance(EXCLUDED_LABELS, set)


class TestMapLabel:
    @pytest.mark.parametrize(
        "original, expected",
        [
            (4, 0),   # Happiness -> happy
            (2, 1),   # Fear      -> upset
            (3, 1),   # Disgust   -> upset
            (5, 1),   # Sadness   -> upset
            (6, 1),   # Anger     -> upset
            (7, 2),   # Neutral   -> neutral
        ],
    )
    def test_valid_labels_map_correctly(self, original: int, expected: int):
        assert map_label(original) == expected

    def test_surprise_returns_none(self):
        """Label 1 (Surprise) is excluded and must return None."""
        assert map_label(1) is None

    def test_all_seven_original_labels(self):
        """Exhaustively check all 7 original RAF-DB labels."""
        result = {lbl: map_label(lbl) for lbl in range(1, 8)}
        assert result[1] is None          # Surprise excluded
        assert result[2] == 1             # Fear
        assert result[3] == 1             # Disgust
        assert result[4] == 0             # Happiness
        assert result[5] == 1             # Sadness
        assert result[6] == 1             # Anger
        assert result[7] == 2             # Neutral
