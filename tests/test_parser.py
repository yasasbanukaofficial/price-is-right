"""Row-level unit and schema tests for ``schema.py`` and ``parser.py``."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from pydantic import ValidationError

from price_prediction.parser import REMOVALS, get_weight, scrub, simplify
from price_prediction.schema import Item


class TestItemSchema:
    """Schema validation tests for the ``Item`` Pydantic model."""

    def test_valid_item_construction_and_repr(self) -> None:
        # Arrange / Act
        item = Item(title="USB-C Hub", price=34.5, category="Electronics", weight=0.4)

        # Assert
        assert item.title == "USB-C Hub"
        assert item.price == 34.5
        assert item.category == "Electronics"
        assert item.weight == 0.4
        assert item.full is None
        assert repr(item) == "<USB-C Hub = $34.50>"

    def test_invalid_price_type_raises_validation_error(self) -> None:
        # Arrange / Act / Assert
        with pytest.raises(ValidationError):
            Item(title="Broken Item", price="not-a-number", category="Electronics")  # type: ignore[arg-type]


class TestSimplify:
    """Unit tests for ``simplify``."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (["Hello", "world\n", "test"], "Hello world test"),
            ("Line1\r\nLine2\tw/ extra   spaces", "Line1 Line2 extra spaces"),
            ("   spaced   ", "spaced"),
        ],
    )
    def test_flattens_and_normalizes_whitespace(self, raw: Any, expected: str) -> None:
        # Act
        result = simplify(raw)

        # Assert
        assert result == expected

    def test_truncates_to_limit(self) -> None:
        # Arrange
        raw = "a" * 50

        # Act
        result = simplify(raw, limit=10)

        # Assert
        assert len(result) == 10
        assert result == "a" * 10


class TestGetWeight:
    """Unit tests for weight parsing and unit conversions."""

    @pytest.mark.parametrize(
        ("details", "expected"),
        [
            ({"Item Weight": "2 lb"}, 2.0),
            ({"Item Weight": "1.5 pounds"}, 1.5),
            ({"Item Weight": "16 oz"}, 1.0),
            ({"Item Weight": "8 ounces"}, 0.5),
            ({"Item Weight": "1 kg"}, pytest.approx(2.20462)),
            ({"Item Weight": "2 kilograms"}, pytest.approx(4.40924)),
            ({"Item Weight": "453.592 g"}, pytest.approx(1.0)),
            ({"Item Weight": "1,000 grams"}, pytest.approx(1000 / 453.592)),
            ({}, 0.0),
            ({"Item Weight": None}, 0.0),
            ({"Item Weight": ""}, 0.0),
            ({"Item Weight": "heavy"}, 0.0),
            ({"Item Weight": "abc oz"}, 0.0),
            ({"Item Weight": "5 tons"}, 0.0),
            ({"Item Weight": 42}, 0.0),
        ],
    )
    def test_weight_conversion_and_edge_cases(
        self, details: dict[str, Any], expected: float
    ) -> None:
        # Act
        result = get_weight(details)

        # Assert
        assert result == expected


class TestScrub:
    """Unit tests for ``scrub`` ensuring purity and noise removal."""

    def test_does_not_mutate_details_and_strips_removals(
        self, sample_raw_datapoint: dict[str, Any]
    ) -> None:
        # Arrange
        details = sample_raw_datapoint["details"]
        for key in REMOVALS:
            details.setdefault(key, f"VAL-{key}")
        original = copy.deepcopy(details)

        # Act
        text = scrub(
            title=sample_raw_datapoint["title"],
            description=sample_raw_datapoint["description"],
            features=sample_raw_datapoint["features"],
            average_rating=sample_raw_datapoint["average_rating"],
            details=details,
        )

        # Assert: caller dict is untouched
        assert details == original
        # Assert: removed metadata keys are not emitted in scrubbed text
        for key in REMOVALS:
            assert key not in text
        # Assert: useful metadata remains
        assert "Anker" in text
        assert "Average rating: 4.6" in text

    def test_strips_markdown_skus_and_preserves_specs(self) -> None:
        text = scrub(
            title="4K OLED Monitor 1080p 5G WiFi Model B08N5WRWNW / A2338BC",
            description="See [specs](https://example.com) and ![img](https://example.com/a.png)",
            features="Model A123456 / B567890",
            average_rating=None,
            details={},
        )
        assert "example.com" not in text
        assert "B08N5WRWNW" not in text
        assert "A2338BC" not in text
        assert "/ /" not in text
        # Meaningful short specs must remain intact for pricing signal.
        assert "4K" in text
        assert "1080p" in text
        assert "5G" in text


class TestItemParse:
    """Unit and regression tests for ``Item.parse``."""

    def test_valid_record_defaults_category_to_electronics(
        self, sample_raw_datapoint: dict[str, Any]
    ) -> None:
        # Regression test: default category must be "Electronics", not "Movies_and_TV".
        item = Item.parse(sample_raw_datapoint)

        assert item is not None
        assert item.category == "Electronics"
        assert item.price == pytest.approx(29.99)
        assert item.weight == pytest.approx(0.5)
        assert item.title == sample_raw_datapoint["title"]
        assert item.full is not None

    @pytest.mark.parametrize(
        "bad_price",
        [None, "None", "—", "from 19.95", "", -1, -0.01, 10000, 5000.01],
    )
    def test_rejects_missing_non_numeric_and_out_of_bounds_prices(
        self, sample_raw_datapoint: dict[str, Any], bad_price: Any
    ) -> None:
        record = copy.deepcopy(sample_raw_datapoint)
        record["price"] = bad_price

        assert Item.parse(record) is None

    def test_rejects_missing_price_key(
        self, sample_raw_datapoint: dict[str, Any]
    ) -> None:
        record = copy.deepcopy(sample_raw_datapoint)
        record.pop("price")

        assert Item.parse(record) is None

    def test_rejects_short_text_below_min_chars(
        self, sample_raw_datapoint: dict[str, Any]
    ) -> None:
        record = copy.deepcopy(sample_raw_datapoint)
        record["description"] = "Too short."
        record["features"] = []
        record["details"] = {}

        assert Item.parse(record, min_chars=600) is None

    def test_accepts_json_string_details_and_ignores_malformed_json(
        self, sample_raw_datapoint: dict[str, Any]
    ) -> None:
        valid_record = copy.deepcopy(sample_raw_datapoint)
        valid_record["details"] = json.dumps(valid_record["details"])

        bad_json_record = copy.deepcopy(sample_raw_datapoint)
        bad_json_record["details"] = "{not valid json"

        valid_item = Item.parse(valid_record)
        bad_json_item = Item.parse(bad_json_record)

        assert valid_item is not None
        assert valid_item.weight == pytest.approx(0.5)
        assert bad_json_item is not None
        assert bad_json_item.weight == 0.0

    @pytest.mark.parametrize("raw_details", ["[]", "123", "null", '"hello"'])
    def test_handles_non_dict_json_details_safely(
        self, sample_raw_datapoint: dict[str, Any], raw_details: str
    ) -> None:
        record = copy.deepcopy(sample_raw_datapoint)
        record["details"] = raw_details

        item = Item.parse(record)

        assert item is not None
        assert item.weight == 0.0
