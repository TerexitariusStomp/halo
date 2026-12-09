import pytest

from lessmore.general_capability_eval import number_matches, numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The result of 238 * 47 is 11186.", [238.0, 47.0, 11186.0]),
        ("The result is 1157.625.", [1157.625]),
        ("The square root of 1521 is 39", [1521.0, 39.0]),
        ("The answer is 1989.", [1989.0]),
        ("temperature is -5 degrees.", [-5.0]),
        ("1e3 and 1e-3", [1000.0, 0.001]),
        ("x^2 - 5 x + 6 = 0", [2.0, 5.0, 6.0, 0.0]),
        ("Version 1.2.3 is here", []),
        ("v1.2 and 42", [42.0]),
        ("foo_42", []),
        ("11186_foo", []),
        ("e.g. 42", [42.0]),
        ("3.14", [3.14]),
        ("No digits here", []),
    ],
)
def test_numbers_tolerates_sentence_punctuation_and_skips_versions(text, expected):
    assert numbers(text) == expected


@pytest.mark.parametrize(
    ("text", "expected_value", "expected"),
    [
        ("The result of 238 * 47 is 11186.", 11186, True),
        ("The result is 1157.625.", 11186, False),
        ("The result is 11186", 11186, True),
        ("The result is 11187.", 11186, False),
        ("Version 1.2.3", 11186, False),
    ],
)
def test_number_matches_accepts_prose_around_the_number(text, expected_value, expected):
    assert number_matches(text, expected_value) is expected


def test_number_matches_decimal_with_trailing_period():
    assert number_matches("The result is 1157.625.", 1157.625)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
