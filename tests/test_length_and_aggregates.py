"""
Regression tests for Length/Count, single-argument and variadic numeric
aggregates (Max/Min/Average/Mean/Median), Product, and element-wise array
arithmetic constructs (GitHub issue #34).

Note: Only Length/Count accept plain Python lists in addition to ["Array", ...]
and strings; numeric aggregates follow the solver's ["Array", ...] convention.
"""

from decimal import Decimal
import os
import sys

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "../src/"))

from mathjson_solver import MathJSONException, create_solver, data  # noqa: E402


A_1_TO_4 = ["Array", 1, 2, 3, 4]
T_6 = ["Array", 10, 20, 30, 40, 50, 60]


# ---------------------------------------------------------------------------
# Group 1: Length / Count on computed arrays, strings, plain lists, and data()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parameters, expression, expected",
    [
        ({}, ["Length", ["Range", 5]], 5),
        (
            {},
            [
                "Length",
                ["Filter", ["Array", 1, 2, 3, 4, 5], ["Function", ["Greater", "_", 1]]],
            ],
            4,
        ),
        ({}, ["Length", ["Rest", ["Array", 1, 2, 3, 4, 5]]], 4),
        ({}, ["Count", ["Sort", ["List", 3, 1, 2]]], 3),
        ({}, ["Length", ["Characters", "héllo"]], 5),
        ({"t": T_6}, ["Length", ["Slice", "t", 1, 5]], 4),
        ({"name": "hello"}, ["Length", "name"], 5),
        ({"name": ""}, ["Length", "name"], 0),
        ({}, ["Length", {"str": "hello"}], 5),
        ({"name": data("salary"), "salary": 1000}, ["Length", "name"], 6),
        ({"a": [1, 2, 3]}, ["Length", "a"], 3),
        ({"a": data([])}, ["Length", "a"], 0),
        ({"a": data(["Array", 1, 2])}, ["Length", "a"], 2),
        # Wrapped expression-like list is plain data (not re-evaluated)
        ({"a": data(["Add", 1, 2])}, ["Length", "a"], 3),
    ],
)
def test_length_and_count_computed_and_values(parameters, expression, expected):
    solver = create_solver(parameters)
    assert solver(expression) == expected


@pytest.mark.parametrize(
    "parameters, expression",
    [
        ({}, ["Length", 123]),
        ({}, ["Length", None]),
        ({}, ["Length", True]),
        ({}, ["Length", ["Greater", 5, 3]]),
        ({}, ["Length"]),
        ({}, ["Count", 42]),
    ],
)
def test_length_and_count_invalid_arguments_raise(parameters, expression):
    solver = create_solver(parameters)
    with pytest.raises(MathJSONException):
        solver(expression)


# ---------------------------------------------------------------------------
# Group 2: Single-argument Max/Min/Average/Mean/Median on computed arrays &
# scalar expressions, empty/non-numeric inputs, and data() safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parameters, expression, expected",
    [
        ({"a": A_1_TO_4}, ["Average", ["MultiplyByScalar", "a", 2]], 5.0),
        ({"a": A_1_TO_4}, ["Median", ["MultiplyByScalar", "a", 10]], 25.0),
        (
            {"a": A_1_TO_4},
            ["Mean", ["Map", "a", ["Function", ["Multiply", "_", 2]]]],
            5.0,
        ),
        (
            {"a": A_1_TO_4},
            ["Mean", ["Filter", "a", ["Function", ["Greater", "_", 1]]]],
            3.0,
        ),
        ({}, ["Mean", ["Sort", ["List", 1, 2, 3]]], 2.0),
        ({}, ["Max", ["Sort", ["List", 1, 2, 3]]], 3),
        ({"a": A_1_TO_4}, ["Max", ["CumulativeSum", "a"]], 10),
        ({"a": A_1_TO_4}, ["Min", ["CumulativeSum", "a"]], 1),
        ({}, ["Max", ["Divide", 10, 2]], 5.0),
        ({}, ["Max", ["Add", 1, 2]], 3.0),
        ({}, ["Min", ["Divide", 10, 2]], 5.0),
        ({}, ["Average", ["Add", 1, 2]], 3.0),
        ({}, ["Median", ["Add", 1, 2]], 3.0),
        ({}, ["Average", 5], 5.0),
        ({}, ["Median", "10"], 10.0),
    ],
)
def test_aggregates_computed_arrays_and_scalars(parameters, expression, expected):
    solver = create_solver(parameters)
    assert solver(expression) == expected


def test_aggregates_preserve_int_type():
    solver = create_solver({})
    res_max = solver(["Max", ["Sort", ["List", 1, 2, 3]]])
    assert res_max == 3 and type(res_max) is int

    res_median = solver(["Median", ["Array", 1, 2, 3]])
    assert res_median == 2 and type(res_median) is int

    res_product = solver(["Product", ["Array", 5, 7, 11]])
    assert res_product == 385 and type(res_product) is int


@pytest.mark.parametrize(
    "parameters, expression",
    [
        ({}, ["Average", ["Array"]]),
        ({}, ["Average", ["Array", "a", None]]),
        ({"x": data("salary"), "salary": 99999}, ["Average", "x"]),
        ({"a": data(["Array", "salary"]), "salary": 99999}, ["Average", "a"]),
        ({"x": data(["Add", 1, 2])}, ["Average", "x"]),
        ({"x": data("Pi")}, ["Average", "x"]),
    ],
)
def test_average_empty_non_numeric_and_data_returns_none(parameters, expression):
    solver = create_solver(parameters)
    assert solver(expression) is None


@pytest.mark.parametrize(
    "parameters, expression",
    [
        ({}, ["Max", ["Array"]]),
        ({}, ["Min", ["Array"]]),
        ({}, ["Median", ["Array"]]),
        ({}, ["Max", ["Array", "a", None]]),
        ({}, ["Min", ["Array", "a", None]]),
        ({}, ["Median", ["Array", "a", None]]),
        ({"x": data("salary"), "salary": 99999}, ["Max", "x"]),
        ({"x": data("salary"), "salary": 99999}, ["Min", "x"]),
        ({"x": data("salary"), "salary": 99999}, ["Median", "x"]),
        ({"a": data(["Array", "salary"]), "salary": 99999}, ["Max", "a"]),
        ({"x": data(["Add", 1, 2])}, ["Max", "x"]),
        ({"x": data("Pi")}, ["Max", "x"]),
    ],
)
def test_max_min_median_empty_non_numeric_and_data_raise(parameters, expression):
    solver = create_solver(parameters)
    with pytest.raises(MathJSONException):
        solver(expression)


# ---------------------------------------------------------------------------
# Group 3: Single-pass evaluation (prevents 2^depth exponential blow-up)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op", ["Max", "Min", "Average", "Median"])
def test_nested_aggregates_single_evaluation_no_blowup(op):
    expr = 42
    for _ in range(22):
        expr = [op, ["Array", expr]]
    solver = create_solver({})
    assert solver(expr) == 42


# ---------------------------------------------------------------------------
# Group 4: Numeric string coercion, Decimal/bool compatibility, and rejection
# of invalid operands in Product and array arithmetic helpers
# ---------------------------------------------------------------------------


def test_aggregates_numeric_strings_order_and_values():
    solver = create_solver({"a": ["Array", "10", "9", "100"]})
    assert solver(["Max", "a"]) == 100
    assert solver(["Min", "a"]) == 9
    assert solver(["Median", "a"]) == 10
    assert solver(["Average", "a"]) == pytest.approx(39.666666666666664)


@pytest.mark.parametrize(
    "parameters, expression, expected",
    [
        # Whitespace & scientific notation numeric strings
        ({}, ["Max", ["Array", " 10 ", "1e2", "-3.5"]], 100.0),
        ({}, ["Product", ["Array", " 2 ", "1e2"]], 200.0),
        # Decimal compatibility
        ({"d": Decimal("1.5")}, ["Average", ["Array", "d", "2.5"]], 2.0),
        ({"d": Decimal("1.5")}, ["Product", ["Array", 2, "d"]], 3.0),
        (
            {"d": Decimal("1.5")},
            ["MultiplyByScalar", ["Array", "d"], 2],
            ["Array", 3.0],
        ),
        # Boolean mask compatibility
        ({}, ["MultiplyByScalar", ["Array", True, False], 5], ["Array", 5, 0]),
        ({}, ["Product", ["Array", 3, True]], 3),
        # Variadic Max/Min numeric strings & non-numeric filtering
        ({}, ["Max", "10", "9", "100"], 100),
        ({}, ["Min", "10", "9", "100"], 9),
        ({}, ["Max", 10, "three", "20"], 20),
        ({}, ["Min", 10, None, "5"], 5),
        # Product and all 8 array arithmetic constructs with numeric strings
        ({}, ["Product", ["Array", 3, "2"]], 6),
        ({}, ["Product", ["Array", "2", "3"]], 6),
        ({}, ["Product", ["Array"]], 1),
        ({}, ["MultiplyByScalar", ["Array", "3", "4"], 2], ["Array", 6, 8]),
        ({}, ["MultiplyByScalar", ["Array", 3, 4], "2"], ["Array", 6, 8]),
        ({}, ["MultiplyByArray", ["Array", "3", 4], ["Array", 2, "5"]], ["Array", 6, 20]),
        ({}, ["AddScalar", ["Array", "3", "4"], "2"], ["Array", 5, 6]),
        ({}, ["SubtractScalar", ["Array", "5", "4"], "1"], ["Array", 4, 3]),
        ({}, ["AddArray", ["Array", "1", "2"], ["Array", "3", "4"]], ["Array", 4, 6]),
        ({}, ["SubtractArray", ["Array", "5", "4"], ["Array", "1", "2"]], ["Array", 4, 2]),
        ({}, ["CumulativeSum", ["Array", "1", "2"]], ["Array", 1, 3]),
        ({}, ["CumulativeSum", ["Array", "1"]], ["Array", 1]),
        ({}, ["CumulativeSum", ["Array"]], ["Array"]),
        ({}, ["CumulativeProduct", ["Array", 2, "3"]], ["Array", 2, 6]),
        ({}, ["CumulativeProduct", ["Array", "2"]], ["Array", 2]),
        ({}, ["CumulativeProduct", ["Array"]], ["Array"]),
    ],
)
def test_numeric_string_coercion_and_array_arithmetic(parameters, expression, expected):
    solver = create_solver(parameters)
    assert solver(expression) == expected


@pytest.mark.parametrize(
    "parameters, expression",
    [
        ({}, ["Max", "a", "b"]),
        ({}, ["Min", "a", "b"]),
        ({}, ["Product", ["Array", 3, "abc"]]),
        ({}, ["Product", ["Array", 3, None]]),
        ({"empty_list": data([])}, ["Product", "empty_list"]),
        ({}, ["MultiplyByScalar", ["Array", "abc"], 2]),
        ({}, ["MultiplyByScalar", ["Array"], "abc"]),
        ({"empty_list": data([])}, ["MultiplyByScalar", "empty_list", 2]),
        ({}, ["MultiplyByArray", ["Array", "abc"], ["Array", 2]]),
        ({"empty_list": data([])}, ["MultiplyByArray", "empty_list", ["Array"]]),
        ({}, ["AddScalar", ["Array", "a"], "b"]),
        ({}, ["AddScalar", ["Array"], "abc"]),
        ({"empty_list": data([])}, ["AddScalar", "empty_list", 1]),
        ({}, ["SubtractScalar", ["Array", "a"], 1]),
        ({"empty_list": data([])}, ["SubtractScalar", "empty_list", 1]),
        ({}, ["AddArray", ["Array", "a"], ["Array", "b"]]),
        ({"empty_list": data([])}, ["AddArray", "empty_list", ["Array"]]),
        ({}, ["SubtractArray", ["Array", "a"], ["Array", "b"]]),
        ({"empty_list": data([])}, ["SubtractArray", "empty_list", ["Array"]]),
        ({}, ["CumulativeSum", ["Array", "a", "b"]]),
        ({"empty_list": data([])}, ["CumulativeSum", "empty_list"]),
        ({}, ["CumulativeProduct", ["Array", 2, "abc"]]),
        ({"empty_list": data([])}, ["CumulativeProduct", "empty_list"]),
    ],
)
def test_invalid_operands_raise_in_product_and_array_arithmetic(parameters, expression):
    solver = create_solver(parameters)
    with pytest.raises(MathJSONException):
        solver(expression)
