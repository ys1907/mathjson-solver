"""
Element-wise array/vector arithmetic helpers, backing the
MultiplyByScalar/AddArray/CumulativeSum/... family of constructs.
"""

import numbers

from ._common import coerce_numeric


def _MultiplyByScalar(l: list[numbers.Real], a: numbers.Real) -> list[numbers.Real]:
    scalar = coerce_numeric(a)
    return [coerce_numeric(x) * scalar for x in l]


def _MultiplyByArray(
    l1: list[numbers.Real], l2: list[numbers.Real]
) -> list[numbers.Real]:
    return [coerce_numeric(a) * coerce_numeric(b) for a, b in zip(l1, l2)]


def _AddScalar(l: list[numbers.Real], a: numbers.Real) -> list[numbers.Real]:
    scalar = coerce_numeric(a)
    return [coerce_numeric(x) + scalar for x in l]


def _SubtractScalar(l: list[numbers.Real], a: numbers.Real) -> list[numbers.Real]:
    scalar = coerce_numeric(a)
    return [coerce_numeric(x) - scalar for x in l]


def _AddArray(l1: list[numbers.Real], l2: list[numbers.Real]) -> list[numbers.Real]:
    return [coerce_numeric(a) + coerce_numeric(b) for a, b in zip(l1, l2)]


def _SubtractArray(
    l1: list[numbers.Real], l2: list[numbers.Real]
) -> list[numbers.Real]:
    return [coerce_numeric(a) - coerce_numeric(b) for a, b in zip(l1, l2)]


def _CumulativeProduct(l: list[numbers.Real]) -> list[numbers.Real]:
    res = []
    acc = 1
    for i, x in enumerate(l):
        val = coerce_numeric(x)
        acc = val if i == 0 else acc * val
        res.append(acc)
    return res


def _CumulativeSum(l: list[numbers.Real]) -> list[numbers.Real]:
    res = []
    acc = 0
    for i, x in enumerate(l):
        val = coerce_numeric(x)
        acc = val if i == 0 else acc + val
        res.append(acc)
    return res
