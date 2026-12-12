"""Regression tests for the Python shape search match limit."""

import inspect

import pytest

import vision_metrology as vm


def test_omitted_match_limit_defaults_to_one():
    assert vm.ShapeSearchConfig().max_matches == 1
    assert inspect.signature(vm.ShapeSearchConfig).parameters["max_matches"].default == 1


@pytest.mark.parametrize("limit", [None, 1, 3])
def test_match_limit_is_preserved(limit):
    assert vm.ShapeSearchConfig(max_matches=limit).max_matches == limit
    cfg = vm.ShapeSearchConfig()
    cfg.max_matches = limit
    assert cfg.max_matches == limit


def test_zero_match_limit_is_rejected():
    with pytest.raises(ValueError, match="zero"):
        vm.ShapeSearchConfig(max_matches=0)

    cfg = vm.ShapeSearchConfig()
    with pytest.raises(ValueError, match="zero"):
        cfg.max_matches = 0
    assert cfg.max_matches == 1
