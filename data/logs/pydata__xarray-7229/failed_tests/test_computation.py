# Auto-extracted failed tests
import pytest

def test_where_attrs() -> None:
    cond = xr.DataArray([True, False], dims='x', attrs={'attr': 'cond'})
    x = xr.DataArray([1, 1], dims='x', attrs={'attr': 'x'})
    y = xr.DataArray([0, 0], dims='x', attrs={'attr': 'y'})
    actual = xr.where(cond, x, y, keep_attrs=True)
    expected = xr.DataArray([1, 0], dims='x', attrs={'attr': 'x'})
    assert_identical(expected, actual)
    actual = xr.where(cond, 1, 0, keep_attrs=True)
    assert actual.attrs == {}

