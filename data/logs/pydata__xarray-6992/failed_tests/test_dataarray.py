# Auto-extracted failed tests
import pytest

class TestDataArray:

    def test_reset_index(self) -> None:
        indexes = [self.mindex.get_level_values(n) for n in self.mindex.names]
        coords = {idx.name: ('x', idx) for idx in indexes}
        coords['x'] = ('x', self.mindex.values)
        expected = DataArray(self.mda.values, coords=coords, dims='x')
        obj = self.mda.reset_index('x')
        assert_identical(obj, expected, check_default_indexes=False)
        assert len(obj.xindexes) == 0
        obj = self.mda.reset_index(self.mindex.names)
        assert_identical(obj, expected, check_default_indexes=False)
        assert len(obj.xindexes) == 0
        obj = self.mda.reset_index(['x', 'level_1'])
        assert_identical(obj, expected, check_default_indexes=False)
        assert list(obj.xindexes) == ['level_2']
        expected = DataArray(self.mda.values, coords=coords, dims='x')
        obj = self.mda.reset_index(['level_1'])
        assert_identical(obj, expected, check_default_indexes=False)
        assert list(obj.xindexes) == ['level_2']
        assert type(obj.xindexes['level_2']) is PandasIndex
        coords = {k: v for k, v in coords.items() if k != 'x'}
        expected = DataArray(self.mda.values, coords=coords, dims='x')
        obj = self.mda.reset_index('x', drop=True)
        assert_identical(obj, expected, check_default_indexes=False)
        array = self.mda.copy()
        array = array.reset_index(['x'], drop=True)
        assert_identical(array, expected, check_default_indexes=False)
        array = DataArray([1, 2], coords={'x': ['a', 'b']}, dims='x')
        obj = array.reset_index('x')
        assert_identical(obj, array, check_default_indexes=False)
        assert len(obj.xindexes) == 0

