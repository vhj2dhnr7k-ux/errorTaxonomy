# Auto-extracted failed tests
import pytest

class TestDataset:

    def test_reset_index(self) -> None:
        ds = create_test_multiindex()
        mindex = ds['x'].to_index()
        indexes = [mindex.get_level_values(n) for n in mindex.names]
        coords = {idx.name: ('x', idx) for idx in indexes}
        coords['x'] = ('x', mindex.values)
        expected = Dataset({}, coords=coords)
        obj = ds.reset_index('x')
        assert_identical(obj, expected, check_default_indexes=False)
        assert len(obj.xindexes) == 0
        ds = Dataset(coords={'y': ('x', [1, 2, 3])})
        with pytest.raises(ValueError, match='.*not coordinates with an index'):
            ds.reset_index('y')

