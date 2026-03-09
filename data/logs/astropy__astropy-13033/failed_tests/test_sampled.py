# Auto-extracted failed tests
import pytest

def test_required_columns():
    ts = TimeSeries(time=INPUT_TIME, data=[[10, 2, 3], [4, 5, 6]], names=['a', 'b'])
    ts.copy()
    with pytest.raises(ValueError) as exc:
        ts.copy().add_column(Column([3, 4, 5], name='c'), index=0)
    assert exc.value.args[0] == "TimeSeries object is invalid - expected 'time' as the first column but found 'c'"
    with pytest.raises(ValueError) as exc:
        ts.copy().add_columns([Column([3, 4, 5], name='d'), Column([3, 4, 5], name='e')], indexes=[0, 1])
    assert exc.value.args[0] == "TimeSeries object is invalid - expected 'time' as the first column but found 'd'"
    with pytest.raises(ValueError) as exc:
        ts.copy().keep_columns(['a', 'b'])
    assert exc.value.args[0] == "TimeSeries object is invalid - expected 'time' as the first column but found 'a'"
    with pytest.raises(ValueError) as exc:
        ts.copy().remove_column('time')
    assert exc.value.args[0] == "TimeSeries object is invalid - expected 'time' as the first column but found 'a'"
    with pytest.raises(ValueError) as exc:
        ts.copy().remove_columns(['time', 'a'])
    assert exc.value.args[0] == "TimeSeries object is invalid - expected 'time' as the first column but found 'b'"
    with pytest.raises(ValueError) as exc:
        ts.copy().rename_column('time', 'banana')
    assert exc.value.args[0] == "TimeSeries object is invalid - expected 'time' as the first column but found 'banana'"

