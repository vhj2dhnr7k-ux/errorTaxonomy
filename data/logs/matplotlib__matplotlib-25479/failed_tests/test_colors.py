# Auto-extracted failed tests
import pytest

def test_register_cmap():
    new_cm = mpl.colormaps['viridis']
    target = 'viridis2'
    with pytest.warns(mpl.MatplotlibDeprecationWarning, match='matplotlib\\.colormaps\\.register\\(name\\)'):
        cm.register_cmap(target, new_cm)
    assert mpl.colormaps[target] == new_cm
    with pytest.raises(ValueError, match='Arguments must include a name or a Colormap'):
        with pytest.warns(mpl.MatplotlibDeprecationWarning, match='matplotlib\\.colormaps\\.register\\(name\\)'):
            cm.register_cmap()
    with pytest.warns(mpl.MatplotlibDeprecationWarning, match='matplotlib\\.colormaps\\.unregister\\(name\\)'):
        cm.unregister_cmap(target)
    with pytest.raises(ValueError, match=f'{target!r} is not a valid value for name;'):
        with pytest.warns(mpl.MatplotlibDeprecationWarning, match='matplotlib\\.colormaps\\[name\\]'):
            cm.get_cmap(target)
    with pytest.warns(mpl.MatplotlibDeprecationWarning, match='matplotlib\\.colormaps\\.unregister\\(name\\)'):
        cm.unregister_cmap(target)
    with pytest.raises(TypeError, match="'cmap' must be"):
        with pytest.warns(mpl.MatplotlibDeprecationWarning, match='matplotlib\\.colormaps\\.register\\(name\\)'):
            cm.register_cmap('nome', cmap='not a cmap')

def test_colormap_equals():
    cmap = mpl.colormaps['plasma']
    cm_copy = cmap.copy()
    assert cm_copy is not cmap
    assert cm_copy == cmap
    cm_copy.set_bad('y')
    assert cm_copy != cmap
    cm_copy._lut = cm_copy._lut[:10, :]
    assert cm_copy != cmap
    cm_copy = cmap.copy()
    cm_copy.name = 'Test'
    assert cm_copy != cmap
    cm_copy = cmap.copy()
    cm_copy.colorbar_extend = not cmap.colorbar_extend
    assert cm_copy != cmap

