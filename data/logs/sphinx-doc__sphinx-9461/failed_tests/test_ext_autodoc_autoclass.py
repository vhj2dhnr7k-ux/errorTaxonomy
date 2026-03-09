# Auto-extracted failed tests
import pytest

@pytest.mark.sphinx('html', testroot='ext-autodoc')
def test_properties(app):
    options = {'members': None}
    actual = do_autodoc(app, 'class', 'target.properties.Foo', options)
    assert list(actual) == ['', '.. py:class:: Foo()', '   :module: target.properties', '', '   docstring', '', '', '   .. py:property:: Foo.prop', '      :module: target.properties', '      :type: int', '', '      docstring', '']

