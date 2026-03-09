# Auto-extracted failed tests
import pytest

@pytest.mark.sphinx('html', testroot='ext-autodoc')
def test_autoclass_content_and_docstring_signature_init(app):
    app.config.autoclass_content = 'init'
    options = {'members': None, 'undoc-members': None}
    actual = do_autodoc(app, 'module', 'target.docstring_signature', options)
    assert list(actual) == ['', '.. py:module:: target.docstring_signature', '', '', '.. py:class:: A(foo, bar)', '   :module: target.docstring_signature', '', '', '.. py:class:: B(foo, bar, baz)', '   :module: target.docstring_signature', '', '', '.. py:class:: C(foo, bar, baz)', '   :module: target.docstring_signature', '', '', '.. py:class:: D(foo, bar, baz)', '   :module: target.docstring_signature', '']

@pytest.mark.sphinx('html', testroot='ext-autodoc')
def test_autoclass_content_and_docstring_signature_both(app):
    app.config.autoclass_content = 'both'
    options = {'members': None, 'undoc-members': None}
    actual = do_autodoc(app, 'module', 'target.docstring_signature', options)
    assert list(actual) == ['', '.. py:module:: target.docstring_signature', '', '', '.. py:class:: A(foo, bar)', '   :module: target.docstring_signature', '', '', '.. py:class:: B(foo, bar)', '   :module: target.docstring_signature', '', '   B(foo, bar, baz)', '', '', '.. py:class:: C(foo, bar)', '   :module: target.docstring_signature', '', '   C(foo, bar, baz)', '', '', '.. py:class:: D(foo, bar, baz)', '   :module: target.docstring_signature', '']

