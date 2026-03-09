# Auto-extracted failed tests
import pytest

@pytest.mark.sphinx('latex', testroot='reST-code-role')
def test_latex_code_role(app):
    app.build()
    content = (app.outdir / 'python.tex').read_text()
    common_content = '\\PYG{k}{def} \\PYG{n+nf}{foo}\\PYG{p}{(}\\PYG{l+m+mi}{1} \\PYG{o}{+} \\PYG{l+m+mi}{2} \\PYG{o}{+} \\PYG{k+kc}{None} \\PYG{o}{+} \\PYG{l+s+s2}{\\PYGZdq{}}\\PYG{l+s+s2}{abc}\\PYG{l+s+s2}{\\PYGZdq{}}\\PYG{p}{)}\\PYG{p}{:} \\PYG{k}{pass}'
    assert 'Inline \\sphinxcode{\\sphinxupquote{' + '\n' + common_content + '\n}} code block' in content
    assert '\\begin{sphinxVerbatim}[commandchars=\\\\\\{\\}]' + '\n' + common_content + '\n' + '\\end{sphinxVerbatim}' in content

