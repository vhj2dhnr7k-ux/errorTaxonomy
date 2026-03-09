# Auto-extracted failed tests
import pytest

@pytest.mark.sphinx('linkcheck', testroot='linkcheck', freshenv=True, confoverrides={'linkcheck_anchors_ignore': ['^!', '^top$'], 'linkcheck_ignore': ['https://localhost:7777/doesnotexist', 'http://www.sphinx-doc.org/en/1.7/intro.html#', 'https://www.google.com/image.png', 'https://www.google.com/image2.png']})
def test_anchors_ignored(app, status, warning):
    app.builder.build_all()
    assert (app.outdir / 'output.txt').exists()
    content = (app.outdir / 'output.txt').read_text()
    assert not content

