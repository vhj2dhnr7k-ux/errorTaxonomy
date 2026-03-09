# Auto-extracted failed tests
import pytest

@pytest.mark.sphinx('html', testroot='ext-inheritance_diagram', confoverrides={'graphviz_output_format': 'svg'})
@pytest.mark.usefixtures('if_graphviz_found')
def test_inheritance_diagram_svg_html(app, status, warning):
    app.builder.build_all()
    content = (app.outdir / 'index.html').read_text(encoding='utf8')
    pattern = '<figure class="align-default" id="id1">\n<div class="graphviz"><object data="_images/inheritance-\\w+.svg" type="image/svg\\+xml" class="inheritance graphviz">\n<p class="warning">Inheritance diagram of test.Foo</p></object></div>\n<figcaption>\n<p><span class="caption-text">Test Foo!</span><a class="headerlink" href="#id1" title="Permalink to this image">¶</a></p>\n</figcaption>\n</figure>\n'
    assert re.search(pattern, content, re.M)

