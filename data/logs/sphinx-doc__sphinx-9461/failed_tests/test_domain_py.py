# Auto-extracted failed tests
import pytest

def test_pyproperty(app):
    text = '.. py:class:: Class\n\n   .. py:property:: prop\n      :abstractmethod:\n      :type: str\n'
    domain = app.env.get_domain('py')
    doctree = restructuredtext.parse(app, text)
    assert_node(doctree, (addnodes.index, [desc, ([desc_signature, ([desc_annotation, 'class '], [desc_name, 'Class'])], [desc_content, (addnodes.index, desc)])]))
    assert_node(doctree[1][1][0], addnodes.index, entries=[('single', 'prop (Class property)', 'Class.prop', '', None)])
    assert_node(doctree[1][1][1], ([desc_signature, ([desc_annotation, 'abstract property '], [desc_name, 'prop'], [desc_annotation, ': str'])], [desc_content, ()]))
    assert 'Class.prop' in domain.objects
    assert domain.objects['Class.prop'] == ('index', 'Class.prop', 'property', False)

