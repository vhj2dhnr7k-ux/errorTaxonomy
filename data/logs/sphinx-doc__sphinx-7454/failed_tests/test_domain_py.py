# Auto-extracted failed tests
import pytest

def test_parse_annotation():
    doctree = _parse_annotation('int')
    assert_node(doctree, ([pending_xref, 'int'],))
    doctree = _parse_annotation('List[int]')
    assert_node(doctree, ([pending_xref, 'List'], [desc_sig_punctuation, '['], [pending_xref, 'int'], [desc_sig_punctuation, ']']))
    doctree = _parse_annotation('Tuple[int, int]')
    assert_node(doctree, ([pending_xref, 'Tuple'], [desc_sig_punctuation, '['], [pending_xref, 'int'], [desc_sig_punctuation, ', '], [pending_xref, 'int'], [desc_sig_punctuation, ']']))
    doctree = _parse_annotation('Callable[[int, int], int]')
    assert_node(doctree, ([pending_xref, 'Callable'], [desc_sig_punctuation, '['], [desc_sig_punctuation, '['], [pending_xref, 'int'], [desc_sig_punctuation, ', '], [pending_xref, 'int'], [desc_sig_punctuation, ']'], [desc_sig_punctuation, ', '], [pending_xref, 'int'], [desc_sig_punctuation, ']']))

