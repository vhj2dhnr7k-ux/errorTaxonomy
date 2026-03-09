# Auto-extracted failed tests
import pytest

class GoogleDocstringTest(BaseDocstringTest):

    def test_docstrings(self):
        config = Config(napoleon_use_param=False, napoleon_use_rtype=False, napoleon_use_keyword=False)
        for docstring, expected in self.docstrings:
            actual = str(GoogleDocstring(dedent(docstring), config))
            expected = dedent(expected)
            self.assertEqual(expected, actual)

class NumpyDocstringTest(BaseDocstringTest):

    def test_docstrings(self):
        config = Config(napoleon_use_param=False, napoleon_use_rtype=False, napoleon_use_keyword=False)
        for docstring, expected in self.docstrings:
            actual = str(NumpyDocstring(dedent(docstring), config))
            expected = dedent(expected)
            self.assertEqual(expected, actual)

