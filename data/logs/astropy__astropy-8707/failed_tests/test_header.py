# Auto-extracted failed tests
import pytest

class TestHeaderFunctions(FitsTestCase):

    def test_rename_keyword(self):
        """Test renaming keyword with rename_keyword."""
        header = fits.Header([('A', 'B', 'C'), ('D', 'E', 'F')])
        header.rename_keyword('A', 'B')
        assert 'A' not in header
        assert 'B' in header
        assert header[0] == 'B'
        assert header['B'] == 'B'
        assert header.comments['B'] == 'C'

    def test_card_constructor_default_args(self):
        """Test Card constructor with default argument values."""
        c = fits.Card()
        assert '' == c.keyword

    def test_string_value_card(self):
        """Test Card constructor with string value"""
        c = fits.Card('abc', '<8 ch')
        assert str(c) == _pad("ABC     = '<8 ch   '")
        c = fits.Card('nullstr', '')
        assert str(c) == _pad("NULLSTR = ''")

    def test_boolean_value_card(self):
        """Test Card constructor with boolean value"""
        c = fits.Card('abc', True)
        assert str(c) == _pad('ABC     =                    T')
        c = fits.Card.fromstring('ABC     = F')
        assert c.value is False

    def test_long_integer_value_card(self):
        """Test Card constructor with long integer value"""
        c = fits.Card('long_int', -467374636747637647347374734737437)
        assert str(c) == _pad('LONG_INT= -467374636747637647347374734737437')

    def test_floating_point_value_card(self):
        """Test Card constructor with floating point value"""
        c = fits.Card('floatnum', -4.673746367476376e+32)
        if str(c) != _pad('FLOATNUM= -4.6737463674763E+32') and str(c) != _pad('FLOATNUM= -4.6737463674763E+032'):
            assert str(c) == _pad('FLOATNUM= -4.6737463674763E+32')

    def test_complex_value_card(self):
        """Test Card constructor with complex value"""
        c = fits.Card('abc', 1.2345377437887837e+88 + 6.3247673647637465e-15j)
        f1 = _pad('ABC     = (1.23453774378878E+88, 6.32476736476374E-15)')
        f2 = _pad('ABC     = (1.2345377437887E+088, 6.3247673647637E-015)')
        f3 = _pad('ABC     = (1.23453774378878E+88, 6.32476736476374E-15)')
        if str(c) != f1 and str(c) != f2:
            assert str(c) == f3

