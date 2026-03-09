# Auto-extracted failed tests
import pytest

@pytest.mark.usefixtures('pop_pylintrc')
def test_pylint_home():
    uhome = os.path.expanduser('~')
    if uhome == '~':
        expected = '.pylint.d'
    else:
        expected = os.path.join(uhome, '.pylint.d')
    assert config.PYLINT_HOME == expected
    try:
        pylintd = join(tempfile.gettempdir(), '.pylint.d')
        os.environ['PYLINTHOME'] = pylintd
        try:
            reload(config)
            assert config.PYLINT_HOME == pylintd
        finally:
            try:
                os.remove(pylintd)
            except FileNotFoundError:
                pass
    finally:
        del os.environ['PYLINTHOME']

