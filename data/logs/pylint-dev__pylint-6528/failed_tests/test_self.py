# Auto-extracted failed tests
import pytest

class TestRunTC:

    @pytest.mark.needs_two_cores
    def test_jobs_score(self) -> None:
        path = join(HERE, 'regrtest_data', 'unused_variable.py')
        expected = 'Your code has been rated at 7.50/10'
        self._test_output([path, '--jobs=2', '-ry'], expected_output=expected)

