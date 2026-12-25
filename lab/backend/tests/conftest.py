import pytest
from helpers import gen


@pytest.fixture
def client():
    """The app over an empty data directory of its own."""
    test_client, tmp = gen.isolated_client()
    with tmp:
        yield test_client
