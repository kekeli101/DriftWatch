import pytest

from driftwatch.config import normalise_database_url


@pytest.mark.parametrize("url,expected", [
    ("postgres://u:p@h:5432/db", "postgresql+psycopg://u:p@h:5432/db"),
    ("postgresql://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
    ("postgresql+psycopg://u@h/db", "postgresql+psycopg://u@h/db"),
    ("sqlite:///data/driftwatch.db", "sqlite:///data/driftwatch.db"),
])
def test_hosted_postgres_urls_use_psycopg3(url, expected):
    assert normalise_database_url(url) == expected
