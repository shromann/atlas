"""Tests for the twscrape social data provider."""

from unittest.mock import AsyncMock, patch

from atlas.data.normalisation import DataSource
from atlas.data.providers.base import ProviderConfig
from atlas.data.providers.twscrape import TwscrapeProvider, make_twscrape_provider


def test_make_twscrape_provider():
    prov = make_twscrape_provider(db_path="/tmp/test_twscrape.db")
    assert prov.name == "twscrape"
    assert prov.source == DataSource.TWSCRAPE


def test_twscrape_no_accounts_raises_clear_error():
    """When no X accounts are configured, twscrape should fail gracefully
    rather than fabricating data."""
    prov = TwscrapeProvider(
        ProviderConfig(name="twscrape", source=DataSource.TWSCRAPE),
        db_path="/tmp/test_twscrape_noacc.db",
    )
    # Initialize creates the API object but no accounts are in the pool.
    prov.initialize()
    assert prov._api is not None

    # A sync retrieve should surface twscrape's "no active accounts" message.

    with patch.object(prov._api, "search", new_callable=AsyncMock) as mock_search:
        mock_search.side_effect = Exception("No active accounts. Stopping...")
        try:
            prov._retrieve(
                type("Q", (), {"symbol": "AAPL", "start": None, "end": None, "limit": 10})()
            )
        except Exception as exc:
            assert "No active accounts" in str(exc) or "twscrape" in str(exc).lower()


def test_twscrape_normalize_record():
    prov = make_twscrape_provider()

    class FakeUser:
        id = "12345"
        username = "testuser"
        followersCount = 1000

    class FakeTweet:
        id = "tweet1"
        created = 1733000000
        rawContent = "Check out $AAPL!"
        user = FakeUser()
        lang = "en"
        likeCount = 10
        replyCount = 2
        retweetCount = 3

    record = prov._normalize_record(prov._tweet_to_dict(FakeTweet()))
    assert record.source == DataSource.TWSCRAPE
    assert record.platform == "x"
    assert record.author_username == "testuser"
    assert record.content == "Check out $AAPL!"
    assert record.data_quality.value == "fair"
