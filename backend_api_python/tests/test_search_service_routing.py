from types import SimpleNamespace
from unittest.mock import Mock

from app.services import search as search_module
from app.services.search_models import SearchResponse, SearchResult
from app.utils.config_loader import clear_config_cache


def _set_search_env(monkeypatch, **overrides):
    values = {
        "SEARCH_PROVIDER": "tavily",
        "SEARCH_MAX_RESULTS": "10",
        "TAVILY_API_KEYS": "",
        "SERPAPI_KEYS": "",
        "TINYFISH_API_KEYS": "",
        "ALPHA_VANTAGE_API_KEY": "",
        "SEARCH_GOOGLE_API_KEY": "",
        "SEARCH_GOOGLE_CX": "",
        "SEARCH_SEARXNG_BASE_URL": "",
        "GDELT_MAX_RESULTS": "10",
    }
    values.update(overrides)
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    clear_config_cache()


def test_stock_news_keeps_request_fields_out_of_logs(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(search_module, "logger", logger)
    service = SimpleNamespace(search_with_fallback=Mock())
    name, code, market = "Company\nName", "AB\rCD", "Other\r\nMarket"

    search_module.SearchService.search_stock_news(service, code, name, market)

    query, limit, days = service.search_with_fallback.call_args.args
    assert query == f"{name} {code} latest news"
    assert limit == 5 and days in (1, 2, 3)
    logger.info.assert_called_once_with("Searching stock news, days=%d", days)


def test_settings_schema_exposes_only_supported_search_providers():
    from app.services.settings.schema import CONFIG_SCHEMA

    fields = {item['key']: item for group in CONFIG_SCHEMA.values() for item in group['items']}
    assert fields['SEARCH_PROVIDER']['options'] == [
        'tavily', 'searxng', 'gdelt', 'serpapi', 'tinyfish', 'google', 'duckduckgo', 'none',
    ]
    assert 'SEARCH_BING_API_KEY' not in fields


def test_selected_provider_runs_first_then_registered_fallbacks(monkeypatch):
    _set_search_env(
        monkeypatch,
        SEARCH_PROVIDER="google",
        SEARCH_GOOGLE_API_KEY="google-key",
        SEARCH_GOOGLE_CX="google-cx",
        TAVILY_API_KEYS="tavily-key",
        SERPAPI_KEYS="serp-key",
        ALPHA_VANTAGE_API_KEY="alpha-key",
    )
    try:
        service = search_module.SearchService()
        assert [provider.name for provider in service._providers] == [
            "Google",
            "Tavily",
            "GDELT",
            "SerpAPI",
            "AlphaVantage",
            "DuckDuckGo",
        ]
    finally:
        clear_config_cache()


def test_global_result_limit_caps_every_fallback_attempt():
    calls = []

    def provider(name, succeeds):
        def run(query, max_results, days):
            calls.append((name, max_results))
            results = [SearchResult(name, "snippet", "https://example.com", name)] if succeeds else []
            return SearchResponse(query, results, name, success=succeeds)

        return SimpleNamespace(name=name, is_available=True, search=run)

    service = object.__new__(search_module.SearchService)
    service.max_results = 3
    service._providers = [provider("First", False), provider("Second", True)]

    response = service.search_with_fallback("query", max_results=10)

    assert response.provider == "Second"
    assert calls == [("First", 3), ("Second", 3)]


def test_gdelt_result_limit_is_effective(monkeypatch):
    _set_search_env(monkeypatch, GDELT_MAX_RESULTS="2")
    captured = {}

    def get(url, **kwargs):
        captured.update(kwargs.get("params") or {})
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "articles": [
                    {"title": f"Article {index}", "url": f"https://example.com/{index}"}
                    for index in range(5)
                ]
            },
        )

    monkeypatch.setattr(search_module.requests, "get", get)
    try:
        response = search_module.GDELTSearchProvider()._do_search("query", "free", 10)
        assert response.success
        assert captured["maxrecords"] == 2
        assert len(response.results) == 2
    finally:
        clear_config_cache()


def _tinyfish_response(status=200, payload=None):
    response = Mock(status_code=status)
    response.json.return_value = payload if payload is not None else {}
    return response


def test_tinyfish_registers_only_with_a_key_and_joins_the_fallback_order(monkeypatch):
    _set_search_env(monkeypatch, SEARCH_PROVIDER="tavily")
    try:
        assert "TinyFish" not in [p.name for p in search_module.SearchService()._providers]
    finally:
        clear_config_cache()
    _set_search_env(monkeypatch, SEARCH_PROVIDER="tinyfish", TINYFISH_API_KEYS="tf-key", SERPAPI_KEYS="serp-key")
    try:
        service = search_module.SearchService()
        assert [p.name for p in service._providers] == ["TinyFish", "GDELT", "SerpAPI", "DuckDuckGo"]
        status = {row["provider"]: row for row in service.provider_status()}
        assert status["TinyFish"]["configured"] and status["TinyFish"]["registered"]
    finally:
        clear_config_cache()


def test_tinyfish_request_mapping_and_result_cut(monkeypatch):
    get = Mock(return_value=_tinyfish_response(payload={"results": [
        {"title": "A", "url": "https://a.example/x", "snippet": "s" * 600, "site_name": "A Site", "date": "2026-12-01"},
        {"title": "no url"},
        {"title": "B", "url": "https://b.example/"},
        {"title": "C", "url": "https://c.example/"},
    ]}))
    monkeypatch.setattr(search_module.requests, "get", get)
    response = search_module.TinyFishSearchProvider(["tf-key"])._do_search("q" * 2100, "tf-key", 2, days=3)

    assert response.success and [r.url for r in response.results] == ["https://a.example/x", "https://b.example/"]
    first = response.results[0]
    assert len(first.snippet) == 500 and first.source == "A Site" and first.published_date == "2026-12-01"
    assert response.results[1].source == "b.example"
    args, kwargs = get.call_args
    assert args == ("https://api.search.tinyfish.ai",)
    assert kwargs["params"] == {"query": "q" * 2000, "recency_minutes": 3 * 1440}
    assert kwargs["headers"] == {"X-API-Key": "tf-key", "X-TF-Client-Name": "quantdinger"}


def test_tinyfish_recency_is_skipped_for_research_and_undated_searches(monkeypatch):
    get = Mock(return_value=_tinyfish_response(payload={"results": []}))
    monkeypatch.setattr(search_module.requests, "get", get)
    provider = search_module.TinyFishSearchProvider(["tf-key"])
    provider._do_search("q", "tf-key", 5, days=365)
    assert get.call_args.kwargs["params"]["recency_minutes"] == 365 * 1440
    for days in (0, 3650, 36500):
        provider._do_search("q", "tf-key", 5, days=days)
        assert "recency_minutes" not in get.call_args.kwargs["params"]


def test_tinyfish_failures_are_reported_without_the_key(monkeypatch):
    provider = search_module.TinyFishSearchProvider(["tf-key"])
    get = Mock()
    monkeypatch.setattr(search_module.requests, "get", get)
    for bad_key in ("SECRET\nKEY", "SECRET-é"):
        response = provider._do_search("q", bad_key, 5)
        assert not response.success and "SECRET" not in response.error_message
    get.assert_not_called()

    for status, hint in ((401, "check TINYFISH_API_KEYS"), (402, "no credits"), (403, "refused"), (500, "HTTP 500")):
        get.return_value = _tinyfish_response(status, {"error": {"message": "tf-key"}})
        response = provider._do_search("q", "tf-key", 5)
        assert not response.success and hint in response.error_message and "tf-key" not in response.error_message

    get.side_effect = search_module.requests.ConnectionError("https://api.search.tinyfish.ai tf-key")
    response = provider._do_search("q", "tf-key", 5)
    assert not response.success and "tf-key" not in response.error_message
    get.side_effect = None

    for payload in ({"results": None}, {"results": []}):
        get.return_value = _tinyfish_response(payload=payload)
        response = provider._do_search("q", "tf-key", 5)
        assert not response.success and response.results == []
