"""Regression tests for DNS failures at the web_extract safety check."""

import json
import socket

import pytest

from agent import web_search_registry
from agent.web_search_provider import WebSearchProvider
from tools import web_tools


DNS_HOST = "floridarevenue.com"
DNS_URL = f"https://{DNS_HOST}/taxes/taxesfees/pages/sales_tax.aspx"
PUBLIC_URL = "https://example.com/public"
PRIVATE_ERROR = "Blocked: URL targets a private or internal network address"


class _FakeExtractProvider(WebSearchProvider):
    name = "dns-failure-test"
    display_name = "DNS Failure Test"

    def __init__(self):
        self.received_urls = []

    def is_available(self):
        return True

    def supports_extract(self):
        return True

    async def extract(self, urls, **kwargs):
        self.received_urls.extend(urls)
        return [{"url": url, "title": "", "content": "ok"} for url in urls]


@pytest.fixture
def extract_provider(monkeypatch):
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)

    provider = _FakeExtractProvider()
    previous = web_search_registry.snapshot_registration(provider.name)
    web_search_registry.register_provider(provider)
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"extract_backend": provider.name})
    try:
        yield provider
    finally:
        web_search_registry.restore_registration(provider.name, provider, previous)


@pytest.fixture
def stub_dns(monkeypatch):
    def install(answers):
        lookups = []

        def getaddrinfo(host, *args):
            lookups.append(host)
            ip = answers[host]
            if ip is None:
                raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        return lookups

    return install


def _assert_dns_error(error):
    assert "DNS lookup failed" in error
    assert DNS_HOST in error
    assert "agent host" in error
    assert "page was not fetched" in error
    assert "private or internal" not in error
    assert "Retry later" in error
    assert "web_search" in error
    assert "report a DNS problem on the agent host" in error


@pytest.mark.asyncio
async def test_web_extract_reports_dns_failure(extract_provider, stub_dns):
    lookups = stub_dns({DNS_HOST: None})

    result = json.loads(await web_tools.web_extract_tool([DNS_URL]))

    assert extract_provider.received_urls == []
    assert lookups == [DNS_HOST]
    entry, = result["results"]
    assert entry["url"] == DNS_URL
    _assert_dns_error(entry["error"])


@pytest.mark.asyncio
async def test_web_extract_keeps_private_address_error(extract_provider, stub_dns):
    lookups = stub_dns({DNS_HOST: "10.0.0.5"})

    result = json.loads(await web_tools.web_extract_tool([DNS_URL]))

    assert extract_provider.received_urls == []
    assert lookups == [DNS_HOST]
    entry, = result["results"]
    assert entry["url"] == DNS_URL
    assert entry["error"] == PRIVATE_ERROR


@pytest.mark.asyncio
async def test_web_extract_preserves_order_with_dns_failure(extract_provider, stub_dns):
    lookups = stub_dns({"example.com": "93.184.216.34", DNS_HOST: None})

    result = json.loads(await web_tools.web_extract_tool([PUBLIC_URL, DNS_URL]))

    assert extract_provider.received_urls == [PUBLIC_URL]
    assert lookups == ["example.com", DNS_HOST]
    public_entry, blocked_entry = result["results"]
    assert public_entry["url"] == PUBLIC_URL
    assert public_entry["content"] == "ok"
    assert blocked_entry["url"] == DNS_URL
    _assert_dns_error(blocked_entry["error"])
