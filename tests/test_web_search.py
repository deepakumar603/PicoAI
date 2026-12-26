import json
import unittest

import httpx

from app.schemas import Message
from app.web_search import (
    NpmPackage,
    NpmRegistry,
    TavilySearch,
    WebSearchError,
    WebSource,
    format_research_context,
    format_source_citations,
    is_freshness_sensitive,
    npm_package_for_query,
)


class WordTokenizer:
    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[str]]:
        return {"input_ids": text.split()}

    def decode(self, token_ids: list[str], *, skip_special_tokens: bool = True) -> str:
        return " ".join(token_ids)


class FreshnessDetectionTests(unittest.TestCase):
    def test_detects_freshness_terms_in_latest_user_message(self) -> None:
        self.assertTrue(
            is_freshness_sensitive(
                [Message(role="user", content="What is the latest Angular version?")]
            )
        )
        self.assertTrue(
            is_freshness_sensitive(
                [Message(role="user", content="When was this package released?")]
            )
        )

    def test_stable_question_does_not_trigger_lookup(self) -> None:
        messages = [
            Message(role="user", content="What is the latest Angular version?"),
            Message(role="assistant", content="..."),
            Message(role="user", content="What are Angular Signals?"),
        ]
        self.assertFalse(is_freshness_sensitive(messages))


class TavilySearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_uses_live_tavily_and_returns_sources(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            payload = json.loads(request.content)
            self.assertEqual(payload["query"], "latest Angular version")
            self.assertEqual(payload["max_age_hours"], 0)
            self.assertTrue(payload["include_published_date"])
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Angular releases",
                            "url": "https://angular.dev/reference/releases",
                            "content": "Angular version information.",
                            "published_date": "2026-12-26",
                        }
                    ]
                },
            )

        search = TavilySearch(
            "test-key",
            transport=httpx.MockTransport(handler),
        )
        sources = await search.search("latest Angular version")

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].title, "Angular releases")
        self.assertEqual(sources[0].published_date, "2026-12-26")

    async def test_missing_key_fails_explicitly(self) -> None:
        with self.assertRaisesRegex(WebSearchError, "not configured"):
            await TavilySearch("").search("latest Angular version")

    async def test_http_failure_is_reported(self) -> None:
        async def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

        search = TavilySearch(
            "test-key",
            transport=httpx.MockTransport(handler),
        )
        with self.assertRaisesRegex(WebSearchError, "HTTP 503"):
            await search.search("latest Angular version")


class NpmRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_latest_stable_version_and_publish_date(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/@angular/core")
            return httpx.Response(
                200,
                json={
                    "dist-tags": {"latest": "22.3.4"},
                    "versions": {"22.3.4": {}, "22.4.0-next.2": {}},
                    "time": {"22.3.4": "2026-12-17T17:52:27.319Z"},
                },
            )

        release = await NpmRegistry(
            transport=httpx.MockTransport(handler)
        ).lookup(NpmPackage("Angular", "@angular/core"))

        self.assertEqual(release.version, "22.3.4")
        self.assertEqual(release.published_at, "2026-12-17T17:52:27.319Z")
        self.assertIn("latest stable Angular version", release.answer)
        self.assertIn("2026-12-17", release.answer)

    async def test_ignores_prerelease_latest_tag_when_stable_versions_exist(self) -> None:
        async def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "dist-tags": {"latest": "3.0.0-rc.1"},
                    "versions": {"2.9.0": {}, "3.0.0-rc.1": {}, "3.0.0": {}},
                    "time": {},
                },
            )

        release = await NpmRegistry(
            transport=httpx.MockTransport(handler)
        ).lookup(NpmPackage("Angular", "@angular/core"))
        self.assertEqual(release.version, "3.0.0")
        self.assertIsNone(release.published_at)


class NpmPackageDetectionTests(unittest.TestCase):
    def test_selects_package_only_for_version_or_release_questions(self) -> None:
        self.assertEqual(
            npm_package_for_query("what is the latest version of Angular"),
            NpmPackage("angular", "@angular/core"),
        )
        self.assertEqual(
            npm_package_for_query("what version of Angular CLI was released?"),
            NpmPackage("angular cli", "@angular/cli"),
        )
        self.assertIsNone(npm_package_for_query("What are Angular Signals?"))


class ResearchContextTests(unittest.TestCase):
    def test_context_includes_citations_and_fits_token_budget(self) -> None:
        tokenizer = WordTokenizer()
        result = format_research_context(
            "latest Angular version",
            [
                WebSource(
                    title="Angular releases",
                    url="https://angular.dev/reference/releases",
                    content="Angular stable release information. " * 100,
                    published_date="2026-12-26",
                )
            ],
            tokenizer,
            max_tokens=150,
        )
        self.assertIsNotNone(result)
        context, sources = result
        self.assertLessEqual(
            len(tokenizer(context, add_special_tokens=False)["input_ids"]),
            150,
        )
        self.assertIn("Cite factual claims", context)
        self.assertIn("release date", context)
        self.assertIn("sources disagree", context)
        self.assertIn("https://angular.dev/reference/releases", context)
        self.assertEqual(len(sources), 1)
        self.assertIn(
            "(published/updated: 2026-12-26)",
            format_source_citations(sources),
        )

    def test_context_includes_independent_sources_within_budget(self) -> None:
        tokenizer = WordTokenizer()
        result = format_research_context(
            "latest Angular version",
            [
                WebSource(
                    title="Angular releases",
                    url="https://angular.dev/reference/releases",
                    content="Angular release details. " * 100,
                    published_date="2026-12-26",
                ),
                WebSource(
                    title="Angular package",
                    url="https://www.npmjs.com/package/@angular/core",
                    content="Angular package version details. " * 100,
                    published_date="2026-12-25",
                ),
            ],
            tokenizer,
            max_tokens=220,
        )
        self.assertIsNotNone(result)
        context, sources = result
        self.assertEqual(len(sources), 2)
        self.assertLessEqual(
            len(tokenizer(context, add_special_tokens=False)["input_ids"]),
            220,
        )

    def test_returns_none_when_instructions_cannot_fit(self) -> None:
        self.assertIsNone(
            format_research_context(
                "latest Angular version",
                [],
                WordTokenizer(),
                max_tokens=5,
            )
        )


if __name__ == "__main__":
    unittest.main()
