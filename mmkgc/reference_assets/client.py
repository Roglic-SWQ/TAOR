"""Cached Wikimedia requests and bounded, content-addressed image downloads."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import time
from urllib import error, parse, request
import warnings


WIKIDATA_API = "https://www.wikidata.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "MMKGC-ReferenceAssets/1.0 (https://github.com/Roglic-SWQ/TAOR; research)"
IMAGE_HOSTS = {"upload.wikimedia.org", "thumb.wikimedia.org"}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class OfflineCacheMiss(RuntimeError):
    pass


class WikimediaUnavailable(RuntimeError):
    """The shared service needs a later retry, rather than another entity request."""


class WikimediaClient:
    def __init__(self, cache_dir: Path, *, offline=False, refresh=False, timeout=30,
                 retries=2, interval=0.5, maxlag=5, max_image_bytes=10 * 1024 * 1024,
                 opener=None, sleeper=time.sleep, clock=time.monotonic):
        if timeout <= 0 or retries < 0 or interval < 0 or maxlag <= 0 or max_image_bytes <= 0:
            raise ValueError("Invalid HTTP limits")
        if offline and refresh:
            raise ValueError("offline and refresh are mutually exclusive")
        self.cache_dir = Path(cache_dir)
        self.offline, self.refresh = offline, refresh
        self.timeout, self.retries, self.interval = timeout, retries, interval
        self.maxlag = maxlag
        self.max_image_bytes = max_image_bytes
        self.opener, self.sleep, self.clock = opener or request.urlopen, sleeper, clock
        self._last_request = None
        self.calls = []

    def _wait(self):
        if self._last_request is not None:
            delay = self.interval - (self.clock() - self._last_request)
            if delay > 0:
                self.sleep(delay)
        self._last_request = self.clock()

    @staticmethod
    def _retry_delay(headers, attempt):
        value = headers.get("Retry-After", "") if headers else ""
        try:
            return max(0.0, float(value))
        except (ValueError, TypeError):
            try:
                return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                return min(30, 2 ** attempt)

    def _get(self, url, maximum, *, image=False):
        for attempt in range(self.retries + 1):
            self._wait()
            try:
                req = request.Request(url, headers={"User-Agent": USER_AGENT,
                    "Accept": "image/*" if image else "application/json"})
                with self.opener(req, timeout=self.timeout) as response:
                    if image:
                        final = parse.urlsplit(response.geturl())
                        if final.scheme != "https" or final.hostname not in IMAGE_HOSTS or final.username:
                            raise ValueError("Image redirect left Wikimedia image hosts")
                    length = response.headers.get("Content-Length")
                    if length and int(length) > maximum:
                        raise ValueError("Response exceeds the download size limit")
                    body = response.read(maximum + 1)
                    if len(body) > maximum:
                        raise ValueError("Response exceeds the download size limit")
                    return body, response.headers
            except error.HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise
                if attempt == self.retries:
                    raise WikimediaUnavailable(f"HTTP {exc.code} retry budget exhausted: {url}") from exc
                self.sleep(self._retry_delay(exc.headers, attempt))
            except (error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise WikimediaUnavailable(f"Connection retry budget exhausted: {url}: {exc}") from exc
                self.sleep(min(30, 2 ** attempt))
        raise RuntimeError("HTTP retry budget exhausted")

    def api(self, endpoint, **parameters):
        if endpoint not in {WIKIDATA_API, COMMONS_API}:
            raise ValueError("Unsupported Wikimedia API endpoint")
        parameters = {"format": "json", "formatversion": 2, "maxlag": self.maxlag, **parameters}
        url = endpoint + "?" + parse.urlencode(sorted(parameters.items()))
        path = self.cache_dir / "api" / (digest(url.encode()) + ".json")
        started = self.clock()
        cached = False
        if path.exists() and not self.refresh:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("url") != url or not isinstance(record.get("payload"), dict):
                raise ValueError("Invalid API cache entry: " + str(path))
            payload = record["payload"]
            cached = True
        else:
            if self.offline:
                raise OfflineCacheMiss("No cached API response: " + url)
            for attempt in range(self.retries + 1):
                body, headers = self._get(url, 20 * 1024 * 1024)
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("Wikimedia API response is not an object")
                problem = payload.get("error")
                if not problem:
                    break
                if problem.get("code") not in {"maxlag", "ratelimited", "readonly"}:
                    raise RuntimeError("Wikimedia API error: " + json.dumps(problem, ensure_ascii=False))
                if attempt == self.retries:
                    raise WikimediaUnavailable("Wikimedia API retry budget exhausted: " + json.dumps(problem, ensure_ascii=False))
                self.sleep(max(5 * (attempt + 1), self._retry_delay(headers, attempt)))
            save_json(path, {"url": url, "fetched_at": now(), "payload": payload})
        if payload.get("error"):
            raise ValueError("Cached API response contains an error")
        self.calls.append({"url": url, "cache_path": str(path.resolve()),
                           "cache_hit": cached, "seconds": round(self.clock() - started, 4)})
        return payload

    def search_mid(self, mid):
        results, continuation = [], {}
        while True:
            payload = self.api(WIKIDATA_API, action="query", list="search", srnamespace=0,
                               srlimit=50, srsearch="haswbstatement:P646=" + mid, **continuation)
            if not isinstance(payload.get("query", {}).get("search"), list):
                raise ValueError("Search response is missing query.search")
            results.extend(row["title"] for row in payload["query"]["search"])
            continuation = payload.get("continue", {})
            if not continuation:
                return list(dict.fromkeys(results))
            if len(results) >= 100:
                raise RuntimeError("P646 search exceeded 100 results; refuse incomplete alignment")

    def entities(self, identifiers, *, props="labels|descriptions|aliases|claims|sitelinks"):
        identifiers = list(dict.fromkeys(identifiers))
        result = {}
        for offset in range(0, len(identifiers), 50):
            batch = identifiers[offset:offset + 50]
            payload = self.api(WIKIDATA_API, action="wbgetentities", ids="|".join(batch),
                               props=props, redirects="yes")
            values = payload.get("entities")
            if not isinstance(values, dict):
                raise ValueError("Entity response is missing entities")
            redirects = {row["from"]: row["to"] for row in payload.get("redirects", [])}
            for identifier in batch:
                canonical, visited = identifier, set()
                while canonical in redirects:
                    if canonical in visited:
                        raise ValueError("Wikidata redirect cycle")
                    visited.add(canonical)
                    canonical = redirects[canonical]
                item = values.get(canonical, values.get(identifier))
                if item is None:
                    raise ValueError("Entity absent from wbgetentities response: " + identifier)
                result[identifier] = item
        return result

    def commons_file(self, title, width):
        payload = self.api(COMMONS_API, action="query", titles=title, redirects=1,
            prop="imageinfo", iiprop="url|mime|size|sha1|extmetadata", iiurlwidth=width)
        pages = payload.get("query", {}).get("pages")
        if not isinstance(pages, list) or len(pages) != 1:
            raise ValueError("Commons file response must contain one page")
        page = pages[0]
        if page.get("missing") is True or "imageinfo" not in page:
            return None
        info = page["imageinfo"][0]
        return {"title": page["title"], "page_id": page.get("pageid"), **info}

    def download(self, url, assets_dir: Path, *, source_sha1=""):
        from PIL import Image

        parsed = parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in IMAGE_HOSTS or parsed.username:
            raise ValueError("Only HTTPS Wikimedia images are downloaded")
        assets_dir = Path(assets_dir).resolve()
        key = digest((url + "\n" + source_sha1).encode())
        cached_path = self.cache_dir / "downloads" / (key + ".json")
        if cached_path.exists() and not self.refresh:
            cached = json.loads(cached_path.read_text())
            path = assets_dir / cached["filename"]
            if not path.resolve().is_relative_to(assets_dir):
                raise ValueError("Invalid asset cache path")
            if path.is_file() and digest(path.read_bytes()) == cached.get("sha256"):
                return {**cached, "cache_hit": True}
        if self.offline:
            raise OfflineCacheMiss("No verified cached image: " + url)
        body, _headers = self._get(url, self.max_image_bytes, image=True)
        extensions = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif"}
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(body)) as image:
                width, height = image.size
                if min(width, height) < 64 or width * height > 25_000_000:
                    raise ValueError("Image dimensions fall outside 64px / 25 megapixel limits")
                if image.format not in extensions:
                    raise ValueError("Unsupported preview format: " + str(image.format))
                extension = extensions[image.format]
                image.verify()
        checksum = digest(body)
        assets_dir.mkdir(parents=True, exist_ok=True)
        destination = assets_dir / (checksum + extension)
        if not destination.exists() or digest(destination.read_bytes()) != checksum:
            descriptor, temporary = tempfile.mkstemp(prefix=".download-", dir=assets_dir)
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(body)
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        result = {"filename": destination.name, "sha256": checksum,
                  "width": width, "height": height, "bytes": len(body)}
        save_json(cached_path, result)
        return {**result, "cache_hit": False}
