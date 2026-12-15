"""Exercise exact alignment, asset provenance, offline replay and source isolation."""
from io import BytesIO
import importlib.util
import json
from pathlib import Path
from urllib import error, parse

from PIL import Image
import pytest

from mmkgc.reference_assets.client import WikimediaClient, digest
from mmkgc.reference_assets.report import write_reports
from mmkgc.reference_assets.service import load_targets, retrieve_entity, run_collection, summarize


def claim(prop, value, rank="normal"):
    return {"id": "Q1$" + prop, "rank": rank,
            "mainsnak": {"snaktype": "value", "property": prop, "datavalue": {"value": value}}}


def item(qid="Q1", mid="/m/a", *, image=True):
    claims = {"P646": [claim("P646", mid)], "P31": [claim("P31", {"id": "Q11424"})]}
    if image:
        claims["P18"] = [claim("P18", "La_fin_du_jour.png")]
        claims["P3383"] = [claim("P3383", "Poster.png")]
    return {"id": qid, "lastrevid": 123, "modified": "2026-12-14T00:00:00Z",
            "labels": {"fr": {"value": "La fin du jour"}},
            "aliases": {"en": [{"value": "The End of the Day"}]},
            "descriptions": {"en": {"value": "1939 French film"}},
            "sitelinks": {"frwiki": {"title": "La Fin du jour"}}, "claims": claims}


def target():
    return {"entity_id": 0, "entity_key": "/m/a", "label": "The End of the Day", "description": "A film."}


class Response(BytesIO):
    def __init__(self, body, url, headers=None):
        super().__init__(body)
        self.url, self.headers = url, headers or {}

    def geturl(self):
        return self.url


class WikiFixture:
    def __init__(self):
        self.items = {"Q1": item(), "Q11424": {"id": "Q11424", "labels": {"en": {"value": "film"}}}}
        self.results = {"/m/a": ["Q1"], "/m/b": []}
        self.calls = []
        buffer = BytesIO()
        Image.new("RGB", (128, 96), "green").save(buffer, format="PNG")
        self.image = buffer.getvalue()
        self.fail_files = set()

    def __call__(self, req, timeout):
        self.calls.append(req.full_url)
        url = parse.urlsplit(req.full_url)
        params = {key: values[0] for key, values in parse.parse_qs(url.query).items()}
        if url.hostname in {"upload.wikimedia.org", "thumb.wikimedia.org"}:
            if url.path in self.fail_files:
                raise error.HTTPError(req.full_url, 404, "missing", {}, None)
            return Response(self.image, req.full_url)
        if url.hostname == "www.wikidata.org" and params["action"] == "query":
            mid = params["srsearch"].split("=", 1)[1]
            body = {"query": {"search": [{"title": qid} for qid in self.results.get(mid, [])]}}
        elif url.hostname == "www.wikidata.org":
            body = {"entities": {qid: self.items[qid] for qid in params["ids"].split("|")}}
        elif url.hostname == "commons.wikimedia.org":
            title = params["titles"]
            name = "poster.png" if "Poster" in title else "film.png"
            body = {"query": {"pages": [{"pageid": 9, "title": title, "imageinfo": [{
                "url": "https://upload.wikimedia.org/original/" + name,
                "thumburl": "https://thumb.wikimedia.org/preview/" + name,
                "sha1": "source-version", "mime": "image/png", "width": 2048, "height": 1536,
                "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"},
                    "Artist": {"value": "<script>alert('unsafe')</script>"}}}]}]}}
        else:
            raise AssertionError("Unexpected external request: " + req.full_url)
        return Response(json.dumps(body).encode(), req.full_url)


@pytest.fixture
def wiki(tmp_path):
    opener = WikiFixture()
    client = WikimediaClient(tmp_path / "cache", opener=opener, interval=0, retries=0)
    return opener, client


def dataset_fixture(root):
    root.mkdir()
    files = {"entities.txt": "/m/a\n/m/b\n/m/present\n",
             "entity2text.txt": "/m/a\tThe End of the Day\n/m/b\tUnknown\n/m/present\tPresent\n",
             "entity2textlong.txt": "/m/a\tA film.\n/m/b\tAn unknown entity.\n",
             "image_alignment/entity2images.json": json.dumps({"/m/present": ["original.jpg"]}),
             "image_alignment/missing_images.tsv": "entity_id\treason\n/m/a\tno_source_image\n/m/b\tno_source_image\n",
             "original.jpg": "never read or changed",
             # Collection must not read held-out triples or need model files.
             "dev.tsv": "not even a parseable triple", "test.tsv": "not even a parseable triple"}
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    return root


def test_exact_id_and_source_backed_cross_language_alias_do_not_need_english_filename(wiki, tmp_path):
    opener, client = wiki
    row = retrieve_entity(target(), client, tmp_path / "out")
    assert row["status"] == "assets_available"
    assert row["alignment"]["status"] == "exact_p646"
    assert row["alignment"]["local_label_matches"] == [{"kind": "alias", "language": "en", "value": "The End of the Day"}]
    assert row["alignment"]["p646_statements"][0]["id"] == "Q1$P646"
    assert row["alignment"]["revision_id"] == 123
    assert row["alignment"]["types"]["Q11424"]["en"]["value"] == "film"
    assert row["assets"][0]["requested_title"] == "File:La fin du jour.png"
    assert row["assets"][0]["source_claims"][0]["statement"]["id"] == "Q1$P18"
    assert row["assets"][1]["kinds"] == ["poster"]
    assert row["assets"][1]["usage"] == "identity_material_only_pending_review"
    assert row["assets"][1]["duplicate_of"] == "asset_001"
    assert len(list((tmp_path / "out/assets").iterdir())) == 1
    assert row["accepted_reference_count"] == 0 and not row["auto_use_allowed"]
    assert all(not asset["appearance_reference_approved"] for asset in row["assets"])
    assert all(Path(call["cache_path"]).is_file() for call in row["requests"])


def test_search_result_without_exact_active_p646_is_rejected(wiki, tmp_path):
    opener, client = wiki
    opener.items["Q1"]["claims"]["P646"] = [claim("P646", "/m/other"), claim("P646", "/m/a", "deprecated")]
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "id_conflict" and not row["assets"]
    assert not any("commons.wikimedia.org" in url for url in opener.calls)


def test_multiple_exact_p646_matches_are_not_resolved_by_name(wiki, tmp_path):
    opener, client = wiki
    opener.results["/m/a"] = ["Q1", "Q2"]
    opener.items["Q2"] = item("Q2")
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "ambiguous"
    assert set(row["alignment"]["matching_qids"]) == {"Q1", "Q2"}
    assert not row["assets"]


def test_wikidata_redirects_keep_requested_and_canonical_identity_proof(tmp_path):
    def opener(req, timeout):
        return Response(json.dumps({"redirects": [{"from": "Q9", "to": "Q1"}],
            "entities": {"Q1": item()}}).encode(), req.full_url)
    client = WikimediaClient(tmp_path, opener=opener, interval=0)
    assert client.entities(["Q9"])["Q9"]["id"] == "Q1"


def test_unmapped_id_does_not_fall_back_to_keyword_search(wiki, tmp_path):
    opener, client = wiki
    row = retrieve_entity({**target(), "entity_key": "/m/b"}, client, tmp_path)
    assert row["status"] == "not_found"
    assert len(opener.calls) == 1 and "haswbstatement" in opener.calls[0]


def test_disambiguation_item_is_recorded_without_fetching_assets(wiki, tmp_path):
    opener, client = wiki
    opener.items["Q1"]["claims"]["P31"] = [claim("P31", {"id": "Q4167410"})]
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "disambiguation_item" and not row["assets"]


def test_no_direct_images_and_metadata_only_have_distinct_statuses(wiki, tmp_path):
    opener, client = wiki
    row = retrieve_entity(target(), client, tmp_path, download=False)
    assert row["status"] == "assets_available"
    assert all(asset["status"] == "metadata_only" for asset in row["assets"])
    assert not any("upload.wikimedia.org" in url or "thumb.wikimedia.org" in url for url in opener.calls)
    opener.items["Q1"] = item(image=False)
    fresh = WikimediaClient(tmp_path / "fresh", opener=opener, interval=0)
    empty = retrieve_entity(target(), fresh, tmp_path)
    assert empty["status"] == "no_direct_image" and empty["direct_file_count"] == 0


def test_per_file_failure_preserves_other_downloads(wiki, tmp_path):
    opener, client = wiki
    opener.fail_files.add("/preview/poster.png")
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "partial"
    assert row["assets"][0]["status"] == "downloaded"
    assert row["assets"][1]["status"] == "error"
    assert row["assets"][1]["error_type"] == "HTTPError"


def test_report_escapes_source_html_and_exposes_provenance_and_counts(wiki, tmp_path):
    _, client = wiki
    row = retrieve_entity({**target(), "label": "<script>target</script>"}, client, tmp_path)
    write_reports(tmp_path, [row], summarize([row], 1))
    report = (tmp_path / "review.html").read_text()
    assert "<script>target</script>" not in report
    assert "<script>alert('unsafe')</script>" not in report
    assert "&lt;script&gt;" in report
    assert "CC BY-SA 4.0" in report and "Wikidata" in report
    assert "entities/m_a.json" in report
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["aligned_entities"] == 1 and summary["unique_downloaded_images"] == 1
    assert summary["accepted_reference_count"] == 0 and summary["generation_connected"] is False


def test_collection_does_not_modify_source_and_resume_skips_verified_entities(wiki, tmp_path):
    opener, client = wiki
    dataset = dataset_fixture(tmp_path / "dataset")
    before = {path.relative_to(dataset): digest(path.read_bytes()) for path in dataset.rglob("*") if path.is_file()}
    output = tmp_path / "run"
    summary = run_collection(dataset, output, client)
    assert summary["processed_entities"] == 2
    assert summary["status_counts"] == {"assets_available": 1, "not_found": 1}
    count = len(opener.calls)
    resumed = run_collection(dataset, output, client, resume=True)
    assert len(opener.calls) == count
    assert resumed["unique_downloaded_images"] == 1
    assert before == {path.relative_to(dataset): digest(path.read_bytes()) for path in dataset.rglob("*") if path.is_file()}


def test_offline_replay_uses_cached_json_and_verified_content(wiki, tmp_path):
    opener, client = wiki
    root = tmp_path / "run"
    first = retrieve_entity(target(), client, root)
    def no_network(*args, **kwargs):
        raise AssertionError("Offline mode attempted network")
    offline = WikimediaClient(client.cache_dir, offline=True, opener=no_network)
    replay = retrieve_entity(target(), offline, root)
    assert replay["status"] == "assets_available"
    assert replay["assets"][0]["download"]["sha256"] == first["assets"][0]["download"]["sha256"]
    assert all(call["cache_hit"] for call in replay["requests"])
    assert all(asset["download"]["cache_hit"] for asset in replay["assets"])


def test_offline_cache_miss_is_an_error_not_a_missing_entity(wiki, tmp_path):
    _, client = wiki
    offline = WikimediaClient(client.cache_dir, offline=True)
    row = retrieve_entity(target(), offline, tmp_path)
    assert row["status"] == "error" and row["error_type"] == "OfflineCacheMiss"


def test_corrupt_asset_is_repaired_from_online_download_on_resume(wiki, tmp_path):
    opener, client = wiki
    dataset = dataset_fixture(tmp_path / "dataset")
    output = tmp_path / "run"
    run_collection(dataset, output, client)
    image = next((output / "assets").iterdir())
    checksum = digest(image.read_bytes())
    image.write_bytes(b"corrupt")
    call_count = len(opener.calls)
    run_collection(dataset, output, client, resume=True)
    assert len(opener.calls) > call_count
    assert digest(image.read_bytes()) == checksum


def test_changed_scope_or_source_is_rejected_on_resume(wiki, tmp_path):
    _, client = wiki
    dataset = dataset_fixture(tmp_path / "dataset")
    output = tmp_path / "run"
    run_collection(dataset, output, client, limit=1)
    with pytest.raises(ValueError, match="configuration"):
        run_collection(dataset, output, client, resume=True)
    (dataset / "entity2text.txt").write_text("/m/a\tChanged label\n")
    with pytest.raises(ValueError, match="changed"):
        run_collection(dataset, output, client, limit=1, resume=True)


def test_invalid_missing_scope_and_output_inside_dataset_are_rejected(wiki, tmp_path):
    _, client = wiki
    dataset = dataset_fixture(tmp_path / "dataset")
    with pytest.raises(ValueError, match="outside"):
        run_collection(dataset, dataset / "run", client)
    (dataset / "image_alignment/missing_images.tsv").write_text("entity_id\treason\n/m/a\tno_source_image\n")
    with pytest.raises(ValueError, match="coverage"):
        load_targets(dataset)


def test_rate_limit_retry_after_and_maxlag_are_retried_without_caching_errors(tmp_path):
    calls, sleeps = [], []
    def opener(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise error.HTTPError(req.full_url, 429, "rate limited", {"Retry-After": "7"}, None)
        if len(calls) == 2:
            return Response(b'{"error":{"code":"maxlag"}}', req.full_url)
        return Response(b'{"query":{"search":[]}}', req.full_url)
    client = WikimediaClient(tmp_path, opener=opener, sleeper=sleeps.append, interval=0, retries=2)
    assert client.search_mid("/m/a") == []
    assert 7 in sleeps and 5 in sleeps
    assert len(calls) == 3
    cached = next((tmp_path / "api").iterdir())
    assert "error" not in json.loads(cached.read_text())["payload"]


def test_empty_or_malformed_success_response_is_not_reported_as_not_found(tmp_path):
    client = WikimediaClient(tmp_path, opener=lambda req, timeout: Response(b"{}", req.full_url), interval=0)
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "error"


@pytest.mark.parametrize("url", ["http://upload.wikimedia.org/x", "https://other.example/x", "file:///tmp/image"])
def test_download_rejects_untrusted_source_url(wiki, tmp_path, url):
    _, client = wiki
    with pytest.raises(ValueError, match="Wikimedia"):
        client.download(url, tmp_path)


def test_download_rejects_oversize_and_non_image_payloads(tmp_path):
    url = "https://upload.wikimedia.org/x"
    large = WikimediaClient(tmp_path / "large", interval=0, max_image_bytes=10,
        opener=lambda req, timeout: Response(b"x", url, {"Content-Length": "100"}))
    with pytest.raises(ValueError, match="size limit"):
        large.download(url, tmp_path / "assets")
    invalid = WikimediaClient(tmp_path / "invalid", interval=0,
        opener=lambda req, timeout: Response(b"not an image", url))
    with pytest.raises(OSError):
        invalid.download(url, tmp_path / "assets")


def test_search_continuation_and_redirects_are_exhausted_before_alignment(tmp_path):
    offsets = []
    def opener(req, timeout):
        parameters = parse.parse_qs(parse.urlsplit(req.full_url).query)
        offsets.append(parameters.get("sroffset", ["0"])[0])
        body = ({"query": {"search": [{"title": "Q1"}]}, "continue": {"sroffset": 1, "continue": "-||"}}
                if len(offsets) == 1 else {"query": {"search": [{"title": "Q2"}]}})
        return Response(json.dumps(body).encode(), req.full_url)
    client = WikimediaClient(tmp_path, opener=opener, interval=0)
    assert client.search_mid("/m/a") == ["Q1", "Q2"]
    assert offsets == ["0", "1"]


def test_maxlag_outage_stops_collection_and_can_resume_later(wiki, tmp_path):
    opener, client = wiki
    client.retries = 0
    client.opener = lambda req, timeout: Response(b'{"error":{"code":"maxlag","lag":12}}', req.full_url)
    dataset, output = dataset_fixture(tmp_path / "dataset"), tmp_path / "run"
    failed = run_collection(dataset, output, client)
    assert failed["processed_entities"] == 1 and failed["target_entities"] == 2
    assert not failed["collection_complete"] and failed["status_counts"] == {"error": 1}
    assert not list((client.cache_dir / "api").glob("*.json"))
    client.opener = opener
    recovered = run_collection(dataset, output, client, resume=True, retry_failed=True)
    assert recovered["processed_entities"] == 2 and recovered["collection_complete"]
    assert recovered["entities_with_downloads"] == 1


def test_source_version_change_does_not_reuse_stale_url_cache(wiki, tmp_path):
    opener, client = wiki
    url = "https://upload.wikimedia.org/preview/film.png"
    first = client.download(url, tmp_path / "assets", source_sha1="version1")
    buffer = BytesIO()
    Image.new("RGB", (128, 96), "blue").save(buffer, format="PNG")
    opener.image = buffer.getvalue()
    second = client.download(url, tmp_path / "assets", source_sha1="version2")
    assert first["sha256"] != second["sha256"]
    assert not second["cache_hit"]


def test_small_image_is_not_accepted_as_a_download(wiki, tmp_path):
    opener, client = wiki
    buffer = BytesIO()
    Image.new("RGB", (20, 20), "red").save(buffer, format="PNG")
    opener.image = buffer.getvalue()
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "download_failed"
    assert not (tmp_path / "assets").exists()


def test_cli_resume_reuses_saved_subset_and_metadata_mode(wiki, tmp_path, monkeypatch):
    opener, _ = wiki
    import mmkgc.reference_assets.client as client_module
    real_client = client_module.WikimediaClient
    def factory(*args, **kwargs):
        return real_client(*args, **{**kwargs, "opener": opener, "interval": 0})
    monkeypatch.setattr(client_module, "WikimediaClient", factory)
    script = Path(__file__).resolve().parents[1] / "scripts/retrieve_fb15k237_reference_assets.py"
    spec = importlib.util.spec_from_file_location("reference_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    dataset, output = dataset_fixture(tmp_path / "dataset"), tmp_path / "run"
    assert cli.main(["--dataset-dir", str(dataset), "--output-dir", str(output),
                     "--limit", "1", "--metadata-only"]) == 0
    count = len(opener.calls)
    assert cli.main(["--output-dir", str(output), "--resume", "--offline"]) == 0
    assert len(opener.calls) == count
    config = json.loads((output / "run_config.json").read_text())
    assert config["entity_keys"] == ["/m/a"] and config["download"] is False
    summary = json.loads((output / "summary.json").read_text())
    assert summary["target_entities"] == 1 and summary["entities_with_downloads"] == 0


def test_non_value_image_claims_and_deprecated_files_are_not_collected(wiki, tmp_path):
    opener, client = wiki
    claims = opener.items["Q1"]["claims"]
    claims["P18"] = [claim("P18", "Old.png", "deprecated"), {"mainsnak": {"snaktype": "novalue"}}]
    claims.pop("P3383")
    row = retrieve_entity(target(), client, tmp_path)
    assert row["status"] == "no_direct_image"


def test_image_redirect_to_new_wikimedia_thumbnail_host_is_supported(wiki, tmp_path):
    opener, _ = wiki
    final = "https://thumb.wikimedia.org/wikipedia/commons/thumb/example.png"
    client = WikimediaClient(tmp_path / "cache", interval=0,
        opener=lambda req, timeout: Response(opener.image, final))
    result = client.download("https://upload.wikimedia.org/old-thumbnail.png", tmp_path / "assets")
    assert result["sha256"] == digest(opener.image)
