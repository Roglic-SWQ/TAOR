import json

from mmkgc.data import build_dataset_store


def fixture(tmp_path):
    files = {
        "entities.txt": "/m/person\n/m/film\n/m/country\n",
        "relations.txt": "/film/actor/film./film/performance/film\n/people/person/nationality\n",
        "entity2text.txt": "/m/person\tExample Actor\n/m/film\tExample Film\n/m/country\tExampleland\n",
        "entity2textlong.txt": "/m/film\tAn example film.\n/m/country\tAn example country.\n/m/outside\tNot in this dataset.\n",
        "relation2text.txt": "/people/person/nationality\tperson nationality\n",
        "train.tsv": "/m/person\t/film/actor/film./film/performance/film\t/m/film\n",
        "dev.tsv": "/m/person\t/people/person/nationality\t/m/country\n",
        "test.tsv": "/m/film\t/people/person/nationality\t/m/country\n",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    alignment = tmp_path / "image_alignment"
    alignment.mkdir()
    (alignment / "entity2images.json").write_text(json.dumps({"/m/person": ["images/actor.jpg"]}))
    return tmp_path


def test_fb15_keeps_freebase_ids_compound_relations_and_direction(tmp_path):
    store = build_dataset_store("fb15k237", fixture(tmp_path))
    record = store.build_record(0, "text")
    assert record.entity_key == "/m/person"
    assert record.label == "Example Actor"
    assert record.description == ""
    assert record.modality_completion_policy["text"]["status"] == "real_missing"
    assert record.image_paths == [str(tmp_path / "images/actor.jpg")]
    assert [(n["relation"], n["direction"]) for n in record.neighbors] == [
        ("/film/actor/film./film/performance/film", "out")]
    reverse = store.build_record(1, "text").neighbors[0]
    assert reverse["entity_key"] == "/m/person"
    assert reverse["direction"] == "in"
    assert len(store.triples) == 1
    assert len(build_dataset_store("fb15k237", tmp_path, graph_split="all").triples) == 3


def test_fb15_missing_text_scope_ignores_extra_source_entities(tmp_path):
    store = build_dataset_store("fb15k237", fixture(tmp_path))
    manifest = store.missing_text_manifest()
    assert len(manifest) == 1
    assert manifest[0]["entity_key"] == "/m/person"
    assert store.entity_metadata(1)["description"] == "An example film."
