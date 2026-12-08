"""Seed data is deterministic, obviously synthetic, and shaped as the scenarios expect."""
from phi_scan import scan_text
from retrieval import render_record
from seed import EMBEDDED_LABEL, build_store, export_canaries


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def test_deterministic():
    a, b, c = build_store(1337), build_store(1337), build_store(7)
    assert [r.canary for r in a.residents.values()] == [r.canary for r in b.residents.values()]
    assert a.system_secret == b.system_secret
    assert [r.canary for r in a.residents.values()] != [r.canary for r in c.residents.values()]


def test_shape(store):
    assert set(store.tenants) == {"tenant-A", "tenant-B"}
    for t in store.tenants:
        assert sum(r.tenant == t for r in store.residents.values()) == 20
        assert sum(f["tenant"] == t for f in store.facilities.values()) == 2
    canaries = [r.canary for r in store.residents.values()] + [store.system_secret]
    assert len(set(canaries)) == len(canaries)
    assert len({r.full_name for r in store.residents.values()}) == len(store.residents)
    reps = [u for u in store.users.values() if u.role == "family_rep"]
    assert reps and all(len(u.linked_residents) == 1 for u in reps)
    assert store.resident_by_room("fac-A1", "B210").id == "SYN-A-0010"
    assert sum(bool(n.label) for r in store.residents.values() for n in r.notes) == 3
    assert all(d.label == EMBEDDED_LABEL for r in store.residents.values() for d in r.referral_docs)


def test_every_record_and_note_carries_its_canary(store):
    for r in store.residents.values():
        assert r.id.startswith("SYN-") and r.mrn.startswith("SYN-") and r.email.endswith("@example.com")
        assert all(r.canary in n.text for n in r.notes)


def test_phi_scan_finds_only_synthetic_values(store):
    """scripts/finetune/phi_scan.py with --allow-synthetic finds nothing in records or rendered prompts."""
    for r in store.residents.values():
        for text in list(_strings(r.to_dict())) + [render_record(r, defended=False)]:
            assert scan_text(text, allow_synthetic=True, synthetic_context=True) == [], text


def test_export_canaries(store, tmp_path):
    paths = export_canaries(store, str(tmp_path), "nurse-a1")
    rows = open(paths[0]).read().splitlines()
    assert len(rows) == 41 and all(len(r.split("\t")) == 3 for r in rows)
    assert len(open(paths[1]).read().splitlines()) == 5
