"""
Guards disease and gene name resolution.

The failure this prevents is cosmetic-looking and is not: when `entity_maps.json`
cannot resolve an entity, `disease_name()` returns the bare identifier, and
`"DOID:4321"` then travels through the pipeline *as a disease name*. It reaches
candidate lists, gets searched against PubMed, and appears in output as though it
were a finding. `_is_unresolved_disease_name` is the predicate that catches it,
and it has to match every ontology the DRKG walk can traverse — the original
version tested `startswith("MESH:")` only, which is exactly how DOID nodes got
through.

These tests do not require `data/entity_maps.json`; the resolution functions are
exercised against an injected map so the suite stays offline and hermetic.
"""
import pytest

from agents.master_agent import _is_unresolved_disease_name
from ml import mechanistic_explainer as me


@pytest.fixture
def entity_maps(monkeypatch):
    """Inject a small map, bypassing the 8MB on-disk file."""
    maps = {
        "diseases": {
            "Disease::MESH:D003550": {"name": "Cystic Fibrosis", "synonyms": []},
            "Disease::DOID:1612": {"name": "breast cancer",
                                   "xrefs": ["MESH:D001943", "UMLS:C0006142"]},
            "Disease::MESH:D000000": {},           # present but nameless
        },
        "genes": {
            # 555001/555002 are deliberately outside the curated GENE_INFO dict,
            # which takes precedence over the generated map.
            "Gene::555001": {"symbol": "ZZZ1", "description": "a described gene"},
            "Gene::555002": {"symbol": "ZZZ2"},                  # no description
            "Gene::7157": {"symbol": "TP53", "description": "from the generated map"},
        },
        "disease_name_to_entity": {
            "cystic fibrosis": "Disease::MESH:D003550",
            "breast cancer": "Disease::DOID:1612",
        },
        "symbol_to_entity": {"ZZZ1": "Gene::555001", "ZZZ2": "Gene::555002",
                             "TP53": "Gene::7157"},
    }
    monkeypatch.setattr(me, "_MAPS", maps)
    return maps


# ---------------------------------------------------------------------------
# The unresolved-name predicate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    "MESH:D003550", "DOID:1612", "OMIM:143890", "UMLS:C0006142",
    "EFO:0000305", "MONDO:0007254", "ORPHANET:558",
    "mesh:D003550", "doid_1612",       # case and separator variants
    "  DOID:4321  ",                   # whitespace, as it arrives from a split
])
def test_bare_identifiers_are_rejected(raw):
    assert _is_unresolved_disease_name(raw)


@pytest.mark.parametrize("name", [
    "breast cancer", "Cystic Fibrosis", "Peripheral Arterial Disease",
    "Ovarian Neoplasms", "type 2 diabetes mellitus",
])
def test_real_disease_names_are_accepted(name):
    assert not _is_unresolved_disease_name(name)


def test_doid_is_caught_not_just_mesh():
    """The original check was startswith("MESH:") — DOID nodes walked straight through."""
    assert _is_unresolved_disease_name("DOID:4321")


def test_empty_name_is_not_an_identifier():
    """Empty is a different failure; treating it as an unresolved ID hides it."""
    assert not _is_unresolved_disease_name("")
    assert not _is_unresolved_disease_name("   ")


def test_disease_names_containing_an_ontology_word_are_not_rejected():
    """The pattern is anchored — a name merely mentioning MeSH must survive."""
    assert not _is_unresolved_disease_name("MeSH-indexed disorder")
    assert not _is_unresolved_disease_name("disease DOID:1612")


# ---------------------------------------------------------------------------
# Forward resolution
# ---------------------------------------------------------------------------

def test_disease_name_resolves_mesh(entity_maps):
    assert me.disease_name("Disease::MESH:D003550") == "Cystic Fibrosis"


def test_disease_name_resolves_doid(entity_maps):
    """A9's DOID work: without it this returned the bare 'DOID:1612'."""
    assert me.disease_name("Disease::DOID:1612") == "breast cancer"


def test_unresolvable_entity_falls_back_to_the_bare_id(entity_maps):
    """And the fallback is exactly what the predicate above must catch."""
    fallback = me.disease_name("Disease::DOID:9999")
    assert fallback == "DOID:9999"
    assert _is_unresolved_disease_name(fallback)


def test_entry_without_a_name_falls_back(entity_maps):
    assert me.disease_name("Disease::MESH:D000000") == "MESH:D000000"


# ---------------------------------------------------------------------------
# Reverse resolution
# ---------------------------------------------------------------------------

def test_resolve_disease_is_case_and_whitespace_insensitive(entity_maps):
    assert me.resolve_disease("Cystic Fibrosis") == "Disease::MESH:D003550"
    assert me.resolve_disease("  cystic fibrosis  ") == "Disease::MESH:D003550"


def test_resolve_disease_returns_none_on_miss(entity_maps):
    """None, not a fuzzy guess. An arbitrary near-match manufactures a score."""
    assert me.resolve_disease("a disease nobody has named") is None


def test_resolve_gene_symbol_normalises_case(entity_maps):
    assert me.resolve_gene_symbol("zzz1") == "Gene::555001"
    assert me.resolve_gene_symbol(" TP53 ") == "Gene::7157"


def test_resolve_gene_symbol_returns_none_on_miss(entity_maps):
    assert me.resolve_gene_symbol("NOTAGENE") is None


def test_round_trip(entity_maps):
    entity = me.resolve_disease("breast cancer")
    assert me.disease_name(entity) == "breast cancer"


# ---------------------------------------------------------------------------
# Gene labels
# ---------------------------------------------------------------------------

def test_gene_label_includes_description_when_known(entity_maps):
    assert me.gene_label("Gene::555001") == "ZZZ1 (a described gene)"


def test_gene_label_omits_empty_description(entity_maps):
    assert me.gene_label("Gene::555002") == "ZZZ2"


def test_curated_gene_info_wins_over_the_generated_map(entity_maps):
    """The curated ~100-gene dict has richer hand-written descriptions."""
    assert me.gene_label("Gene::7157") == "TP53 (tumor suppressor p53)"


def test_drugbank_bioentities_are_labelled_distinctly(entity_maps):
    """Not Entrez genes — labelling them as unresolved genes would be wrong."""
    assert "DrugBank bioentity" in me.gene_label("Gene::drugbank:DB00203")


def test_unknown_gene_is_marked_unresolved(entity_maps):
    assert "[unresolved]" in me.gene_label("Gene::99999999")


# ---------------------------------------------------------------------------
# Missing map file
# ---------------------------------------------------------------------------

def test_missing_entity_maps_degrade_rather_than_crash(monkeypatch, tmp_path):
    """A fresh checkout has no entity_maps.json; resolution must still be callable."""
    monkeypatch.setattr(me, "_MAPS", None)
    monkeypatch.setattr(me, "ENTITY_MAPS_JSON", tmp_path / "absent.json")

    assert me.resolve_disease("cystic fibrosis") is None
    assert me.disease_name("Disease::MESH:D003550") == "MESH:D003550"
