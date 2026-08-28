"""
Guards MasterAgent._get_agent.

Reusing one agent instance across candidates is only safe while no agent keeps
per-call state that outlives the call unset. Two agents do carry per-call state
on long-lived objects, and both currently write it at the top of their entry
point before any read:

  * DrugProfilerAgent.run          -> self.current_drug_name
  * LiteratureAgent.ingest_papers  -> connector.drug_name / connector.indication

If someone adds per-call state that is written *after* a read -- or only on
some code paths -- results bleed between candidates. That failure is silent:
candidate two gets candidate one's drug name and the run still "succeeds".
These tests exist to make it loud instead.

Note on construction: these tests never instantiate MasterAgent. Its __init__
builds MLScoringLayer, whose RotateScorer loads a 155MB embedding matrix from
data/drkg/. The caching behaviour under test is independent of that, so
_get_agent is exercised on a bare instance with a stub registry.
"""
import ast
import pathlib
import sys
import types

import pytest

from agents.master_agent import AGENT_REGISTRY, MasterAgent

AGENTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "agents"


class StubAgent:
    """Counts how many times it has been constructed."""

    instances = 0

    def __init__(self):
        type(self).instances += 1

    def run(self, *args, **kwargs):
        return {}


class OtherStubAgent(StubAgent):
    instances = 0


@pytest.fixture
def master(monkeypatch):
    """A MasterAgent with only the two attributes _get_agent touches."""
    stub_module = types.ModuleType("tests._stub_agents")
    stub_module.StubAgent = StubAgent
    stub_module.OtherStubAgent = OtherStubAgent
    monkeypatch.setitem(sys.modules, "tests._stub_agents", stub_module)

    StubAgent.instances = 0
    OtherStubAgent.instances = 0

    agent = MasterAgent.__new__(MasterAgent)
    agent.agent_registry = {
        "stub_agent": {"module": "tests._stub_agents", "class": "StubAgent"},
        "other_agent": {"module": "tests._stub_agents", "class": "OtherStubAgent"},
    }
    agent._agent_instances = {}
    return agent


def test_same_instance_returned_across_calls(master):
    first = master._get_agent("stub_agent")
    second = master._get_agent("stub_agent")
    assert first is second


def test_agent_constructed_only_once(master):
    """The point of the change: construction cost is paid per process, not per candidate."""
    for _ in range(5):
        master._get_agent("stub_agent")
    assert StubAgent.instances == 1


def test_distinct_agents_are_distinct_instances(master):
    assert master._get_agent("stub_agent") is not master._get_agent("other_agent")
    assert StubAgent.instances == 1
    assert OtherStubAgent.instances == 1


def test_unknown_agent_raises(master):
    with pytest.raises(ValueError, match="Unknown agent"):
        master._get_agent("nonexistent_agent")


def test_construction_is_lazy(master):
    assert master._agent_instances == {}
    assert StubAgent.instances == 0
    master._get_agent("stub_agent")
    assert list(master._agent_instances) == ["stub_agent"]


def test_every_registry_entry_resolves():
    """A typo'd module or class name would otherwise surface only mid-run.

    Resolves the class without instantiating it -- instantiating PatentAgent or
    LiteratureAgent pulls in sentence_transformers, which is minutes of import
    on a network filesystem.
    """
    import importlib

    for name, meta in AGENT_REGISTRY.items():
        module = importlib.import_module(meta["module"])
        cls = getattr(module, meta["class"], None)
        assert cls is not None, f"{name}: {meta['module']}.{meta['class']} not found"
        assert callable(getattr(cls, "run", None)), f"{name} has no run()"


def test_all_pipeline_agents_are_registered():
    """The eight agents the pipeline drives must all be reachable by name."""
    expected = {
        "drug_profiler_agent", "indication_discovery_agent", "molecular_agent",
        "patent_agent", "literature_agent", "safety_agent", "clinical_agent",
        "biomarker_agent",
    }
    assert expected <= set(AGENT_REGISTRY)


def test_drug_profiler_sets_its_per_call_state_before_reading_it():
    """self.current_drug_name must be assigned at the top of run().

    Read as source rather than executed, because run() would hit ChEMBL.
    """
    tree = ast.parse((AGENTS_DIR / "drug_profiler_agent.py").read_text(encoding="utf-8"))
    cls = next(n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == "DrugProfilerAgent")
    run = next(n for n in cls.body
               if isinstance(n, ast.FunctionDef) and n.name == "run")

    first_write = None
    first_read = None
    for node in ast.walk(run):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (isinstance(t, ast.Attribute) and t.attr == "current_drug_name"
                        and first_write is None):
                    first_write = node.lineno
        if (isinstance(node, ast.Attribute) and node.attr == "current_drug_name"
                and isinstance(node.ctx, ast.Load) and first_read is None):
            first_read = node.lineno

    assert first_write is not None, "run() no longer sets current_drug_name"
    if first_read is not None:
        assert first_write <= first_read, (
            "current_drug_name is read before it is set in run(); "
            "a reused DrugProfilerAgent would see the previous drug"
        )


def test_literature_sets_connector_state_before_searching():
    """ingest_papers must set connector state before the search loop."""
    tree = ast.parse((AGENTS_DIR / "literature_agent.py").read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "ingest_papers")

    set_line = None
    search_line = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Attribute) and t.attr == "indication" and set_line is None:
                    set_line = node.lineno
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "search" and search_line is None):
            search_line = node.lineno

    assert set_line is not None, "ingest_papers no longer sets connector.indication"
    assert search_line is not None, "ingest_papers no longer calls connector.search"
    assert set_line < search_line, (
        "connector.indication is set after search() is called; a reused "
        "LiteratureAgent would search with the previous candidate's indication"
    )
