# -*- coding: utf-8 -*-
"""Unit tests for pure functions in brain_ask.py.

Covers looks_like_entity() and _links_in() without model downloads or GPUs.
Addresses issue #4:
- looks_like_entity(): verifies entity gate switches off graph expansion for
  proper nouns, CamelCase, snake_case, known tools, and non-Latin (Cyrillic) names,
  while keeping graph on for themes and acronyms.
- _links_in(): table-driven parsing of wikilinks in markdown files using tmp_path,
  including aliases, anchors, multiple links per line, fenced code blocks, and no links.
"""
import os
import subprocess
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory.brain_ask import looks_like_entity, _links_in  # noqa: E402


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # Known tools and products
        ("obsidian", True),
        ("sqlite", True),
        ("whatsapp", True),
        # Snake_case identifiers
        ("turnstate_hook", True),
        ("my_project", True),
        # CamelCase tools and libraries
        ("NotebookLM", True),
        ("PyTorch", True),
        ("FastAPI", True),
        # Proper nouns and names (single word or two tokens)
        ("Feynman", True),
        ("Turing", True),
        ("Alan Turing", True),
        ("Richard Feynman", True),
        # Proper noun in short query (idx > 0)
        ("notes on Feynman", True),
        ("who is Turing", True),
        # Non-Latin script (Cyrillic entities and names)
        ("Тьюринг", True),
        ("Алан Тьюринг", True),
        ("«Тьюринг»", True),
        ("заметки про Тьюринга", True),
        # Empty / whitespace / None
        ("", False),
        ("   ", False),
        (None, False),
        # Query with > 5 tokens
        ("this is a very long query with too many words", False),
        # Lowercase common-noun phrases / themes (graph stays on)
        ("graph memory", False),
        ("approaches to agent memory", False),
        ("second brain", False),
        # Non-Latin script lowercase themes
        ("векторный поиск", False),
        ("теория графов", False),
        # Bare topic acronyms (uppercase <= 3 chars)
        ("AI", False),
        ("RAG", False),
        ("DAO", False),
        ("РФ", False),
        # Multi-word sentence query where only first word is capitalized
        ("How does graph memory work", False),
    ],
)
def test_looks_like_entity(query, expected):
    assert looks_like_entity(query) is expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        # A file with no links at all
        ("A plain note with no wikilinks inside.", []),
        # A link with an alias
        ("See [[note|display text]] for details.", ["note"]),
        # A link with a heading anchor
        ("Refer to [[note#section]] above.", ["note"]),
        # A link with both heading anchor and alias
        ("Check [[note#section|display text]] here.", ["note"]),
        # A line with two links on it
        ("Two links on one line: [[first]] and [[second]].", ["first", "second"]),
        # Multiple links across lines
        ("Line one [[alpha]].\nLine two [[beta]].", ["alpha", "beta"]),
        # A wikilink inside a fenced code block (backticks) should NOT count
        ("```python\nx = [[code_note]]\n```", []),
        # A wikilink inside a fenced code block (tildes) should NOT count
        ("~~~markdown\n[[ignored_note]]\n~~~", []),
        # Mixed note: links outside code blocks count, links inside code blocks do not
        (
            "Link outside [[valid_note]].\n"
            "```\n"
            "[[inside_code]]\n"
            "```\n"
            "Another outside [[another_valid#anchor|alias]].",
            ["valid_note", "another_valid"],
        ),
        # A wikilink inside inline code should NOT count
        ("Write `[[example]]` to link.", []),
        # Inline code hides its link, the surrounding sentence still counts
        ("Outside [[real]]. Inside `[[example]]` only.", ["real"]),
    ],
)
def test_links_in_content_cases(tmp_path, content, expected):
    note_file = tmp_path / "note.md"
    note_file.write_text(content, encoding="utf-8")
    assert _links_in(note_file) == expected
    from sqlite_graph_memory.brain_ask import links_in_text
    assert links_in_text(content) == expected


def test_links_in_nonexistent_file(tmp_path):
    missing_file = tmp_path / "does_not_exist.md"
    assert _links_in(missing_file) == []


def test_read_for_links_tells_an_empty_note_from_an_unreadable_one(tmp_path):
    """_links_in() returns [] for both, so a caller that must report unreadable notes needs
    None. Bytes that are not UTF-8 are dropped, and the links around them still count."""
    from sqlite_graph_memory.brain_ask import read_for_links
    note = tmp_path / "note.md"
    note.write_bytes(b"")
    assert read_for_links(note) == ""
    assert read_for_links(tmp_path / "does_not_exist.md") is None
    assert read_for_links(tmp_path) is None                 # a folder named like a note
    note.write_bytes(b"caf\xe9 [[real]]")
    assert read_for_links(note) == "caf [[real]]"
    assert _links_in(note) == ["real"]


@pytest.mark.parametrize(
    ("frontmatter", "expected"),
    [
        # Wikilink value -> resolved via WIKILINK_RX, same as a body link.
        ('superseded_by: "[[decision-001]]"', ["decision-001"]),
        # Bare (non-wikilink) value -> returned as-is.
        ('superseded_by: decision-001', ["decision-001"]),
        ('superseded_by: "decision-001"', ["decision-001"]),
        # No superseded_by field at all.
        ('title: "decision-005"', []),
        # Empty quoted value resolves to [].
        ('superseded_by: ""', []),
    ],
)
def test_superseded_links_in_frontmatter_cases(tmp_path, frontmatter, expected):
    from sqlite_graph_memory.brain_ask import _superseded_links_in

    note = tmp_path / "note.md"
    note.write_text("---\n%s\n---\n# body\nUnrelated [[other-note]] link.\n" % frontmatter,
                     encoding="utf-8")
    assert _superseded_links_in(note) == expected


def test_superseded_links_in_no_frontmatter(tmp_path):
    from sqlite_graph_memory.brain_ask import _superseded_links_in

    note = tmp_path / "note.md"
    note.write_text("# body\nNo frontmatter here, just [[a-link]].\n", encoding="utf-8")
    assert _superseded_links_in(note) == []


def test_superseded_links_in_nonexistent_file(tmp_path):
    from sqlite_graph_memory.brain_ask import _superseded_links_in

    missing_file = tmp_path / "does_not_exist.md"
    assert _superseded_links_in(missing_file) == []


def test_expand_1hop_resolves_folder_and_md_suffix_links(tmp_path):
    """Issue #71 audit: expand_1hop resolves [[Sub/c]] and [[c.md]] targets."""
    import numpy as np
    from sqlite_graph_memory.brain_ask import expand_1hop, index_by_basename

    sub = tmp_path / "sub"
    sub.mkdir()
    a_path = tmp_path / "a.md"
    b_path = tmp_path / "b.md"
    c_path = sub / "c.md"
    a_path.write_text("[[Sub/c]]\n", encoding="utf-8")
    b_path.write_text("[[c.md]]\n", encoding="utf-8")
    c_path.write_text("# c\n", encoding="utf-8")

    meta = [
        {"path": str(a_path), "title": "a", "snippet": ""},
        {"path": str(b_path), "title": "b", "snippet": ""},
        {"path": str(c_path), "title": "c", "snippet": ""},
    ]
    sims = np.array([0.9, 0.8, 0.4], dtype="float32")
    by_base = index_by_basename(meta)

    assert expand_1hop(sims, meta, [0], by_base=by_base) == [2]
    assert expand_1hop(sims, meta, [1], by_base=by_base) == [2]


def test_expand_1hop_prefers_exact_vault_relative_path_over_suffix_collision(tmp_path):
    """When both sub/c.md and other/sub/c.md exist, [[sub/c]] resolves to sub/c.md even if other/sub/c.md has higher similarity."""
    import numpy as np
    from sqlite_graph_memory.brain_ask import expand_1hop, index_by_basename

    (tmp_path / "sub").mkdir()
    (tmp_path / "other" / "sub").mkdir(parents=True)
    a_path = tmp_path / "a.md"
    exact_c = tmp_path / "sub" / "c.md"
    nested_c = tmp_path / "other" / "sub" / "c.md"
    a_path.write_text("[[sub/c]]\n", encoding="utf-8")
    exact_c.write_text("# exact c\n", encoding="utf-8")
    nested_c.write_text("# nested c\n", encoding="utf-8")

    meta = [
        {"path": str(a_path), "title": "a", "snippet": ""},
        {"path": str(exact_c), "title": "c", "snippet": ""},
        {"path": str(nested_c), "title": "c", "snippet": ""},
    ]
    sims = np.array([0.9, 0.3, 0.85], dtype="float32")
    by_base = index_by_basename(meta)

    assert expand_1hop(sims, meta, [0], by_base=by_base) == [1]


def test_expand_1hop_single_subfolder_layout_and_precomputed_root(tmp_path, monkeypatch):
    """Pin all-notes-under-one-subfolder resolution and ensure commonpath is not called per link."""
    import numpy as np
    import sqlite_graph_memory.brain_ask as ba

    sub = tmp_path / "sub"
    sub.mkdir(parents=True)
    a_path = sub / "a.md"
    c_path = sub / "c.md"
    a_path.write_text("# a\nSee [[sub/c]].\n", encoding="utf-8")
    c_path.write_text("# c\nTarget.\n", encoding="utf-8")

    meta = [
        {"path": str(a_path), "title": "a", "snippet": ""},
        {"path": str(c_path), "title": "c", "snippet": ""},
    ]
    sims = np.array([0.9, 0.5], dtype="float32")
    by_base = ba.index_by_basename(meta)

    def _forbid_commonpath(_paths):
        raise AssertionError("os.path.commonpath should not run inside expand_1hop when by_base is precomputed")

    monkeypatch.setattr(ba.os.path, "commonpath", _forbid_commonpath)
    assert ba.expand_1hop(sims, meta, [0], by_base=by_base) == [1]


def test_expand_1hop_only_superseded_follows_frontmatter_not_body_links(tmp_path):
    """Issue #93: an entity-gated query ("Project Heron deadline (2025-02-07)") must
    still reach an outdated note's superseded_by replacement at topk=1, while general
    (body) wikilinks stay gated off."""
    import numpy as np
    from sqlite_graph_memory.brain_ask import expand_1hop, index_by_basename, looks_like_entity

    query = "Project Heron deadline (2025-02-07)"
    assert looks_like_entity(query) is True  # exactly the query shape the entity gate fires on

    outdated_path = tmp_path / "decision-005.md"
    replacement_path = tmp_path / "decision-001.md"
    unrelated_path = tmp_path / "unrelated-note.md"
    outdated_path.write_text(
        '---\n'
        'superseded_by: "[[decision-001]]"\n'
        '---\n'
        '# Project Heron deadline (2025-02-07)\n'
        'Outdated. See also [[unrelated-note]].\n',
        encoding="utf-8",
    )
    replacement_path.write_text("# decision-001\nCurrent decision.\n", encoding="utf-8")
    unrelated_path.write_text("# unrelated-note\nNot the replacement.\n", encoding="utf-8")

    meta = [
        {"path": str(outdated_path), "title": "decision-005", "snippet": ""},
        {"path": str(replacement_path), "title": "decision-001", "snippet": ""},
        {"path": str(unrelated_path), "title": "unrelated-note", "snippet": ""},
    ]
    sims = np.array([0.9, 0.5, 0.8], dtype="float32")
    by_base = index_by_basename(meta)
    base_order = [0]  # topk=1: only the outdated note enters the candidate pool

    # Fails on current main: expand_1hop has no only_superseded param at all yet, and
    # the ordinary hop would ALSO pull in unrelated-note via the body wikilink.
    added_full = expand_1hop(sims, meta, base_order, by_base=by_base)
    assert added_full == [1, 2]

    added_superseded_only = expand_1hop(sims, meta, base_order, by_base=by_base, only_superseded=True)
    assert added_superseded_only == [1]  # decision-001 only, never unrelated-note


def test_missing_embedding_index_reports_error_and_exits_nonzero(tmp_path):
    """A missing index must reach CLI callers as an error, not empty results."""
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["BRAIN_INDEX_DIR"] = str(tmp_path / "missing-index")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repo_root / "src"), env.get("PYTHONPATH")])
    )

    result = subprocess.run(
        [sys.executable, "-m", "sqlite_graph_memory.brain_ask", "agent memory"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "need an embedding index" in result.stderr
    assert "index_notes.py first" in result.stderr


def test_parse_pool_flag_and_env_override_without_changing_default():
    from sqlite_graph_memory import brain_ask as ba

    assert ba.TOPK_RETRIEVE == 60
    pool, rest = ba._parse_pool(["--graph", "how does memory work"], env={})
    assert pool is None
    assert rest == ["--graph", "how does memory work"]

    pool, rest = ba._parse_pool(["--pool", "15", "--graph", "how does memory work"], env={})
    assert pool == 15
    assert rest == ["--graph", "how does memory work"]

    pool, rest = ba._parse_pool(["--topk-retrieve=20", "query"], env={"BRAIN_TOPK_RETRIEVE": "15"})
    assert pool == 20
    assert rest == ["query"]

    pool, rest = ba._parse_pool(["query"], env={"BRAIN_TOPK_RETRIEVE": "15"})
    assert pool == 15
    assert rest == ["query"]

    with pytest.raises(SystemExit):
        ba._parse_pool(["--pool", "0"], env={})
    with pytest.raises(SystemExit):
        ba._parse_pool(["--pool", "abc"], env={})
    with pytest.raises(SystemExit):
        ba._parse_pool(["--pool"], env={})


# ------------------------------------------------------------------ issues #132 / #144: 1-hop parent-weight promotion
# With the cross-encoder off (the default since 0.3.7) candidates are ordered by dense
# similarity alone. A note reached only through a [[wikilink]] from a strong hit, sharing no
# words with the query, scores ~0 and sorts last: the hop admitted it and nobody ever saw it.
# The fix lets a neighbour inherit PARENT_WEIGHT (0.5) of its seed's score. These tests pin
# the weight, the formula, and the end-to-end promotion through main() with the rerank off.
import re  # noqa: E402

import numpy as np  # noqa: E402

import sqlite_graph_memory.brain_ask as ba  # noqa: E402

OUZEL_FILLER_SIMS = [0.90, 0.86, 0.82, 0.78, 0.74, 0.70, 0.66, 0.62, 0.58, 0.54, 0.40, 0.36, 0.32]
OUZEL_QUERY = 'ouzel build tooling notes'      # lowercase theme: the entity gate stays open


def _ouzel_vault(tmp_path):
    """Project Ouzel links to tool-cobbleset, which shares no word with the ouzel query.

    meta[0] is the seed (dense 0.95), meta[1..13] thirteen fillers (0.90 down to 0.32) and
    meta[14] the neighbour at exactly 0.0 -- the #132 trap: with the rerank off it sorts
    last, so a pool of twelve or more never shows it. -> (meta, sims)"""
    v = tmp_path / 'vault'
    v.mkdir()
    (v / 'project-ouzel.md').write_text(
        '# Project Ouzel\nThe ouzel build tooling decision. See [[tool-cobbleset]].\n', encoding='utf-8')
    for k in range(1, 14):
        (v / ('filler-%02d.md' % k)).write_text('# filler %02d\nouzel build notes.\n' % k, encoding='utf-8')
    (v / 'tool-cobbleset.md').write_text(
        '# tool-cobbleset\nCobbleset grinds pebbles into kiln mortar.\n', encoding='utf-8')
    paths = ([v / 'project-ouzel.md'] + [v / ('filler-%02d.md' % k) for k in range(1, 14)]
             + [v / 'tool-cobbleset.md'])
    meta = [{'path': str(p), 'title': 'Project Ouzel' if p.stem == 'project-ouzel' else p.stem,
             'snippet': 'snippet of ' + p.stem, 'date': ''} for p in paths]
    sims = np.array([0.95] + OUZEL_FILLER_SIMS + [0.0], dtype='float32')
    return meta, sims


def test_parent_weight_is_pinned_at_one_half():
    """The upstream review of the unmerged #144 objected that 0.5 was asserted, not pinned.
    This is the pin: the constant, the env default and the blend default all agree, and a
    different value is a failing test, not a silent drift."""
    assert ba.PARENT_WEIGHT == 0.5
    assert ba.parent_weight(env={}) == 0.5
    assert ba.parent_weight(env={'BRAIN_PARENT_WEIGHT': ''}) == 0.5
    sims = np.array([0.9, 0.1], dtype='float32')
    assert ba.blend_parent_scores(sims, {1: 0})[1] == pytest.approx(0.45)    # default -> 0.5 x 0.9


@pytest.mark.parametrize(('raw', 'expected'), [('0.25', 0.25), ('0', 0.0), ('1', 1.0), (' 0.75 ', 0.75)])
def test_parent_weight_env_override(raw, expected):
    assert ba.parent_weight(env={'BRAIN_PARENT_WEIGHT': raw}) == expected


@pytest.mark.parametrize('raw', ['abc', '1.5', '-0.1', 'nan', 'inf'])
def test_parent_weight_rejects_anything_outside_zero_to_one(raw):
    with pytest.raises(SystemExit):
        ba.parent_weight(env={'BRAIN_PARENT_WEIGHT': raw})
    with pytest.raises((ValueError, SystemExit)):
        ba.blend_parent_scores(np.array([0.9, 0.1]), {1: 0}, weight=raw)


def test_blend_formula_is_max_of_own_similarity_and_weighted_seed():
    sims = np.array([0.9, 0.1, 0.6, 0.3], dtype='float32')
    out = ba.blend_parent_scores(sims, {1: 0, 2: 0}, weight=0.5)
    assert out[1] == pytest.approx(0.45)             # 0.5 x 0.9 beats its own 0.1
    assert out[2] == pytest.approx(0.6)              # its own 0.6 beats 0.45: a max, not a mean
    assert out[0] == pytest.approx(0.9) and out[3] == pytest.approx(0.3)     # untouched
    assert sims.tolist() == pytest.approx([0.9, 0.1, 0.6, 0.3])            # input never mutated
    # The weight is load-bearing: perturb it and the inherited score moves with it.
    assert ba.blend_parent_scores(sims, {1: 0}, weight=0.25)[1] == pytest.approx(0.225)
    assert ba.blend_parent_scores(sims, {1: 0}, weight=0.75)[1] == pytest.approx(0.675)
    assert ba.blend_parent_scores(sims, {1: 0}, weight=0.0).tolist() == pytest.approx(sims.tolist())
    assert ba.lifted_by_hop({1: 0, 2: 0}, sims, out) == {1}


def test_expand_1hop_records_the_seed_of_every_resolved_neighbour(tmp_path):
    """Admitted or already in the pool, a resolved neighbour gets its seed recorded on the
    returned list, keeping the first (best-ranked) seed. The list itself is what it always
    was, so `base + added`, len() and set() in every caller are unchanged."""
    meta, sims = _ouzel_vault(tmp_path)
    added = ba.expand_1hop(sims, meta, [0])
    assert added == [14] and isinstance(added, list)        # outside the pool: admitted
    assert added.parents == {14: 0}
    added = ba.expand_1hop(sims, meta, [0, 14])
    assert added == []                                      # in the pool: not re-admitted
    assert added.parents == {14: 0}                         # but its seed is still recorded
    assert [0] + added == [0] and len(added) == 0 and set(added) == set()


def test_expand_1hop_failure_returns_no_parents_either(tmp_path):
    """Crash-safety contract: the degraded call is vector-only, with no half-built lifts."""
    meta, _ = _ouzel_vault(tmp_path)
    added = ba.expand_1hop(None, meta, [0])          # sims=None blows up inside the hop
    assert added == [] and added.parents == {}


@pytest.mark.parametrize(('topk', 'admitted'), [(12, True), (60, False)])
def test_zero_overlap_neighbour_enters_the_top12_without_rerank(tmp_path, topk, admitted):
    """topk=12: the neighbour is outside the dense pool and the hop admits it. topk=60 (the
    default): the whole 15-note vault is already in the pool, the hop admits nothing, and
    only the recorded parent lifts it. Either way it lands at rank 12 with weight 0.5, rank 7
    at 0.75 and stays out at 0.25 -- the rank pins the weight. Weight 0 is the dense order
    the pre-fix pipeline produced: rank 13 or 15, never shown."""
    meta, sims = _ouzel_vault(tmp_path)
    cobbleset = 14
    base = ba.retrieve_candidates(sims, meta, topk=topk)
    added = ba.expand_1hop(sims, meta, base)
    parents = added.parents
    assert (cobbleset in added) is admitted
    assert parents == {cobbleset: 0}

    def rank_at(weight):
        scores = ba.blend_parent_scores(sims, parents, weight=weight)
        scored = ba.rerank_candidates(None, OUZEL_QUERY, base + added, meta, topn=None, sims=scores)
        return [i for i, _ in scored].index(cobbleset) + 1

    assert rank_at(0.0) == (13 if admitted else 15)
    assert rank_at(0.5) == 12
    assert rank_at(0.75) == 7
    assert rank_at(0.25) == (13 if admitted else 15)


def _run_main(monkeypatch, tmp_path, meta, sims, argv):
    """Drive brain_ask.main() over a stand-in index and encoder: no model, no network, rerank
    off. emb @ [1, 0] reproduces `sims`, so the dense order is exactly the one given."""
    emb = np.zeros((len(sims), 2), dtype='float32')
    emb[:, 0] = sims

    class _Encoder:
        def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
            return np.array([[1.0, 0.0]] * len(texts), dtype='float32')

    marker = tmp_path / 'index' / '_brain_e5.npy'
    marker.parent.mkdir(exist_ok=True)
    marker.write_bytes(b'')
    answer = tmp_path / 'answer.txt'
    monkeypatch.setattr(ba, 'EMB', marker)
    monkeypatch.setattr(ba, 'AB_DB', tmp_path / 'turnstate.db')
    monkeypatch.setattr(ba, 'load_index', lambda *a, **k: (emb, meta))
    monkeypatch.setattr(ba, 'load_encoder', lambda *a, **k: _Encoder())
    monkeypatch.setattr(ba, 'load_reranker', lambda *a, **k: pytest.fail('the rerank must stay off'))
    monkeypatch.setattr(ba, 'pick_device', lambda: 'cpu')
    monkeypatch.setenv('BRAIN_ANSWER_OUT', str(answer))
    monkeypatch.setenv('SGM_NO_STAR_PROMPT', '1')
    for var in ('SGM_RERANK', 'SGM_PPR', 'BRAIN_TOPK_RETRIEVE', 'BRAIN_PARENT_WEIGHT', 'BRAIN_AB_JSON'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, 'argv', ['sgm-ask'] + list(argv))
    ba.main()
    return answer.read_text(encoding='utf-8')


RANKED_LINE_RX = re.compile(r'^\s*(\d+)\. \[rr=\s*([-\d.]+)\] \[[^\]]*\] (.*?)( \+graph)?$')


def _ranked_rows(text):
    """[(rank, title, via_graph)] from the answer file `sgm-ask --graph` writes."""
    rows = []
    for line in text.splitlines():
        m = RANKED_LINE_RX.match(line)
        if m:
            rows.append((int(m.group(1)), m.group(3), bool(m.group(4))))
    return rows


@pytest.mark.parametrize('pool', [[], ['--pool', '12']], ids=['pool-60-default', 'pool-12'])
def test_sgm_ask_graph_promotes_a_zero_overlap_neighbour_into_the_top12(tmp_path, monkeypatch, pool):
    """The #132 trap end to end through main(), rerank off. Default pool: the neighbour is
    already in the pool at 0.0 and only the parent lift moves it. --pool 12: the hop admits
    it, then the lift ranks it. Before the fix both runs listed twelve notes and no
    tool-cobbleset at all."""
    meta, sims = _ouzel_vault(tmp_path)
    rows = _ranked_rows(_run_main(monkeypatch, tmp_path, meta, sims, pool + ['--graph', OUZEL_QUERY]))
    assert len(rows) == 12
    assert rows[0] == (1, 'Project Ouzel', False)          # the seed still leads: 0.95 > 0.5 x 0.95
    assert rows[11] == (12, 'tool-cobbleset', True)        # the neighbour, marked +graph
    assert 'filler-11' not in [t for _, t, _ in rows]      # the 0.40 filler it displaced


def test_sgm_ask_ab_keeps_the_direct_arm_dense_and_promotes_through_the_associative_arm(tmp_path, monkeypatch):
    """--ab is the honest comparison: DIRECT ranks the dense pool by raw similarity and must
    not change; ASSOCIATIVE shows the neighbour at rank 12 as a +graph promotion, and the
    header counts it. Before the fix the header read 'promoted 0 new notes'."""
    meta, sims = _ouzel_vault(tmp_path)
    text = _run_main(monkeypatch, tmp_path, meta, sims, ['--ab', OUZEL_QUERY])
    direct, associative = text.split('--- ASSOCIATIVE memory (vector+graph) ---')
    assert 'Associative promoted 1 new notes into top-12, 1 of them via graph' in direct
    assert 'tool-cobbleset' not in direct
    assert re.search(r'^ ?1\. \[\s*0\.95\] Project Ouzel$', direct, re.M)
    assert re.search(r'^12\. \[\s*0\.40\] filler-11$', direct, re.M)              # dense arm untouched
    assert re.search(r'^12\. \[\s*0\.4[78]\] tool-cobbleset  <== \+graph$', associative, re.M)
    assert 'filler-11' not in associative


def test_entity_gate_lifts_only_the_superseded_by_target(tmp_path, monkeypatch):
    """Issue #93 meets #132: 'Project Heron deadline' trips the entity gate, so general links
    stay off -- the outdated note's body link to unrelated-note must NOT be lifted -- while
    its frontmatter superseded_by target is followed AND inherits half its score, so the
    replacement reaches rank 12 instead of sitting at 0.0 behind everything."""
    v = tmp_path / 'vault'
    v.mkdir()
    (v / 'decision-005.md').write_text(
        '---\nsuperseded_by: "[[decision-001]]"\n---\n# Project Heron deadline\n'
        'Outdated. See also [[unrelated-note]].\n', encoding='utf-8')
    (v / 'decision-001.md').write_text('# decision-001\nThe current decision.\n', encoding='utf-8')
    (v / 'unrelated-note.md').write_text('# unrelated-note\nNot the replacement.\n', encoding='utf-8')
    filler_sims = [0.85, 0.81, 0.77, 0.73, 0.69, 0.65, 0.61, 0.57, 0.53, 0.50]
    for k in range(1, 11):
        (v / ('filler-%02d.md' % k)).write_text('# filler %02d\n' % k, encoding='utf-8')
    paths = ([v / 'decision-005.md'] + [v / ('filler-%02d.md' % k) for k in range(1, 11)]
             + [v / 'unrelated-note.md', v / 'decision-001.md'])
    meta = [{'path': str(p), 'title': p.stem, 'snippet': 's', 'date': ''} for p in paths]
    sims = np.array([0.9] + filler_sims + [0.30, 0.0], dtype='float32')
    assert ba.looks_like_entity('Project Heron deadline') is True

    rows = _ranked_rows(_run_main(monkeypatch, tmp_path, meta, sims, ['--graph', 'Project Heron deadline']))
    assert len(rows) == 12
    assert rows[0] == (1, 'decision-005', False)
    assert rows[11] == (12, 'decision-001', True)       # 0.5 x 0.9 = 0.45 beats unrelated-note's 0.30
    assert 'unrelated-note' not in [t for _, t, _ in rows]   # the body link stayed gated: never lifted
