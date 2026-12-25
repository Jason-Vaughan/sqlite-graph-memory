# -*- coding: utf-8 -*-
"""Lexical-trap lineage proof: where `superseded_by` beats a pure lexical ranker, and where it does not.

The committed bench vault does not separate the two: on its ten `temporal` questions the
`bm25`, `sqlite-fts5` and `tangleclaw-style` rows all score Recall@5 1.00 and answer 1.00
(see `test_committed_bench_vault_is_not_a_lexical_trap`), because the current decision note
is the only one that contains the word `current`, so plain term matching already finds it.

This file builds the adversarial case that the committed vault lacks: an outdated decision
note that calls its own deadline "current" (it was, when written) and repeats every content
word of the question at least three times as often as its replacement does. BM25 and FTS5
`bm25()` then rank the superseded note first and the extractive answer comes from it, which
is the wrong deadline. The `tangleclaw-style` row reads the same notes, ranks them with the
same lexical scores, and gets the right deadline for one reason only: the frontmatter
`status: superseded` / `superseded_by: "[[...]]"` lineage promotes the replacement
(`test_frontmatter_lineage_is_the_only_difference` removes those two lines and watches the
answer go wrong again).

The same vault is then pushed through `brain_ask.py`'s own pipeline functions with synthetic
dense scores: the entity gate fires on "Project Heron deadline", general wikilink expansion is
off, and `expand_1hop(..., only_superseded=True)` still admits the replacement at topk=1
(issue #93). That admission is recall, not promotion: `rerank_candidates()` keeps dense
order, so the replacement enters the top-12 without passing the outdated note. The test pins
that as the current contract rather than hiding it.

Remaining edge cases are pinned honestly instead of papered over:
  * a two-step supersession chain is followed one hop only (strict xfail: the test turns red
    the day the adapter follows the chain, so the marker gets removed deliberately);
  * a `superseded_by` target that is not in the vault never crashes and never promotes, so the
    answer falls back to the lexical (wrong) one;
  * a question with a past-time cue ("originally") is deliberately NOT resolved, and all three
    rows agree on the original decision.

Zero network, zero model download, no real notes: every note here is synthetic, written into
`tmp_path`, and the people, projects and dates are invented.

RED-FIRST: `LINEAGE_MUTANT=1 python -m pytest tests/test_lexical_trap_lineage.py` MUST fail.
The flag erases the lineage the code under test relies on (the adapter's `notes_meta` rows and
`brain_ask._superseded_links_in`), so every assertion that credits `superseded_by` goes red.
A suite that stayed green under it would be measuring the fixture, not the lineage.
"""
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'bench'))
sys.path.insert(0, str(ROOT / 'eval'))

import bench_core as bc  # noqa: E402
from run_eval import mrr_at, recall_at  # noqa: E402
from sqlite_graph_memory import brain_ask as ba  # noqa: E402

MUTANT = os.environ.get('LINEAGE_MUTANT') == '1'

OLD = 'decision-2025-02-07-heron-deadline'      # superseded, lexically loud
MID = 'decision-2025-05-01-heron-deadline'      # only in the chain variant
NEW = 'decision-2025-08-16-heron-deadline'      # current, lexically quiet
DISTRACTORS = ('project-heron', 'meeting-2025-03-12', 'person-marit-quintanar', 'person-ulrik-asturias')

CURRENT_Q = 'What is the current deadline for Project Heron?'
ORIGINAL_Q = 'What deadline was originally set for Project Heron?'
CURRENT_ANSWER = '4 November 2027'
ORIGINAL_ANSWER = '7 May 2026'
MID_ANSWER = '1 September 2026'
ENTITY_Q = 'Project Heron deadline'             # the shape the entity gate fires on

TERM_RX = re.compile(r'[a-z0-9]+')              # the adapters' own tokenizer
CONTENT_TERMS = ('current', 'deadline', 'project', 'heron')


# ------------------------------------------------------------------ the synthetic trap vault
def _note(title, kind, date, body, extra=None):
    fm = ['---', 'title: "%s"' % title, 'type: %s' % kind, 'date: %s' % date, 'synthetic: true']
    for k, v in (extra or {}).items():
        fm.append('%s: %s' % (k, v))
    fm.append('---')
    return '\n'.join(fm) + '\n\n# %s\n\n%s\n' % (title, body)


def write_trap_vault(folder, chain=False, dangling=False):
    """A flat folder of synthetic markdown notes. The outdated decision repeats every content
    word of CURRENT_Q at least 3x as often as its replacement and calls its deadline current."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = MID if chain else ('decision-9999-01-01-missing' if dangling else NEW)
    old_body = (
        'On 7 February 2025, the steering group set the deadline for [[project-heron|Project Heron]] to 7 May 2026.\n\n'
        'The current deadline for Project Heron is therefore 7 May 2026. '
        'Project Heron deadline: 7 May 2026 is the current deadline, and the Project Heron team plans around it. '
        'Reminder: the current Project Heron deadline, 7 May 2026, is firm.\n\n'
        'Project Heron deadline checklist: the Project Heron deadline is reviewed monthly, the Project Heron deadline '
        'is on the project board, and the project deadline for Heron is in the team calendar. '
        'Agenda item: Project Heron deadline review; the Project Heron deadline stays 7 May 2026.\n\n'
        'Present: [[person-marit-quintanar|Marit Quintanar]], [[person-ulrik-asturias|Ulrik Asturias]].'
    )
    (folder / (OLD + '.md')).write_text(
        _note('Project Heron deadline (2025-02-07)', 'decision', '2025-02-07', old_body,
              {'status': 'superseded', 'superseded_by': '"[[%s]]"' % target}), encoding='utf-8')
    if chain:
        (folder / (MID + '.md')).write_text(
            _note('Project Heron deadline (2025-05-01)', 'decision', '2025-05-01',
                  'On 1 May 2025, the steering group moved the deadline for [[project-heron|Project Heron]] to '
                  '1 September 2026, replacing [[%s|the earlier decision]].' % OLD,
                  {'status': 'superseded', 'superseded_by': '"[[%s]]"' % NEW}), encoding='utf-8')
    (folder / (NEW + '.md')).write_text(
        _note('Project Heron deadline (2025-08-16)', 'decision', '2025-08-16',
              'On 16 August 2025, the steering group moved the deadline for [[project-heron|Project Heron]] to '
              '4 November 2027, replacing [[%s|the earlier decision]].\n\n'
              'Present: [[person-marit-quintanar|Marit Quintanar]], [[person-ulrik-asturias|Ulrik Asturias]].' % OLD,
              {'status': 'current'}), encoding='utf-8')
    (folder / 'project-heron.md').write_text(
        _note('Project Heron', 'project', '2024-11-01',
              'Project Heron builds a tide model for the harbour simulator. Decisions: [[%s]], [[%s]].' % (OLD, NEW)),
        encoding='utf-8')
    (folder / 'meeting-2025-03-12.md').write_text(
        _note('Meeting 2025-03-12', 'meeting', '2025-03-12',
              '- Marit Quintanar raised concerns about the Project Heron timeline.\n'
              '- Agreed to revisit backpressure next week.'), encoding='utf-8')
    (folder / 'person-marit-quintanar.md').write_text(
        _note('Marit Quintanar', 'person', '2024-01-01',
              'Marit Quintanar joined the lab in 2019 and works on [[project-heron|Project Heron]].'), encoding='utf-8')
    (folder / 'person-ulrik-asturias.md').write_text(
        _note('Ulrik Asturias', 'person', '2024-01-01', 'Ulrik Asturias joined the lab in 2021.'), encoding='utf-8')
    return folder


def _questions():
    return [
        {'id': 'trap-current', 'cls': 'temporal', 'answers': [CURRENT_ANSWER], 'support': [NEW],
         'evidence': ['moved the deadline for Project Heron to 4 November 2027'], 'question': CURRENT_Q},
        {'id': 'trap-original', 'cls': 'temporal', 'answers': [ORIGINAL_ANSWER], 'support': [OLD],
         'evidence': ['set the deadline for Project Heron to 7 May 2026'], 'question': ORIGINAL_Q},
    ]


@pytest.fixture
def trap_vault(tmp_path):
    return write_trap_vault(tmp_path / 'vault')


# ------------------------------------------------------------------ bench adapters, loaded like run.py loads them
def _load_adapter(filename):
    path = ROOT / 'bench' / 'adapters' / filename
    spec = importlib.util.spec_from_file_location('lexical_trap_' + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(filename, vault, work_dir):
    """Build the adapter over the vault the way bench/run.py does: setup(vault_dir, work_dir)."""
    mod = _load_adapter(filename)
    adapter = mod.make()
    work_dir.mkdir(parents=True, exist_ok=True)
    adapter.setup(vault, work_dir)
    if MUTANT and filename == 'tangleclaw.py':
        # RED-FIRST mutant: forget every note's status / superseded_by. Lexical scores untouched.
        # Only this adapter reads lineage. If it renames meta_map, fail here: a mutant that
        # silently stops biting would leave the suite green for the wrong reason.
        assert hasattr(adapter, 'meta_map'), 'tangleclaw.py has no meta_map: update the LINEAGE_MUTANT switch'
        adapter.meta_map = {k: ('', '') for k in adapter.meta_map}
    return mod, adapter


def _ask(filename, vault, tmp_path, question):
    _, adapter = _setup(filename, vault, tmp_path / ('work-' + Path(filename).stem))
    return adapter.ask(question)


@pytest.fixture(autouse=True)
def _brain_ask_mutant(monkeypatch):
    if MUTANT:
        # RED-FIRST mutant: brain_ask stops reading superseded_by from frontmatter.
        monkeypatch.setattr(ba, '_superseded_links_in', lambda path: [])


# ------------------------------------------------------------------ the fixture really is a trap
def test_fixture_is_a_lexical_trap_by_construction(trap_vault):
    """Every content word of CURRENT_Q occurs >= 3x as often in the superseded note as in the
    replacement, counted the way bm25.py and tangleclaw.py count (whole file, [a-z0-9]+)."""
    mod = _load_adapter('tangleclaw.py')
    old = (trap_vault / (OLD + '.md')).read_text(encoding='utf-8')
    new = (trap_vault / (NEW + '.md')).read_text(encoding='utf-8')
    old_tf = {t: TERM_RX.findall(old.lower()).count(t) for t in CONTENT_TERMS}
    new_tf = {t: TERM_RX.findall(new.lower()).count(t) for t in CONTENT_TERMS}
    for t in CONTENT_TERMS:
        assert old_tf[t] >= 3 * new_tf[t] >= 3, (t, old_tf, new_tf)
    fm = mod.parse_frontmatter(old)
    assert fm['status'] == 'superseded'
    assert fm['superseded_by'] == '[[%s]]' % NEW
    assert mod.parse_frontmatter(new)['status'] == 'current'
    assert len(list(trap_vault.glob('*.md'))) == 2 + len(DISTRACTORS)


def test_committed_bench_vault_is_not_a_lexical_trap():
    """On bench/vault the three lexical rows already solve every temporal question, so the
    committed numbers cannot show what lineage adds. This file supplies the case they lack."""
    for name in ('bm25', 'sqlite-fts5', 'tangleclaw-style'):
        res = json.loads((ROOT / 'bench' / 'results' / (name + '.json')).read_text(encoding='utf-8'))
        temporal = res['metrics']['by_class']['temporal']
        assert temporal['recall@5'] == 1.0 and temporal['answer_acc'] == 1.0, (name, temporal)


# ------------------------------------------------------------------ bench adapters on the trap
@pytest.mark.parametrize('filename', ['bm25.py', 'sqlite_fts5.py'])
def test_pure_lexical_rankers_pick_the_superseded_note(filename, trap_vault, tmp_path):
    """Retrieval looks fine (the right note is in the top 5) and the answer is still wrong:
    the extractive floor reads the top note, and the top note is the outdated one."""
    out = _ask(filename, trap_vault, tmp_path, CURRENT_Q)
    assert out['retrieved'][:2] == [OLD, NEW]
    assert ORIGINAL_ANSWER in out['answer'] and CURRENT_ANSWER not in out['answer']
    v = bc.score_one(_questions()[0], out, bc.load_vault(trap_vault))
    assert v['recall@5'] == 1.0 and v['answer_ok'] is False and v['citation_verbatim'] is False


def test_lineage_promotes_the_replacement_and_answers_current(trap_vault, tmp_path):
    """Same notes, same lexical scores, one difference: the frontmatter lineage puts the
    `superseded_by` target ahead of the superseded note, so the floor reads the current one."""
    out = _ask('tangleclaw.py', trap_vault, tmp_path, CURRENT_Q)
    assert out['retrieved'][:2] == [NEW, OLD]
    assert CURRENT_ANSWER in out['answer']
    assert out['citations'] == [{'note': NEW, 'quote': out['answer']}]
    v = bc.score_one(_questions()[0], out, bc.load_vault(trap_vault))
    assert v['recall@5'] == 1.0 and v['answer_ok'] is True and v['citation_verbatim'] is True


def test_frontmatter_lineage_is_the_only_difference(trap_vault, tmp_path):
    """Delete the two lineage lines from the outdated note and tangleclaw-style gives the same
    wrong answer as FTS5: nothing else in the adapter knows which decision is current. Only the
    order of the two decisions is pinned: a linked note (the project page) may rank between them."""
    stripped = tmp_path / 'stripped'
    stripped.mkdir()
    for p in trap_vault.glob('*.md'):
        text = p.read_text(encoding='utf-8')
        if p.stem == OLD:
            text = re.sub(r'(?m)^(status|superseded_by):.*\n', '', text)
            assert 'superseded' not in text
        (stripped / p.name).write_text(text, encoding='utf-8')
    out = _ask('tangleclaw.py', stripped, tmp_path, CURRENT_Q)
    retrieved = out['retrieved']
    assert NEW in retrieved[:5] and retrieved.index(OLD) < retrieved.index(NEW)
    assert ORIGINAL_ANSWER in out['answer'] and CURRENT_ANSWER not in out['answer']


@pytest.mark.parametrize('filename', ['bm25.py', 'sqlite_fts5.py', 'tangleclaw.py'])
def test_past_cue_question_keeps_the_original_decision(filename, trap_vault, tmp_path):
    """"originally" is a past-time cue: the lineage must NOT replace the old decision here,
    and all three rows agree on it."""
    out = _ask(filename, trap_vault, tmp_path, ORIGINAL_Q)
    assert out['retrieved'][0] == OLD
    assert ORIGINAL_ANSWER in out['answer']
    assert bc.score_one(_questions()[1], out, bc.load_vault(trap_vault))['answer_ok'] is True


def test_bench_harness_aggregates_the_trap_as_run_py_would(trap_vault, tmp_path):
    """Through bench_core.score, the exact aggregation run.py writes into results/*.json:
    lineage answers both temporal questions, the lexical rows answer only the past one."""
    questions = _questions()
    vault = bc.load_vault(trap_vault)
    got = {}
    for filename in ('bm25.py', 'sqlite_fts5.py', 'tangleclaw.py'):
        _, adapter = _setup(filename, trap_vault, tmp_path / ('agg-' + Path(filename).stem))
        per_q = []
        for q in questions:
            out = adapter.ask(q['question'])
            per_q.append({'id': q['id'], 'retrieved': out['retrieved'][:bc.MAX_RETRIEVED],
                          'answer': out['answer'], 'citations': out['citations'][:bc.MAX_CITATIONS]})
        got[filename] = bc.score(questions, per_q, vault)['by_class']['temporal']
    assert got['tangleclaw.py']['answer_acc'] == 1.0
    assert got['bm25.py']['answer_acc'] == 0.5 and got['sqlite_fts5.py']['answer_acc'] == 0.5
    assert all(m['recall@5'] == 1.0 for m in got.values())      # retrieval never was the problem
    assert all(m['citation_faithful'] == 1.0 for m in got.values())


# ------------------------------------------------------------------ remaining edge cases, pinned
@pytest.mark.xfail(strict=True, reason='the adapter follows superseded_by one hop: a chain '
                                       'old -> mid -> current promotes mid, not current')
def test_supersession_chain_resolves_to_the_current_decision(tmp_path):
    vault = write_trap_vault(tmp_path / 'chain', chain=True)
    out = _ask('tangleclaw.py', vault, tmp_path, CURRENT_Q)
    assert out['retrieved'][0] == NEW and CURRENT_ANSWER in out['answer']


def test_supersession_chain_is_followed_one_hop_only(tmp_path):
    """What actually happens on a chain today, so the limitation is visible, not hidden: the
    ranking promotes the middle decision, not the current one. The quoted answer depends on the
    adapter version: v1 reads the top note (the middle deadline); v2 drops every superseded note
    from the answer pool, so it quotes the current one. Neither may quote the original deadline."""
    vault = write_trap_vault(tmp_path / 'chain', chain=True)
    out = _ask('tangleclaw.py', vault, tmp_path, CURRENT_Q)
    if MUTANT:
        pytest.skip('documents lineage behaviour; meaningless with the lineage erased')
    retrieved = out['retrieved']
    assert retrieved[0] == MID and retrieved.index(OLD) < retrieved.index(NEW)
    assert (MID_ANSWER in out['answer']) != (CURRENT_ANSWER in out['answer'])
    assert ORIGINAL_ANSWER not in out['answer']


def test_dangling_superseded_by_never_crashes_and_never_promotes(tmp_path):
    """A target that is not in the vault is ignored: the outdated note stays ahead of the
    current one, so the answer is the outdated one. No exception, no empty result."""
    vault = write_trap_vault(tmp_path / 'dangling', dangling=True)
    out = _ask('tangleclaw.py', vault, tmp_path, CURRENT_Q)
    retrieved = out['retrieved']
    assert NEW in retrieved[:5] and retrieved.index(OLD) < retrieved.index(NEW)
    assert ORIGINAL_ANSWER in out['answer']


# ------------------------------------------------------------------ brain_ask.py: the same vault, the agent's own pipeline functions
def _meta_and_sims(vault, scores):
    """Index metadata as sgm-index writes it (one chunk per note) plus synthetic dense scores.
    The scores mimic the trap: the loud outdated note is the dense top hit too."""
    stems = sorted(p.stem for p in vault.glob('*.md'))
    meta = [{'path': str(vault / (s + '.md')), 'title': s, 'snippet': '', 'date': ''} for s in stems]
    sims = np.array([scores.get(s, 0.05) for s in stems], dtype='float32')
    return meta, sims, {s: i for i, s in enumerate(stems)}


def test_brain_ask_follows_superseded_by_even_when_the_entity_gate_fires(trap_vault):
    """Issue #93 contract: "Project Heron deadline" trips looks_like_entity, so general wikilink
    expansion is off, yet at topk=1 the replacement still enters the candidate set, and only
    the replacement: not the project page or the people the outdated note also links to."""
    assert ba.looks_like_entity(ENTITY_Q) is True
    meta, sims, idx = _meta_and_sims(trap_vault, {OLD: 0.91, NEW: 0.40, 'project-heron': 0.62})
    by_base = ba.index_by_basename(meta)
    base = ba.retrieve_candidates(sims, meta, topk=1)
    assert base == [idx[OLD]]
    assert ba.expand_1hop(sims, meta, base, by_base=by_base, only_superseded=True) == [idx[NEW]]
    full = ba.expand_1hop(sims, meta, base, by_base=by_base)
    assert idx[NEW] in full and idx['project-heron'] in full and len(full) > 1   # what the gate suppresses


def test_brain_ask_lineage_widens_recall_but_keeps_dense_order(trap_vault):
    """Admission, not promotion: rerank_candidates() with no cross-encoder keeps dense order,
    so the replacement reaches the top-12 (Recall@12 1.0) behind the louder outdated note
    (MRR 0.5). Demoting superseded notes is the home pipeline's flag, not this package."""
    meta, sims, idx = _meta_and_sims(trap_vault, {OLD: 0.91, NEW: 0.40, 'project-heron': 0.62})
    by_base = ba.index_by_basename(meta)
    base = ba.retrieve_candidates(sims, meta, topk=1)
    added = ba.expand_1hop(sims, meta, base, by_base=by_base, only_superseded=True)
    ranked = [Path(meta[i]['path']).stem for i, _ in ba.rerank_candidates(None, ENTITY_Q, base + added, meta, sims=sims)]
    assert ranked == [OLD, NEW]
    assert recall_at(ranked, [NEW], k=12) == 1.0
    assert mrr_at(ranked, [NEW]) == 0.5
    assert recall_at([Path(meta[i]['path']).stem for i in base], [NEW], k=12) == 0.0   # without the lineage


@pytest.mark.parametrize('spelling', ['[[{new}]]', '"[[{new}]]"', '[[{new}.md]]', '[[{new}|the newer decision]]', '{new}'])
def test_brain_ask_resolves_every_superseded_by_spelling(trap_vault, spelling):
    """Quoted or bare, with .md, with an alias: the frontmatter value resolves to the same note."""
    old_path = trap_vault / (OLD + '.md')
    text = old_path.read_text(encoding='utf-8')
    text = re.sub(r'(?m)^superseded_by:.*$', 'superseded_by: ' + spelling.format(new=NEW), text)
    old_path.write_text(text, encoding='utf-8')
    meta, sims, idx = _meta_and_sims(trap_vault, {OLD: 0.91, NEW: 0.40})
    assert ba.expand_1hop(sims, meta, [idx[OLD]], by_base=ba.index_by_basename(meta), only_superseded=True) == [idx[NEW]]


def test_brain_ask_dangling_superseded_by_is_crash_safe(tmp_path):
    """expand_1hop's contract: any failure or miss degrades to vector-only, never an exception."""
    vault = write_trap_vault(tmp_path / 'dangling', dangling=True)
    meta, sims, idx = _meta_and_sims(vault, {OLD: 0.91, NEW: 0.40})
    assert ba.expand_1hop(sims, meta, [idx[OLD]], by_base=ba.index_by_basename(meta), only_superseded=True) == []
