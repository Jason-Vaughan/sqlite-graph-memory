# -*- coding: utf-8 -*-
"""What the eval measures, and proof that the measurement itself can fail.

Two things are tested here:

1. the metrics (`recall_at` / `mrr_at` / `ndcg_at`) against hand-computed values;
2. the gold builder — that questions come out of the right notes, that `[[links]]` become
   the `bridge` answers, that `superseded_by` becomes `temporal`, and that a note missing
   from the index never becomes a gold answer (it would be unreachable by construction,
   so it would measure the indexer, not retrieval).

RED-FIRST: run the suite with EVAL_MUTANT=1 and it MUST fail — that flag makes nDCG
return a perfect 1.000 for everything. A green suite under a broken metric would mean
these tests never touched the metric at all.

No model download, no network: everything here is file work and arithmetic.
"""
import csv
import json
import pickle
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'eval'))

from build_gold import (build_gold, first_paragraph, indexed_stems,  # noqa: E402
                        lang_of, read_notes)
from run_eval import mrr_at, ndcg_at, recall_at, SMALL_N  # noqa: E402
import run_ablation  # noqa: E402
import run_eval  # noqa: E402
from run_ablation import (DEFAULT_GRID, format_markdown, low_n_warnings,  # noqa: E402
                          parse_grid, score_grid, summarize_grid, write_csv)

PARA = ('This paragraph is long enough to be treated as a real question by the gold builder, '
        'which skips fragments shorter than a hundred characters.')


# ------------------------------------------------------------------ metrics
def test_recall_counts_gold_notes_in_top_k():
    assert recall_at(['a', 'b', 'c'], ['b']) == 1.0
    assert recall_at(['a', 'b', 'c'], ['z']) == 0.0
    assert recall_at(['a', 'b'], ['a', 'z']) == 0.5


def test_recall_respects_the_cutoff():
    ranked = ['x'] * 12 + ['gold']
    assert recall_at(ranked, ['gold'], k=12) == 0.0
    assert recall_at(ranked, ['gold'], k=13) == 1.0


def test_mrr_is_one_over_the_first_hit_rank():
    assert mrr_at(['b', 'a'], ['b']) == 1.0
    assert mrr_at(['a', 'b'], ['b']) == 0.5
    assert mrr_at(['a', 'b'], ['z']) == 0.0


def test_ndcg_is_perfect_only_when_gold_is_first():
    assert ndcg_at(['b'], ['b']) == 1.0
    assert ndcg_at(['b', 'a'], ['b']) > ndcg_at(['a', 'b'], ['b'])


def test_ndcg_is_zero_when_nothing_relevant_was_retrieved():
    # This is the assertion EVAL_MUTANT=1 breaks: the mutant returns 1.0 here.
    assert ndcg_at(['a', 'b', 'c'], ['z']) == 0.0


def test_ndcg_never_exceeds_one_when_a_name_is_retrieved_twice():
    """Found by an external review panel, reproduced at nDCG = 1.63 on live code.

    Wikilinks address notes by filename, so two notes sharing a filename put the same name in
    the ranking twice. DCG used to count both while IDCG counted the gold set once.
    """
    assert ndcg_at(['foo', 'foo'], ['foo']) == 1.0
    assert ndcg_at(['a', 'foo', 'foo'], ['foo']) <= 1.0
    assert ndcg_at(['foo', 'foo', 'bar'], ['foo', 'bar']) <= 1.0


def test_a_duplicate_hit_is_worth_no_more_than_a_single_one():
    assert ndcg_at(['x', 'foo', 'foo'], ['foo']) == ndcg_at(['x', 'foo', 'zzz'], ['foo'])


def test_lang_split_separates_a_bilingual_vault():
    assert lang_of('как измерить recall') == 'ru'
    assert lang_of('how to measure recall') == 'en'


def test_first_paragraph_skips_headings_tables_and_short_fragments():
    body = '# Heading\n\nshort\n\n| a | b |\n\n' + PARA
    assert first_paragraph(body) == PARA


# ------------------------------------------------------------------ gold builder
def _vault(tmp_path):
    """A tiny vault: two linked notes, one superseded note, one note left out of the index."""
    (tmp_path / 'alpha.md').write_text(
        '---\ntitle: "Alpha the first note"\n---\n\n' + PARA +
        '\n\nSee [[beta]] and [[gamma]] for the rest.\n', encoding='utf-8')
    (tmp_path / 'beta.md').write_text('---\ntitle: "Beta the second note"\n---\n\n' + PARA + '\n',
                                      encoding='utf-8')
    (tmp_path / 'gamma.md').write_text('# Gamma the third note\n\n' + PARA + '\n', encoding='utf-8')
    (tmp_path / 'old-rule.md').write_text(
        '---\ntitle: "Old rule about backups"\nsuperseded_by: "[[beta]]"\n---\n\n' + PARA + '\n',
        encoding='utf-8')
    (tmp_path / 'not-indexed.md').write_text('---\ntitle: "Never indexed"\n---\n\n' + PARA + '\n',
                                             encoding='utf-8')
    return tmp_path


INDEXED = {'alpha', 'beta', 'gamma', 'old-rule'}     # note: 'not-indexed' deliberately absent


def test_every_class_is_built_from_the_right_note(tmp_path):
    gold = build_gold(read_notes(_vault(tmp_path), INDEXED), n_per_class=10, seed=1)
    by_cls = {}
    for g in gold:
        by_cls.setdefault(g['cls'], []).append(g)

    title_alpha = next(g for g in by_cls['title'] if g['src'] == 'alpha')
    assert title_alpha['query'] == 'Alpha the first note'
    assert title_alpha['gold'] == ['alpha']

    body_alpha = next(g for g in by_cls['body'] if g['src'] == 'alpha')
    assert body_alpha['query'] == PARA and body_alpha['gold'] == ['alpha']

    bridge_alpha = next(g for g in by_cls['bridge'] if g['src'] == 'alpha')
    assert bridge_alpha['gold'] == ['beta', 'gamma']       # the wikilinks ARE the answer

    temporal = next(iter(by_cls['temporal']))
    assert temporal['src'] == 'old-rule' and temporal['gold'] == ['beta']


def test_a_note_outside_the_index_never_becomes_a_question_or_an_answer(tmp_path):
    vault = _vault(tmp_path)
    (vault / 'alpha.md').write_text(
        (vault / 'alpha.md').read_text(encoding='utf-8') + '\nAlso [[not-indexed]].\n',
        encoding='utf-8')
    gold = build_gold(read_notes(vault, INDEXED), n_per_class=10, seed=1)
    assert all(g['src'] != 'not-indexed' for g in gold)
    assert all('not-indexed' not in g['gold'] for g in gold)


def test_bridge_needs_at_least_two_links(tmp_path):
    vault = _vault(tmp_path)
    (vault / 'beta.md').write_text(
        (vault / 'beta.md').read_text(encoding='utf-8') + '\nOnly [[gamma]].\n', encoding='utf-8')
    gold = build_gold(read_notes(vault, INDEXED), n_per_class=10, seed=1)
    assert {g['src'] for g in gold if g['cls'] == 'bridge'} == {'alpha'}


def test_a_bridge_question_records_how_many_links_were_cut(tmp_path):
    """A low bridge score must be readable: cut gold, or genuinely missed notes?"""
    vault = _vault(tmp_path)
    many = ' '.join('[[n%02d]]' % i for i in range(12))
    (vault / 'alpha.md').write_text('---\ntitle: "Alpha"\n---\n\n' + PARA + '\n\n' + many + '\n',
                                    encoding='utf-8')
    stems = INDEXED | {'n%02d' % i for i in range(12)}
    gold = build_gold(read_notes(vault, stems), n_per_class=10, seed=1)
    bridge = next(g for g in gold if g['cls'] == 'bridge' and g['src'] == 'alpha')
    assert len(bridge['gold']) == 8
    assert bridge['gold_truncated'] == 4


def test_gold_skips_hidden_notes_exactly_like_the_indexer(tmp_path, monkeypatch):
    """build_gold walks the vault with the indexer's own filter (issue #25).

    A root-level `.draft.md` is never indexed, so it must never become a question either,
    even when a stale index still lists its stem. `BRAIN_INDEX_HIDDEN=1` lets it into the
    index, so it must let it into the gold set too: one rule, one place.
    """
    vault = _vault(tmp_path)
    (vault / '.draft.md').write_text('---\ntitle: "Hidden draft"\n---\n\n' + PARA + '\n',
                                     encoding='utf-8')
    stems = INDEXED | {'.draft'}

    monkeypatch.delenv('BRAIN_INDEX_HIDDEN', raising=False)
    assert '.draft' not in {n['stem'] for n in read_notes(vault, stems)}

    monkeypatch.setenv('BRAIN_INDEX_HIDDEN', '1')
    assert '.draft' in {n['stem'] for n in read_notes(vault, stems)}


def test_a_filename_living_in_two_folders_is_reported_as_ambiguous(tmp_path):
    """Found by the review panel: `[[foo]]` names both files, so neither can be gold."""
    vault = _vault(tmp_path)
    (vault / 'sub').mkdir()
    (vault / 'sub' / 'beta.md').write_text('---\ntitle: "Another Beta"\n---\n\n' + PARA + '\n',
                                           encoding='utf-8')
    index = tmp_path / 'index'
    index.mkdir()
    paths = [vault / 'alpha.md', vault / 'beta.md', vault / 'sub' / 'beta.md', vault / 'gamma.md']
    (index / '_brain_e5_meta.pkl').write_bytes(pickle.dumps(
        [{'path': str(p), 'title': p.stem, 'snippet': PARA, 'date': ''} for p in paths]))
    all_stems, ambiguous = indexed_stems(index)
    assert ambiguous == {'beta'}
    assert 'alpha' in all_stems

    out = tmp_path / 'gold.jsonl'
    env = {**dict(__import__('os').environ), 'BRAIN_INDEX_DIR': str(index)}
    r = subprocess.run([sys.executable, str(ROOT / 'eval' / 'build_gold.py'), str(vault),
                        '--out', str(out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert 'more than one folder' in r.stdout, r.stdout
    rows = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert all('beta' not in row['gold'] for row in rows)


def test_the_same_seed_gives_the_same_question_set(tmp_path):
    notes = read_notes(_vault(tmp_path), INDEXED)
    a = build_gold(notes, n_per_class=2, seed=7)
    b = build_gold(notes, n_per_class=2, seed=7)
    assert [g['query'] for g in a] == [g['query'] for g in b]


# ------------------------------------------------------------------ the eval CLI itself
def test_build_gold_cli_writes_a_frozen_file(tmp_path):
    """End to end over the CLI, with a stand-in index meta — no embeddings needed."""
    vault = _vault(tmp_path)
    index = tmp_path / 'index'
    index.mkdir()
    (index / '_brain_e5_meta.pkl').write_bytes(pickle.dumps(
        [{'path': str(vault / (s + '.md')), 'title': s, 'snippet': PARA, 'date': ''}
         for s in sorted(INDEXED)]))
    out = tmp_path / 'gold.jsonl'
    env = {**dict(__import__('os').environ), 'BRAIN_INDEX_DIR': str(index)}
    r = subprocess.run([sys.executable, str(ROOT / 'eval' / 'build_gold.py'), str(vault),
                        '--out', str(out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert {r_['cls'] for r_ in rows} == {'title', 'body', 'bridge', 'temporal'}
    assert all(r_['gold'] for r_ in rows)


def _run_eval(*args, **kw):
    return subprocess.run([sys.executable, str(ROOT / 'eval' / 'run_eval.py'), *args],
                          capture_output=True, text=True, **kw)


def test_a_wrong_gold_path_is_a_message_not_a_stack_trace(tmp_path):
    """Pointing --gold at nothing is a typo. It should read like one."""
    r = _run_eval('--gold', str(tmp_path / 'nope.jsonl'))
    out = r.stdout + r.stderr
    assert r.returncode != 0
    assert 'Traceback' not in out, out
    assert 'build_gold.py' in out, out       # tells you which command makes the missing file


def test_a_gold_file_that_is_not_jsonl_says_so(tmp_path):
    bad = tmp_path / 'bad.jsonl'
    bad.write_text('this is not json\n', encoding='utf-8')
    r = _run_eval('--gold', str(bad))
    out = r.stdout + r.stderr
    assert r.returncode != 0
    assert 'Traceback' not in out, out
    assert 'not a gold file' in out, out


def test_an_empty_gold_file_is_refused(tmp_path):
    empty = tmp_path / 'empty.jsonl'
    empty.write_text('', encoding='utf-8')
    r = _run_eval('--gold', str(empty))
    assert r.returncode != 0
    assert 'empty' in (r.stdout + r.stderr)


def test_selftest_exits_zero():
    r = subprocess.run([sys.executable, str(ROOT / 'eval' / 'run_eval.py'), '--selftest'],
                       capture_output=True, text=True)
    assert r.returncode == 0 and 'SELFTEST PASS' in r.stdout


# ------------------------------------------------------------------ run_ablation.py (issue #19)
import numpy as np  # noqa: E402


class _FakeEncoder:
    """Ignores the query text; always returns the same unit vector (dim 2)."""

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        return np.array([[1.0, 0.0]] * len(texts), dtype='float32')


class _FakeReranker:
    """Scores a candidate by what its title names: friend > home > everything else.

    Models 'friend' being the true answer, visible to the reranker only once some
    candidate-selection step (graph expansion) actually puts it in the pool.
    """

    def predict(self, pairs):
        def score(text):
            if 'friend' in text:
                return 100.0
            if 'home' in text:
                return 50.0
            return 10.0
        return [score(text) for _, text in pairs]


def _linked_vault(tmp_path):
    """home.md links to friend.md and distant.md; stranger.md links to nothing.

    Dense similarity (via _FakeEncoder, same vector for every query) ranks home
    highest, stranger second, friend and distant lowest — so at topk=1 only home
    is in the dense pool, and friend/distant can only arrive via graph expansion.
    """
    v = tmp_path / 'vault'
    v.mkdir()
    (v / 'home.md').write_text('See [[friend]] and [[distant]] for more.', encoding='utf-8')
    (v / 'friend.md').write_text('Friend note body.', encoding='utf-8')
    (v / 'distant.md').write_text('Distant note body.', encoding='utf-8')
    (v / 'stranger.md').write_text('Unrelated stranger note.', encoding='utf-8')
    meta = [
        {'path': str(v / 'home.md'), 'title': 'home', 'snippet': 'home snippet', 'date': ''},
        {'path': str(v / 'stranger.md'), 'title': 'stranger', 'snippet': 'stranger snippet', 'date': ''},
        {'path': str(v / 'friend.md'), 'title': 'friend', 'snippet': 'friend snippet', 'date': ''},
        {'path': str(v / 'distant.md'), 'title': 'distant', 'snippet': 'distant snippet', 'date': ''},
    ]
    # emb row i dotted with the fake encoder's [1, 0] query vector must reproduce
    # the home > stranger > {friend, distant} similarity order claimed above.
    emb = np.array([[10.0, 0.0], [5.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype='float32')
    return meta, emb


def test_list_grid_prints_without_loading_any_model_or_index(tmp_path, monkeypatch):
    monkeypatch.setenv('BRAIN_INDEX_DIR', str(tmp_path / 'does-not-exist'))
    r = subprocess.run([sys.executable, str(ROOT / 'eval' / 'run_ablation.py'), '--list-grid'],
                       capture_output=True, text=True, env={**dict(__import__('os').environ),
                       'BRAIN_INDEX_DIR': str(tmp_path / 'does-not-exist')})
    assert r.returncode == 0, r.stderr
    assert '0-hop' in r.stdout


def test_default_grid_covers_a_0hop_baseline_and_varies_each_axis():
    grid = parse_grid('default')
    names = {c['name'] for c in grid}
    assert any(c['hops'] == 0 for c in grid)
    assert len({c['gmax'] for c in grid}) > 1
    assert len({c['topk'] for c in grid}) > 1
    assert any(c['entity_gate'] is False for c in grid)
    assert len(names) == len(grid)          # names are unique


def test_parse_grid_accepts_a_keyval_spec():
    grid = parse_grid('hops=0,topk=10;hops=1,gmax=5,name=mycell')
    assert grid[0]['hops'] == 0 and grid[0]['topk'] == 10
    assert grid[1]['hops'] == 1 and grid[1]['gmax'] == 5 and grid[1]['name'] == 'mycell'


def test_hop_expansion_recovers_a_note_the_dense_pool_missed(tmp_path):
    meta, emb = _linked_vault(tmp_path)
    gold = [{'query': 'where do I keep in touch', 'cls': 'theme', 'gold': ['friend']}]
    grid = parse_grid('hops=0,topk=1,name=0-hop;hops=1,topk=1,gmax=10,name=1-hop')

    rows = score_grid(gold, grid, emb, meta, _FakeEncoder(), _FakeReranker())
    by_cell = {r['cell']: r for r in rows}

    assert by_cell['0-hop']['recall'] == 0.0     # friend never entered the top-1 dense pool
    assert by_cell['1-hop']['recall'] == 1.0     # graph hop pulled it in, reranker surfaced it


def test_gmax_bounds_how_many_linked_neighbours_enter_the_pool(tmp_path):
    meta, emb = _linked_vault(tmp_path)
    gold = [{'query': 'q', 'cls': 'theme', 'gold': ['distant']}]
    grid = parse_grid('hops=1,topk=1,gmax=1,name=tight;hops=1,topk=1,gmax=10,name=loose')

    rows = score_grid(gold, grid, emb, meta, _FakeEncoder(), _FakeReranker())
    by_cell = {r['cell']: r for r in rows}

    assert by_cell['loose']['recall'] == 1.0     # gmax=10: room for both [[friend]] and [[distant]]
    assert by_cell['tight']['recall'] == 0.0     # gmax=1: only the first link (friend) fits


def test_entity_gate_suppresses_the_hop_only_when_enabled(tmp_path):
    meta, emb = _linked_vault(tmp_path)
    gold = [{'query': 'Obsidian', 'cls': 'theme', 'gold': ['friend']}]   # a known ENTITY_TOOLS name
    grid = parse_grid('hops=1,topk=1,gmax=10,entity_gate=1,name=gated;'
                      'hops=1,topk=1,gmax=10,entity_gate=0,name=ungated')

    rows = score_grid(gold, grid, emb, meta, _FakeEncoder(), _FakeReranker())
    by_cell = {r['cell']: r for r in rows}

    assert by_cell['gated']['recall'] == 0.0     # entity-like query: hop suppressed
    assert by_cell['ungated']['recall'] == 1.0   # gate disabled for this cell: hop runs


def test_hop_applied_is_false_when_the_gate_suppresses_it_even_though_entity_gate_is_true(tmp_path):
    """issue #93: a row's recall/ndcg can't say WHY a cell didn't change — the gate
    firing and the hop adding nothing look identical from the metrics alone."""
    meta, emb = _linked_vault(tmp_path)
    gold = [{'query': 'Obsidian', 'cls': 'theme', 'gold': ['friend']}]
    grid = parse_grid('hops=1,topk=1,gmax=10,entity_gate=1,name=gated')

    row = score_grid(gold, grid, emb, meta, _FakeEncoder(), _FakeReranker())[0]
    assert row['gated'] is True
    assert row['hop_applied'] is False


def test_hop_applied_is_true_only_when_the_hop_actually_admits_a_new_candidate(tmp_path):
    """Distinguishes 'hop didn't run because hops=0' from 'hop ran but the gate blocked
    it' from 'hop ran and added something' — three different reasons a metric can be
    unchanged, only one of which is the entity gate."""
    meta, emb = _linked_vault(tmp_path)
    gold = [{'query': 'where do I keep in touch', 'cls': 'theme', 'gold': ['friend']}]
    grid = parse_grid('hops=0,topk=1,name=0-hop;hops=1,topk=1,gmax=10,name=1-hop')

    rows = score_grid(gold, grid, emb, meta, _FakeEncoder(), _FakeReranker())
    by_cell = {r['cell']: r for r in rows}

    assert by_cell['0-hop']['gated'] is False and by_cell['0-hop']['hop_applied'] is False
    assert by_cell['1-hop']['gated'] is False and by_cell['1-hop']['hop_applied'] is True


def _single_hop_vault(tmp_path):
    """gold.md links to neighbor.md; dense similarity ranks gold far above neighbor, so
    at topk=1 only gold is in the dense pool and neighbor can only arrive via the hop.
    The _FakeReranker always scores gold ('home') above neighbor ('stranger'), so gold
    stays rank #1 whether or not the hop ran."""
    v = tmp_path / 'vault'
    v.mkdir()
    (v / 'gold.md').write_text('See [[neighbor]] for more.', encoding='utf-8')
    (v / 'neighbor.md').write_text('Neighbor note body.', encoding='utf-8')
    meta = [
        {'path': str(v / 'gold.md'), 'title': 'home', 'snippet': 'home snippet', 'date': ''},
        {'path': str(v / 'neighbor.md'), 'title': 'stranger', 'snippet': 'stranger snippet', 'date': ''},
    ]
    emb = np.array([[10.0, 0.0], [1.0, 0.0]], dtype='float32')
    return meta, emb


def test_rank_churn_is_positive_even_when_delta_ndcg_is_zero(tmp_path):
    """issue #93 finding #2: a neighbour entering top-12 at rank 2 never moves a
    single-note gold pinned at rank 1, so delta_ndcg reads 0.0 — but the ranking still
    changed, and rank_churn is the column that shows it."""
    meta, emb = _single_hop_vault(tmp_path)
    gold = [{'query': 'where is my note', 'cls': 'theme', 'gold': ['gold']}]
    grid = parse_grid('hops=0,topk=1,name=0-hop;hops=1,topk=1,gmax=10,name=1-hop')

    rows = score_grid(gold, grid, emb, meta, _FakeEncoder(), _FakeReranker())
    by_cell = {r['cell']: r for r in rows}
    assert by_cell['0-hop']['rank_changed'] is False
    assert by_cell['1-hop']['rank_changed'] is True

    summary = summarize_grid(rows, grid, ['theme'])
    overall_1hop = next(r for r in summary if r['cell'] == '1-hop' and r['class'] == 'overall')
    assert overall_1hop['delta_ndcg'] == 0.0
    assert overall_1hop['rank_churn'] == 1.0


def test_markdown_and_csv_report_delta_vs_the_0hop_baseline(tmp_path):
    rows = [
        {'cell': '0-hop', 'cls': 'theme', 'recall': 0.0, 'mrr': 0.0, 'ndcg': 0.0,
         'gated': False, 'hop_applied': False, 'rank_changed': False},
        {'cell': '1-hop', 'cls': 'theme', 'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0,
         'gated': False, 'hop_applied': True, 'rank_changed': True},
    ]
    grid = [{'name': '0-hop', 'hops': 0}, {'name': '1-hop', 'hops': 1}]
    summary = summarize_grid(rows, grid, ['theme'])

    overall_1hop = next(r for r in summary if r['cell'] == '1-hop' and r['class'] == 'overall')
    assert overall_1hop['delta_ndcg'] == 1.0
    assert overall_1hop['hop_applied_rate'] == 1.0
    assert overall_1hop['rank_churn'] == 1.0
    baseline_row = next(r for r in summary if r['cell'] == '0-hop' and r['class'] == 'theme')
    assert baseline_row['delta_ndcg'] == 0.0
    assert baseline_row['hop_applied_rate'] == 0.0
    assert baseline_row['rank_churn'] == 0.0

    md = format_markdown(summary)
    assert '| 1-hop | theme |' in md and '+1.000' in md
    assert 'hop_applied_rate' in md.splitlines()[0] and 'rank_churn' in md.splitlines()[0]

    out = tmp_path / 'ablation.csv'
    write_csv(summary, out)
    body = out.read_text(encoding='utf-8')
    assert 'delta_nDCG@12' in body.splitlines()[0] and 'rank_churn' in body.splitlines()[0]
    assert '1-hop,theme' in body.replace(' ', '')


def test_summarize_grid_defaults_gate_rate_for_rows_without_the_new_fields():
    """Older score_grid output (or a caller's own hand-built rows) has no gated /
    hop_applied / rank_changed keys; summarize_grid must not KeyError on them."""
    rows = [{'cell': '0-hop', 'cls': 'theme', 'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0}]
    grid = [{'name': '0-hop', 'hops': 0}]
    summary = summarize_grid(rows, grid, ['theme'])
    assert summary[0]['gate_rate'] == 0.0
    assert summary[0]['hop_applied_rate'] == 0.0
    assert summary[0]['rank_churn'] == 0.0


def test_low_n_warning_names_the_thin_cell_and_class():
    summary = [{'cell': '0-hop', 'class': 'temporal', 'n': 3, 'recall': 1.0, 'mrr': 1.0,
               'ndcg': 1.0, 'delta_ndcg': None},
              {'cell': '0-hop', 'class': 'overall', 'n': 25, 'recall': 1.0, 'mrr': 1.0,
               'ndcg': 1.0, 'delta_ndcg': None}]
    warnings = low_n_warnings(summary)
    assert len(warnings) == 1
    assert 'temporal' in warnings[0] and '0-hop' in warnings[0] and str(SMALL_N) in warnings[0]


def test_default_grid_varies_ghops_too(tmp_path):
    """R-Gate (PR #4): the default sweep must vary all 5 axes, ghops included —
    it previously left ghops fixed at 15 across every cell."""
    assert len({c['ghops'] for c in DEFAULT_GRID}) > 1


def test_parse_grid_rejects_unsupported_hop_counts():
    """R-Gate (PR #4): score_grid only ever runs the 1-hop expand_1hop, so a cell
    claiming hops=2 would be silently scored as a 1-hop cell and mislabeled."""
    with pytest.raises(ValueError):
        parse_grid('hops=2')
    with pytest.raises(ValueError):
        parse_grid('[{"name": "two-hop", "hops": 2}]')


def test_pool_override_wires_topk_retrieve_without_changing_default():
    """Issue #92: --pool / topk_retrieve overrides default cell topk while leaving
    explicit topk cells and the library default (60) untouched."""
    default_grid = parse_grid('default')
    by_name = {c['name']: c for c in default_grid}
    assert by_name['0-hop']['topk'] == 60
    assert by_name['1-hop']['topk'] == 60
    assert by_name['topk-15']['topk'] == 15
    assert by_name['topk-20']['topk'] == 20

    overridden = parse_grid('default', topk_retrieve=15)
    by_name_15 = {c['name']: c for c in overridden}
    assert by_name_15['0-hop']['topk'] == 15
    assert by_name_15['1-hop']['topk'] == 15
    assert by_name_15['topk-20']['topk'] == 20
    assert by_name_15['topk-80']['topk'] == 80

    custom = parse_grid('hops=0,name=vec;hops=1,topk=30,name=explicit', topk_retrieve=15)
    assert custom[0]['topk'] == 15
    assert custom[1]['topk'] == 30

    r = subprocess.run([sys.executable, str(ROOT / 'eval' / 'run_ablation.py'),
                        '--list-grid', '--pool', '15'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert '1-hop                 1    15   40   15  True' in r.stdout


# ------------------------------------------------------------------ 1-hop parent-weight promotion (issues #132 / #144)
# Before/after numbers for the fix in brain_ask.py, on a gold set that ships with the repo:
# tests/fixtures/synthetic_1hop_gold.jsonl holds the vault AND the questions, and the encoder
# below is arithmetic, so anyone can rerun these metrics with no model, no index and no file
# outside this checkout. The upstream review of the unmerged #144 asked for exactly that.
import math  # noqa: E402
import re  # noqa: E402

import sqlite_graph_memory.brain_ask as ba  # noqa: E402

FIXTURE = ROOT / 'tests' / 'fixtures' / 'synthetic_1hop_gold.jsonl'
_TOKEN_RX = re.compile(r'[a-z0-9]+')


def _tokens(text):
    return set(_TOKEN_RX.findall(text.lower()))


def _load_fixture():
    rows = [json.loads(l) for l in FIXTURE.read_text(encoding='utf-8').splitlines() if l.strip()]
    return [r for r in rows if r['kind'] == 'note'], [r for r in rows if r['kind'] == 'question']


class _BagOfWordsEncoder:
    """Deterministic stand-in for e5: a unit-normalised binary bag of words over the fixture's
    own vocabulary. Cosine = shared words / sqrt(|q| |d|), so two texts with no word in common
    score exactly 0.0 -- which is what makes a zero-overlap neighbour zero, not merely small."""

    def __init__(self, texts):
        self.index = {t: k for k, t in enumerate(sorted(set().union(*(_tokens(t) for t in texts))))}

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        out = np.zeros((len(texts), len(self.index)), dtype='float32')
        for r, text in enumerate(texts):
            for t in _tokens(re.sub(r'^(query|passage): ', '', text)):
                if t in self.index:
                    out[r, self.index[t]] = 1.0
            norm = np.linalg.norm(out[r])
            if norm:
                out[r] /= norm
        return out


def _synthetic_index(tmp_path, notes, questions):
    """Write the fixture's notes as a vault (frontmatter + heading + body) and embed one chunk
    per note -> (emb, meta, encoder)."""
    v = tmp_path / 'vault'
    v.mkdir()
    meta, texts = [], []
    for n in notes:
        fm = ['---', 'title: "%s"' % n['title']]
        if n.get('superseded_by'):
            fm.append('superseded_by: "[[%s]]"' % n['superseded_by'])
        fm.append('---')
        p = v / (n['stem'] + '.md')
        p.write_text('\n'.join(fm) + '\n# %s\n\n%s\n' % (n['title'], n['body']), encoding='utf-8')
        meta.append({'path': str(p), 'title': n['title'], 'snippet': n['body'][:200], 'date': ''})
        texts.append(n['title'] + ' ' + n['body'])
    enc = _BagOfWordsEncoder(texts + [q['query'] for q in questions])
    return enc.encode(['passage: ' + t for t in texts]), meta, enc


PROMOTION_CELLS = [
    {'name': 'dense-only', 'hops': 0, 'topk': 60, 'weight': 0.0},
    {'name': 'hop-w0.0-pool60', 'hops': 1, 'topk': 60, 'weight': 0.0},    # the pre-fix pipeline
    {'name': 'hop-w0.0-pool12', 'hops': 1, 'topk': 12, 'weight': 0.0},
    {'name': 'hop-w0.5-pool60', 'hops': 1, 'topk': 60, 'weight': 0.5},    # the fix, default pool
    {'name': 'hop-w0.5-pool12', 'hops': 1, 'topk': 12, 'weight': 0.5},
]


def _score_promotion_cells(questions, cells, emb, meta, enc):
    """run_ablation.score_grid's loop with the parent blend in it: one dense pass per question,
    then every cell ranks its own pool. Rows carry the keys summarize_grid() aggregates;
    `hop_applied` here means the hop admitted OR lifted at least one neighbour, because on a
    vault smaller than the pool it admits nothing and lifting is all it does. Also returns
    {(cell, query): ranked stems} so a test can compare rankings directly."""
    by_base = ba.index_by_basename(meta)
    stem_of = lambda i: Path(meta[i]['path']).stem.lower()
    baseline = next(c['name'] for c in cells if c['hops'] == 0)
    rows, rankings = [], {}
    for g in questions:
        sims = ba.query_sims(enc, emb, g['query'])
        gated = ba.looks_like_entity(g['query'])
        for c in cells:
            base = ba.retrieve_candidates(sims, meta, topk=c['topk'])
            parents, added, scores = {}, [], sims
            if c['hops']:
                # Gated queries still follow superseded_by, exactly as brain_ask.main() does.
                added = ba.expand_1hop(sims, meta, base, by_base, only_superseded=gated)
                parents = added.parents
                scores = ba.blend_parent_scores(sims, parents, weight=c['weight'])
            scored = ba.rerank_candidates(None, g['query'], base + added, meta, sims=scores)
            ranked = [stem_of(i) for i, _ in scored]
            rankings[(c['name'], g['query'])] = ranked
            rows.append({'cell': c['name'], 'cls': g['cls'],
                         'recall': recall_at(ranked, g['gold']),
                         'mrr': mrr_at(ranked, g['gold']),
                         'ndcg': ndcg_at(ranked, g['gold']),
                         'gated': gated,
                         'hop_applied': bool(added) or bool(ba.lifted_by_hop(parents, sims, scores)),
                         'rank_changed': ranked != rankings[(baseline, g['query'])]})
    return rows, rankings


def test_synthetic_1hop_fixture_is_self_contained_and_zero_overlap_by_construction():
    notes, questions = _load_fixture()
    by_stem = {n['stem']: n for n in notes}
    assert len(by_stem) == len(notes) == 32
    assert len(questions) == 18
    assert {q['cls'] for q in questions} == {'bridge', 'body', 'temporal'}
    for q in questions:
        assert q['src'] in by_stem and all(g in by_stem for g in q['gold'])
        if q['cls'] in ('bridge', 'temporal'):
            for g in q['gold']:
                assert not (_tokens(q['query']) & _tokens(by_stem[g]['title'] + ' ' + by_stem[g]['body'])), (q, g)
        if q['cls'] == 'bridge':
            assert '[[%s]]' % q['gold'][0] in by_stem[q['src']]['body']
        if q['cls'] == 'temporal':
            assert by_stem[q['src']]['superseded_by'] == q['gold'][0]
        if q['cls'] == 'body':
            assert q['gold'] == [q['src']]
    entity_shaped = [q for q in questions if ba.looks_like_entity(q['query'])]
    assert [q['cls'] for q in entity_shaped] == ['temporal']     # one question exercises the gated path


def test_zero_overlap_gold_scores_exactly_zero_under_the_bag_of_words_encoder(tmp_path):
    notes, questions = _load_fixture()
    emb, meta, enc = _synthetic_index(tmp_path, notes, questions)
    stem_at = {Path(m['path']).stem: i for i, m in enumerate(meta)}
    for q in questions:
        sims = ba.query_sims(enc, emb, q['query'])
        if q['cls'] in ('bridge', 'temporal'):
            assert float(sims[stem_at[q['gold'][0]]]) == 0.0
        assert stem_at[q['src']] == int(np.argmax(sims))           # the seed leads the dense order


def test_parent_weight_promotion_before_and_after_on_the_synthetic_gold(tmp_path):
    """The before/after table for #132 / #144, reproducible offline.

    Before (dense-only, and the hop with weight 0 -- the pre-fix pipeline): every bridge and
    temporal gold sits at 0.0 behind fourteen distractors, so Recall@12 is 0 whether the hop
    admitted it (pool 12) or found it already in the pool (pool 60, where the hop is inert:
    hop_applied_rate 0). After (weight 0.5): each one lands at rank 2 behind its seed, so
    Recall@12 is 1.0, MRR 0.5 and nDCG@12 1/log2(3); body questions keep their seed at rank 1
    (no regression) while rank_churn reads 1.0 -- the hop reordered the page without moving
    the gold, which is the #93 case the churn column exists for."""
    notes, questions = _load_fixture()
    emb, meta, enc = _synthetic_index(tmp_path, notes, questions)
    rows, _ = _score_promotion_cells(questions, PROMOTION_CELLS, emb, meta, enc)
    summary = summarize_grid(rows, PROMOTION_CELLS, ['bridge', 'body', 'temporal'])
    print('\n' + format_markdown(summary))          # the table a reviewer can paste (pytest -s)
    s = {(r['cell'], r['class']): r for r in summary}
    rank2 = 1 / math.log2(3)

    for cell in ('dense-only', 'hop-w0.0-pool60', 'hop-w0.0-pool12'):              # before
        for cls in ('bridge', 'temporal'):
            assert (s[cell, cls]['recall'], s[cell, cls]['mrr'], s[cell, cls]['ndcg']) == (0.0, 0.0, 0.0)
        assert s[cell, 'overall']['recall'] == pytest.approx(8 / 18)
        assert s[cell, 'overall']['rank_churn'] == 0.0
    assert s['hop-w0.0-pool60', 'overall']['hop_applied_rate'] == 0.0    # inert: nothing admitted, nothing lifted
    assert s['hop-w0.0-pool12', 'overall']['hop_applied_rate'] == 1.0    # admitted, then buried at rank 13

    for cell in ('hop-w0.5-pool60', 'hop-w0.5-pool12'):                             # after
        for cls in ('bridge', 'temporal'):
            assert s[cell, cls]['recall'] == 1.0
            assert s[cell, cls]['mrr'] == pytest.approx(0.5)
            assert s[cell, cls]['ndcg'] == pytest.approx(rank2)
        assert s[cell, 'overall']['recall'] == 1.0
        assert s[cell, 'overall']['mrr'] == pytest.approx(13 / 18)
        assert s[cell, 'overall']['ndcg'] == pytest.approx((10 * rank2 + 8) / 18)
        assert s[cell, 'overall']['delta_ndcg'] == pytest.approx((10 * rank2 + 8) / 18 - 8 / 18)
        assert s[cell, 'overall']['hop_applied_rate'] == 1.0
        assert s[cell, 'overall']['rank_churn'] == 1.0

    for cell in [c['name'] for c in PROMOTION_CELLS]:                                # no regression
        assert (s[cell, 'body']['recall'], s[cell, 'body']['mrr'], s[cell, 'body']['ndcg']) == (1.0, 1.0, 1.0)
    assert s['hop-w0.5-pool60', 'body']['rank_churn'] == 1.0
    assert s['hop-w0.5-pool60', 'body']['delta_ndcg'] == 0.0
    assert s['hop-w0.5-pool60', 'temporal']['gate_rate'] == 0.5          # the entity-shaped question ran gated


def test_weight_zero_is_the_pre_fix_pipeline_exactly(tmp_path):
    """The literal old calls (expand_1hop's list, rerank_candidates on raw sims) rank every
    question exactly as the weight-0 cells do: the fix is a pure addition, off at 0."""
    notes, questions = _load_fixture()
    emb, meta, enc = _synthetic_index(tmp_path, notes, questions)
    _, rankings = _score_promotion_cells(questions, PROMOTION_CELLS, emb, meta, enc)
    by_base = ba.index_by_basename(meta)
    stem_of = lambda i: Path(meta[i]['path']).stem.lower()
    for g in questions:
        sims = ba.query_sims(enc, emb, g['query'])
        gated = ba.looks_like_entity(g['query'])
        for topk in (60, 12):
            base = ba.retrieve_candidates(sims, meta, topk=topk)
            added = ba.expand_1hop(sims, meta, base, by_base, only_superseded=gated)
            old = [stem_of(i) for i, _ in ba.rerank_candidates(None, g['query'], base + added, meta, sims=sims)]
            assert old == rankings[('hop-w0.0-pool%d' % topk, g['query'])]


# ------------------------------------------------------------------ the eval scripts rank like the live pipeline (issue #10)
# Both scripts call brain_ask's own functions, but until #10 they ranked the graph pool by raw
# similarity while main() ranked it by the lifted scores, so their graph rows measured a
# pipeline nobody runs. The reference below is therefore main() itself, driven end to end over
# the synthetic fixture, never a second copy of its logic.
_ASK_LINE_RX = re.compile(r'^\s*\d+\. \[rr=\s*[-\d.]+\] \[[^\]]*\] (.*?)(?: \+graph)?$')
_AB_LINE_RX = re.compile(r'^\s*\d+\. \[\s*[-\d.]+\] (.*?)(?:  <== (?:\+graph|NEW))?$')


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The synthetic index installed where brain_ask looks for it, with every env var that
    changes the ranking cleared. `live.ask(*argv)` runs main() and returns its answer text."""
    from types import SimpleNamespace
    notes, questions = _load_fixture()
    emb, meta, enc = _synthetic_index(tmp_path, notes, questions)
    marker, answer = tmp_path / '_brain_e5.npy', tmp_path / 'answer.txt'
    marker.write_bytes(b'')
    monkeypatch.setattr(ba, 'EMB', marker)
    monkeypatch.setattr(ba, 'AB_DB', tmp_path / 'turnstate.db')
    monkeypatch.setattr(ba, 'load_index', lambda *a, **k: (emb, meta))
    monkeypatch.setattr(ba, 'load_encoder', lambda *a, **k: enc)
    monkeypatch.setattr(ba, 'pick_device', lambda: 'cpu')
    monkeypatch.setenv('BRAIN_ANSWER_OUT', str(answer))
    monkeypatch.setenv('SGM_NO_STAR_PROMPT', '1')
    for var in ('SGM_RERANK', 'SGM_PPR', 'BRAIN_TOPK_RETRIEVE', 'BRAIN_PARENT_WEIGHT', 'BRAIN_AB_JSON'):
        monkeypatch.delenv(var, raising=False)
    stem = {n['title']: n['stem'] for n in notes}

    def ask(*argv):
        with monkeypatch.context() as m:
            m.setattr(sys, 'argv', ['sgm-ask', *argv])
            ba.main()
        return answer.read_text(encoding='utf-8')

    def ranked(text, rx):
        return [stem[m.group(1)] for m in map(rx.match, text.splitlines()) if m]

    return SimpleNamespace(
        questions=questions, emb=emb, meta=meta, enc=enc,
        graph=lambda q, *flags: ranked(ask(*flags, '--graph', q), _ASK_LINE_RX),
        ab=lambda q: [ranked(arm, _AB_LINE_RX) for arm in
                      ask('--ab', q).split('--- ASSOCIATIVE memory (vector+graph) ---')])


def _grid_rankings(monkeypatch, live, grid):
    """score_grid() over the fixture -> (rows, {(cell, query): ranked stems}). score_grid reports
    metrics only, so the rankings are read off the rerank_candidates calls it makes, one per
    (query, cell) in grid order."""
    real, calls = ba.rerank_candidates, []

    def spy(*args, **kwargs):
        calls.append(real(*args, **kwargs))
        return calls[-1]

    with monkeypatch.context() as m:
        m.setattr(ba, 'rerank_candidates', spy)
        rows = score_grid(live.questions, grid, live.emb, live.meta, live.enc, None)
    keys = [(c['name'], q['query']) for q in live.questions for c in grid]
    assert len(calls) == len(keys)
    return rows, {k: [Path(live.meta[i]['path']).stem for i, _ in scored] for k, scored in zip(keys, calls)}


@pytest.mark.parametrize('weight', ['', '0'], ids=['default-weight', 'weight-0'])
def test_run_eval_ranks_both_modes_exactly_like_sgm_ask_ab(live, monkeypatch, weight):
    """run_eval's two columns are the two arms of `sgm-ask --ab`: same notes, same order, for
    every question. --ab is the counterpart, not --graph, because neither applies the entity
    gate. BRAIN_PARENT_WEIGHT=0 must reach both sides alike."""
    monkeypatch.setenv('BRAIN_PARENT_WEIGHT', weight)
    rows, _ = run_eval.score_gold(live.questions, progress=False)
    for r in rows:
        direct, associative = live.ab(r['query'])
        assert len(direct) == len(associative) == 12
        assert r['res']['vector']['ranked'] == direct, r['query']
        assert r['res']['graph']['ranked'] == associative, r['query']
    bridge = [r['res'] for r in rows if r['cls'] == 'bridge']
    assert {b['vector']['recall'] for b in bridge} == {0.0}
    assert {b['graph']['recall'] for b in bridge} == {0.0 if weight == '0' else 1.0}


def test_run_eval_ppr_mode_fuses_the_lifted_order_like_sgm_ask(live):
    """--ppr ranks the graph pool once and serves two columns from it. Both must start from the
    lifted scores: `graph` equals the run without --ppr, `ppr` equals `sgm-ask --ppr --graph`
    (ungated questions only: run_eval does not apply the entity gate, --graph does)."""
    plain, _ = run_eval.score_gold(live.questions, progress=False)
    fused, _ = run_eval.score_gold(live.questions, progress=False, ppr=True)
    assert [r['res']['graph'] for r in fused] == [r['res']['graph'] for r in plain]
    ungated = [r for r in fused if not r['entity_gate']]
    assert len(ungated) == 17
    for r in ungated:
        assert r['res']['ppr']['ranked'] == live.graph(r['query'], '--ppr'), r['query']


def test_run_eval_calls_the_graph_dead_only_when_the_hop_moved_nothing(live, monkeypatch, capsys):
    """The whole 32-note vault fits in the 60-note pool, so the hop admits nothing and lifting is
    all it does. That is a working graph, and the 'broken link resolution' warning must stay
    quiet. At weight 0 the graph rows really are the vector rows, and it must still fire."""
    rows, _ = run_eval.score_gold(live.questions, progress=False)
    assert {r['cand_graph_added'] for r in rows} == {0}
    assert 'the graph added no neighbours' not in capsys.readouterr().err
    assert all(r['cand_graph_lifted'] >= 1 for r in rows)

    monkeypatch.setenv('BRAIN_PARENT_WEIGHT', '0')
    rows, _ = run_eval.score_gold(live.questions, progress=False)
    assert {r['cand_graph_lifted'] for r in rows} == {0}
    assert all(r['res']['graph'] == r['res']['vector'] for r in rows)
    assert 'the graph added no neighbours' in capsys.readouterr().err

    # Same under the cross-encoder: it never reads the lifted scores, so no lift is reported.
    monkeypatch.delenv('BRAIN_PARENT_WEIGHT')
    monkeypatch.setenv('SGM_RERANK', '1')
    monkeypatch.setattr(ba, 'load_reranker', lambda *a, **k: _FakeReranker())
    rows, _ = run_eval.score_gold(live.questions, progress=False)
    assert {r['cand_graph_lifted'] for r in rows} == {0}
    assert all(r['res']['graph'] == r['res']['vector'] for r in rows)


@pytest.mark.parametrize('weight', ['', '0'], ids=['default-weight', 'weight-0'])
def test_run_ablation_ranks_every_hop_cell_exactly_like_sgm_ask_graph(live, monkeypatch, weight):
    """A gated 1-hop cell is `sgm-ask --graph` at the same pool, the entity-shaped question
    included (only its superseded_by target is lifted). The 0-hop cell keeps raw similarity."""
    monkeypatch.setenv('BRAIN_PARENT_WEIGHT', weight)
    grid = parse_grid('hops=0,topk=60,name=0-hop;hops=1,topk=60,name=pool60;hops=1,topk=12,name=pool12')
    rows, rankings = _grid_rankings(monkeypatch, live, grid)
    for q in (q['query'] for q in live.questions):
        assert rankings['0-hop', q] == live.ab(q)[0], q
        assert rankings['pool60', q] == live.graph(q), q
        assert rankings['pool12', q] == live.graph(q, '--pool', '12'), q
    recall = {(r['cell'], r['class']): r['recall'] for r in summarize_grid(rows, grid, ['bridge', 'temporal'])}
    for cls in ('bridge', 'temporal'):
        assert recall['0-hop', cls] == 0.0
        assert recall['pool60', cls] == recall['pool12', cls] == (0.0 if weight == '0' else 1.0)


def test_hop_applied_counts_a_neighbour_the_hop_lifted_inside_the_pool(live, monkeypatch):
    """At pool 60 the hop admits nothing on this vault, so counting admissions alone read 0.0
    beside a page it had reordered for every question. A lift counts only if it can matter: not
    at weight 0, and not under the cross-encoder, which never reads the lifted scores."""
    grid = parse_grid('hops=0,topk=60,name=0-hop;hops=1,topk=60,name=pool60;hops=1,topk=12,name=pool12')

    def hop_applied_rate(ce=None):
        rows = score_grid(live.questions, grid, live.emb, live.meta, live.enc, ce)
        return {r['cell']: r['hop_applied_rate'] for r in summarize_grid(rows, grid, [])}

    assert hop_applied_rate() == {'0-hop': 0.0, 'pool60': 1.0, 'pool12': 1.0}
    assert hop_applied_rate(_FakeReranker()) == {'0-hop': 0.0, 'pool60': 0.0, 'pool12': 1.0}
    monkeypatch.setenv('BRAIN_PARENT_WEIGHT', '0')
    assert hop_applied_rate() == {'0-hop': 0.0, 'pool60': 0.0, 'pool12': 1.0}


def test_run_eval_stays_quiet_when_the_hop_only_admitted_neighbours(live, monkeypatch, capsys):
    """The other half of the dead-graph check: at weight 0 nothing is lifted, but a pool smaller
    than the vault lets the hop admit notes. That graph works, so the warning must stay quiet."""
    real = ba.retrieve_candidates
    monkeypatch.setattr(ba, 'retrieve_candidates', lambda sims, meta: real(sims, meta, topk=12))
    monkeypatch.setenv('BRAIN_PARENT_WEIGHT', '0')
    rows, _ = run_eval.score_gold(live.questions, progress=False)
    assert {r['cand_graph_lifted'] for r in rows} == {0}
    assert all(r['cand_graph_added'] >= 1 for r in rows)
    assert 'the graph added no neighbours' not in capsys.readouterr().err


# ------------------------------------------------------------------ saved runs name their parent weight (issue #22)
def _run_main(module, monkeypatch, *argv):
    """main() of an eval script, in process, so the `live` fixture's index and encoder apply."""
    with monkeypatch.context() as m:
        m.setattr(sys, 'argv', [module.__name__, *map(str, argv)])
        assert module.main() == 0


@pytest.fixture
def gold_file(live, tmp_path):
    p = tmp_path / 'gold.jsonl'
    p.write_text('\n'.join(json.dumps({**q, 'lang': 'en'}) for q in live.questions) + '\n', encoding='utf-8')
    return p


def _gold_eval(db, sql):
    con = sqlite3.connect(str(db))
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_run_eval_records_the_parent_weight_everywhere_it_saves(live, gold_file, tmp_path, monkeypatch, capsys):
    """One run at 0 and one at the default, as the docs suggest: the printed header, the
    per-question file and the history table must each say which was which."""
    db = tmp_path / 'history.db'
    monkeypatch.setenv('TURNSTATE_DB', str(db))
    monkeypatch.delenv('EVAL_MUTANT', raising=False)          # a mutant run writes nothing
    for env, weight in (('0', 0.0), ('', 0.5)):
        monkeypatch.setenv('BRAIN_PARENT_WEIGHT', env)
        out = tmp_path / ('scores-%s.jsonl' % weight)
        _run_main(run_eval, monkeypatch, '--gold', gold_file, '--out', out, '--sqlite')
        assert 'parent_weight=%s' % weight in capsys.readouterr().out
        saved = [json.loads(line) for line in out.read_text(encoding='utf-8').splitlines()]
        assert {r['parent_weight'] for r in saved} == {weight}
    recall = dict(_gold_eval(db, "SELECT parent_weight, recall12 FROM gold_eval "
                                 "WHERE cls = 'bridge' AND mode = 'graph'"))
    assert recall == {0.0: 0.0, 0.5: 1.0}


def test_an_old_gold_eval_table_gains_the_column_and_keeps_its_rows(tmp_path, monkeypatch):
    """The table as v0.3.7 created it. Its rows ran at a weight nobody wrote down, so they must
    read NULL, never the default. A second write must find the column already there."""
    db = tmp_path / 'history.db'
    monkeypatch.setenv('TURNSTATE_DB', str(db))
    old = ('2026-11-05T10:00:00', 'gold.jsonl', 'scores.jsonl', 'body', 'graph', 60,
           0.9, 0.8, 0.815, 'e5', 'none', 100, 'host')
    con = sqlite3.connect(str(db))
    con.execute("""CREATE TABLE gold_eval(
            ts TEXT, gold_file TEXT, scores_file TEXT, cls TEXT, mode TEXT, n INTEGER,
            recall12 REAL, mrr REAL, ndcg12 REAL, embedder TEXT, reranker TEXT,
            index_chunks INTEGER, node TEXT)""")
    con.execute('INSERT INTO gold_eval VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)', old)
    con.commit(); con.close()

    summary = {('body', 'graph'): {'n': 60, 'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0}}
    for weight in (0.0, 0.5):
        cfg = {'embedder': 'e5', 'reranker': 'none', 'index_chunks': 100, 'parent_weight': weight}
        assert run_eval.write_sqlite(summary, cfg, 'gold.jsonl', 'scores.jsonl') == str(db)

    rows = _gold_eval(db, 'SELECT * FROM gold_eval ORDER BY rowid')
    assert rows[0] == old + (None,)
    assert [r[-1] for r in rows[1:]] == [0.0, 0.5]
    assert all(r[3:12] == ('body', 'graph', 60, 1.0, 1.0, 1.0, 'e5', 'none', 100) for r in rows[1:])


def test_two_runs_cannot_both_upgrade_an_old_gold_eval_table(tmp_path, monkeypatch):
    """BEGIN IMMEDIATE in write_sqlite(). Without it a second run can add the column after the first
    has seen it missing; the first then dies on "duplicate column name" and its row is lost.

    No threads and no sleeps: the second run is started from inside the first, at exactly that
    point, and gives up at once if the file is locked."""
    db = tmp_path / 'history.db'
    monkeypatch.setenv('TURNSTATE_DB', str(db))
    con = sqlite3.connect(str(db))
    con.execute("""CREATE TABLE gold_eval(
            ts TEXT, gold_file TEXT, scores_file TEXT, cls TEXT, mode TEXT, n INTEGER,
            recall12 REAL, mrr REAL, ndcg12 REAL, embedder TEXT, reranker TEXT,
            index_chunks INTEGER, node TEXT)""")
    con.close()

    def write(name):
        summary = {('body', 'graph'): {'n': 60, 'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0}}
        cfg = {'embedder': 'e5', 'reranker': 'none', 'index_chunks': 100, 'parent_weight': 0.5}
        return run_eval.write_sqlite(summary, cfg, 'gold.jsonl', name)

    connect, during = sqlite3.connect, {}

    class FirstRun(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith('ALTER TABLE'):          # it has looked, and found no column
                monkeypatch.setattr(sqlite3, 'connect', lambda path, **kw: connect(path, timeout=0))
                probe = connect(str(db), timeout=0)
                try:
                    probe.execute('BEGIN IMMEDIATE')
                    probe.rollback()
                    during['can write'] = True
                except sqlite3.OperationalError:
                    during['can write'] = False
                finally:
                    probe.close()
                during['second run'] = write('second')
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, 'connect', lambda path, **kw: connect(path, factory=FirstRun, **kw))
    assert write('first') == str(db), 'the first run lost its row'
    assert during == {'can write': False, 'second run': None}
    assert write('second') == str(db)                  # the lock is gone, so now it gets in
    assert _gold_eval(db, 'SELECT scores_file, parent_weight FROM gold_eval ORDER BY rowid') == [
        ('first', 0.5), ('second', 0.5)]


def test_run_ablation_records_the_parent_weight_in_both_files(live, gold_file, tmp_path, monkeypatch):
    for env, weight in (('0', '0.0'), ('', '0.5')):
        monkeypatch.setenv('BRAIN_PARENT_WEIGHT', env)
        prefix = tmp_path / ('ablation-' + weight)
        _run_main(run_ablation, monkeypatch, '--gold', gold_file, '--out', prefix,
                  '--grid', 'hops=0,name=0-hop;hops=1,name=1-hop')
        with open(str(prefix) + '.csv', newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        assert {r['cell'] for r in rows} == {'0-hop', '1-hop'}
        assert {r['parent_weight'] for r in rows} == {weight}
        head, rule, *body = Path(str(prefix) + '.md').read_text(encoding='utf-8').splitlines()
        assert head.endswith('| parent_weight |') and head.count('|') == rule.count('|')
        assert len(body) == len(rows) and all(line.endswith('| %s |' % weight) for line in body)


def test_an_unrecorded_parent_weight_is_blank_not_zero(tmp_path):
    """Rows from an older score_grid carry no weight. 0.0 is a real setting, so it cannot stand
    in for "unknown" the way it does for the rates."""
    rows = [{'cell': '0-hop', 'cls': 'theme', 'recall': 1.0, 'mrr': 1.0, 'ndcg': 1.0}]
    summary = summarize_grid(rows, [{'name': '0-hop', 'hops': 0}], ['theme'])
    assert {r['parent_weight'] for r in summary} == {None}
    assert all(line.endswith('|  |') for line in format_markdown(summary).splitlines()[2:])
    write_csv(summary, tmp_path / 'a.csv')
    with open(tmp_path / 'a.csv', newline='', encoding='utf-8') as f:
        assert {r['parent_weight'] for r in csv.DictReader(f)} == {''}
