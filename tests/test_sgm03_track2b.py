# -*- coding: utf-8 -*-
"""Offline tests for bench/adapters/sgm03_track2b.py: fake models, hand-written notes, no download.

The notes are a small ship's log and recipe archive. Nothing here comes from bench/make_vault.py.
"""
import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')
BENCH = Path(__file__).resolve().parents[1] / 'bench'
sys.path.insert(0, str(BENCH))
import bench_core as bc  # noqa: E402

# Loaded by path: leaving bench/adapters on sys.path would break test_bench.py's name-clash test.
_spec = importlib.util.spec_from_file_location('sgm03_track2b_under_test', BENCH / 'adapters' / 'sgm03_track2b.py')
t2b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t2b)

NOTES = {
    'brig-anne': '---\ntitle: "Brig Anne"\n---\n\n# Brig Anne\n\nBrig Anne sails under [[mara-voss|Mara Voss]]. '
                 'She carries salt.\n',
    'mara-voss': '---\ntitle: "Mara Voss"\n---\n\nMara Voss was born in Tarn Harbour. Dr. Voss keeps 4.2.1 of the tide '
                 'tables.\n',
    'berth-old': '---\ntitle: "Berth order (spring)"\nstatus: superseded\nsuperseded_by: "[[berth-mid]]"\n---\n\n'
                 'The berth for the ferry is pier 3.\n',
    'berth-mid': '---\ntitle: "Berth order (summer)"\nstatus: superseded\nsuperseded_by: "[[berth-new]]"\n---\n\n'
                 'The berth for the ferry is pier 5.\n',
    'berth-new': '---\ntitle: "Berth order (autumn)"\nstatus: current\n---\n\nThe berth for the ferry is pier 9.\n',
    'rye-loaf': '---\ntitle: "Rye loaf"\n---\n\nRye loaf bakes for fifty minutes.\n',
}


def words(s):
    """Lowercase word set."""
    return set(re.findall(r'\w+', s.lower()))


def embed(texts):
    """Bag-of-words vectors over a hashed vocabulary, normalized. Deterministic across processes."""
    out = np.zeros((len(texts), 512), dtype='float32')
    for i, t in enumerate(texts):
        for w in words(t) - {'passage', 'query'}:
            out[i, sum(ord(c) * 31 ** k for k, c in enumerate(w)) % 512] = 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def overlap(question, texts):
    """Selector stand-in: number of shared words."""
    return [float(len(words(question) & words(t))) for t in texts]


def reader(margin=5.0, needle=None):
    """Reader stand-in with a fixed margin. `needle` marks the only text that holds an answer."""
    def read(question, texts, quotable):
        """One span per text."""
        out = []
        for t in texts:
            hit = needle is None or needle in t
            at = t.find(needle) if needle and hit else 0
            out.append({'span': margin if hit else -margin, 'null': 0.0, 'start': at, 'end': at + len(needle or 'x')})
        return out
    return read


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Factory: write notes, wire in the fakes, return a ready adapter."""
    def factory(notes=NOTES, selector=overlap, read=None, **kw):
        """One adapter over `notes`."""
        for old in tmp_path.glob('*.md'):
            old.unlink()
        for nid, text in notes.items():
            (tmp_path / (nid + '.md')).write_bytes(text.encode('utf-8'))

        def fake_models(self):
            """Replace every model."""
            self.encoder, self.selector = embed, selector
            self.reader = None if self.gate_model in ('none', 'reranker-only') else (read or reader())
        monkeypatch.setattr(t2b.Adapter, '_load_models', fake_models)
        a = t2b.make(**kw)
        a.setup(tmp_path, tmp_path)
        return a
    return factory


def faithful(out, notes):
    """True when every quote is verbatim in its note and the answer is part of the first quote."""
    vault = {k: bc.normalize(v) for k, v in notes.items()}
    return (all(c['quote'] in vault[c['note']] for c in out['citations'])
            and out['answer'] in out['citations'][0]['quote'] and len(out['citations']) <= 2
            and len(out['answer']) <= t2b.MAX_ANSWER)


def test_single_sentence_is_quoted_verbatim(build):
    out = build().ask('How long does rye loaf bake?')
    assert out['answer'] == 'Rye loaf bakes for fifty minutes.'
    assert out['citations'] == [{'note': 'rye-loaf', 'quote': 'Rye loaf bakes for fifty minutes.'}]
    assert out['scores']['used_pair'] is False


def test_linked_pair_answers_from_the_second_note_and_cites_both_hops(build):
    out = build(read=reader(needle='Tarn Harbour')).ask('Where was the captain Brig Anne sails under born?')
    assert out['scores']['used_pair'] is True
    assert out['answer'] == 'Mara Voss was born in Tarn Harbour.'
    assert [c['note'] for c in out['citations']] == ['mara-voss', 'brig-anne']
    assert faithful(out, NOTES)


def test_pair_quotes_the_first_hop_when_the_span_sits_there(build):
    out = build(read=reader(needle='Brig Anne sails under'), pair_margin=-50).ask('Which ship sails under Mara Voss?')
    assert out['answer'] == 'Brig Anne sails under Mara Voss.'
    assert [c['note'] for c in out['citations']] == ['brig-anne']


def test_reader_skips_a_better_ranked_sentence_that_does_not_answer(build):
    q = 'What does Brig Anne sails under Mara Voss carry?'
    out = build(read=reader(needle='salt')).ask(q)
    assert out['answer'] == 'She carries salt.'
    assert build(gate_model='none').ask(q)['answer'] != 'She carries salt.'


def test_pair_margin_holds_pairs_back(build):
    q = 'Where was the captain Brig Anne sails under born?'
    a = build(gate_model='none', pair_margin=50)
    assert len(a._decide(a._scored(q))[0]['parts']) == 1
    b = build(gate_model='none', pair_margin=-50)
    assert len(b._decide(b._scored(q))[0]['parts']) == 2


def test_gate_abstains_below_tau_and_reports_the_margin(build):
    out = build(read=reader(margin=-0.5)).ask('How long does rye loaf bake?')
    assert out['answer'] is None and out['citations'] == []
    assert out['scores']['qa_margin'] == -0.5
    assert build(read=reader(margin=-0.5), tau=-1.0).ask('How long does rye loaf bake?')['answer']


def test_gate_modes_without_a_reader(build):
    q = 'How long does rye loaf bake?'
    assert build(gate_model='none').ask(q)['answer']
    assert build(gate_model='reranker-only', rerank_floor=99).ask(q)['answer'] is None
    assert build(gate_model='reranker-only', rerank_floor=0).ask(q)['answer']


def test_entity_gate_is_optional_and_word_bounded(build):
    q = 'Where was Mar born?'                              # "Mar" sits inside "Mara"
    assert build().ask(q)['answer']
    assert build(entity_gate=True).ask(q)['answer'] is None
    assert build(entity_gate=True).ask('Where was Mara Voss born?')['answer']


def test_present_question_follows_the_whole_replacement_chain(build):
    a = build()
    now = a.ask('What is the berth for the ferry?')
    assert now['answer'] == 'The berth for the ferry is pier 9.'
    assert now['retrieved'].index('berth-new') < now['retrieved'].index('berth-old')
    then = a.ask('What was the original berth for the ferry in the spring order?')
    assert then['answer'] != now['answer']


@pytest.mark.parametrize('target', ['berth-old', 'berth-gone', 'berth-mid'])
def test_lineage_survives_self_missing_and_cyclic_targets(build, target):
    notes = dict(NOTES)
    notes['berth-mid'] = NOTES['berth-mid'].replace('berth-new', target)
    out = build(notes=notes).ask('What is the berth for the ferry?')
    assert out['answer'] and faithful(out, notes)


def test_hop_lifts_a_linked_note_with_no_shared_words(build):
    q = 'salt brig anne'
    near, far = build(), build(hop_weight=0.0)
    assert near.ask(q)['retrieved'].index('mara-voss') == 1
    near.ask(q)
    hopped = near.last_scores['mara-voss']
    far.ask(q)
    assert hopped > far.last_scores['mara-voss']


def test_superseded_by_is_not_a_hop_edge(build):
    notes = dict(NOTES)
    notes['berth-old'] += '\nSee [[berth-mid]] and [[rye-loaf]].\n'
    assert build(notes=notes).links['berth-old'] == ['rye-loaf']


def test_same_answers_in_any_order(build):
    qs = ['How long does rye loaf bake?', 'What is the berth for the ferry?', 'Where was Mara Voss born?',
          'What does Brig Anne carry?']
    a, b = build(), build()
    first = {q: a.ask(q) for q in qs}
    assert {q: b.ask(q) for q in reversed(qs)} == first


def test_sentence_splitting_keeps_quotes_whole():
    raw = ('---\r\ntitle: x\r\n---\r\n\r\n# Head\r\n\r\nDr. Voss keeps version 4.2.1 here. J. Bly wrote\r\n'
           'it down. See [[a/b.md#c|the log]] now.\r\n\r\n- First item. Second bit.\r\n- Émile left.\r\n\r\n| a | b |\r\n'
           '```\r\nnot prose.\r\n```\r\n')
    got = t2b.sentences(raw)
    assert [s for s, _ in got] == ['Dr. Voss keeps version 4.2.1 here.', 'J. Bly wrote it down.', 'See the log now.',
                                   'First item.', 'Second bit.', 'Émile left.', '| a | b |']
    assert got[2][1] == ['b']
    assert all(s in bc.normalize(raw) for s, _ in got)


def test_long_sentence_is_clipped_around_the_span(build):
    long = 'Rye loaf ' + 'rests and rests ' * 20 + 'until the bell rings at noon ' + 'and waits again ' * 20 + 'here.'
    notes = {'rye-loaf': '---\ntitle: "Rye loaf"\n---\n\n%s\n' % long}
    out = build(notes=notes, read=reader(needle='bell rings at noon')).ask('When is rye loaf ready?')
    assert 'bell rings at noon' in out['answer']
    assert faithful(out, notes)


def test_title_gives_context_but_is_never_quoted(build):
    seen = []

    def spy(question, texts):
        """Record what the selector reads."""
        seen.extend(texts)
        return overlap(question, texts)
    out = build(selector=spy).ask('What does Brig Anne carry, salt?')
    assert 'Brig Anne: She carries salt.' in seen
    assert out['answer'] == 'She carries salt.'


def test_added_title_is_outside_the_quotable_ranges(build):
    seen = {}

    def spy(question, texts, quotable):
        """Record which part of each text the reader may answer from."""
        seen.update((t, [t[a:z] for a, z in ranges]) for t, ranges in zip(texts, quotable))
        return reader()(question, texts, quotable)
    build(read=spy).ask('What does Brig Anne carry, salt?')
    assert seen['Brig Anne: She carries salt.'] == ['She carries salt.']
    assert ['Brig Anne sails under Mara Voss.', 'Mara Voss was born in Tarn Harbour.'] in seen.values()


def test_empty_note_and_empty_vault_do_not_crash(build):
    notes = {'blank': '', 'rye-loaf': NOTES['rye-loaf']}
    assert build(notes=notes).ask('How long does rye loaf bake?')['answer']
    assert build(notes={'blank': ''}).ask('Anything?')['answer'] is None


def test_info_pins_revisions_and_credits_the_reader():
    cfg = t2b.make().info()['config']
    for part in ('embedder', 'selector', 'gate'):
        assert re.fullmatch(r'[0-9a-f]{40}', cfg[part]['revision'])
    assert cfg['gate']['license'] == 'CC-BY-4.0' and 'deepset' in cfg['attribution']
    assert cfg['dtype'] == 'float32' and cfg['tau'] == 0.0


def test_info_lists_models_for_the_bakeoff_report():
    models = t2b.make(selector_model=t2b.GTE).info()['models']
    assert [m['name'] for m in models] == [t2b.E5, t2b.GTE, t2b.DEBERTA_QA]
    assert all(m['revision'] and m['license'] and m['size_mb'] for m in models)
    assert len(t2b.make(gate_model='none').info()['models']) == 2


def test_systems_is_a_literal_dict_of_valid_settings():
    tree = ast.parse((BENCH / 'adapters' / 'sgm03_track2b.py').read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == 'SYSTEMS')
    systems = ast.literal_eval(node.value)
    assert systems == t2b.SYSTEMS and 'sgm03-track2b' in systems
    for kw in systems.values():
        a = t2b.make(**kw)
        assert a.selector_model in t2b.MODELS and a.gate_model in set(t2b.MODELS) | {'none', 'reranker-only'}


def test_device_honours_the_keyword_then_the_environment(monkeypatch):
    monkeypatch.setenv('BAKEOFF_DEVICE', 'cuda')
    assert t2b.pick_device('cpu') == 'cpu'
    assert t2b.pick_device('auto') == t2b.pick_device(None) == 'cuda'


def test_no_vault_type_or_id_prefix_in_the_source():
    src = (BENCH / 'adapters' / 'sgm03_track2b.py').read_text(encoding='utf-8')
    code = re.sub(r'""".*?"""', '', src, flags=re.S)
    for word in ('project', 'tool', 'site', 'team', 'decision', 'person', 'synthetic', 'questions.jsonl', 'make_vault'):
        assert not re.search(r"['\"]%s\b" % re.escape(word), code), word


def test_teardown_releases_models(build):
    a = build()
    a.teardown()
    assert a.encoder is a.selector is a.reader is a.vectors is None
