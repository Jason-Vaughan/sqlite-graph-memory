# -*- coding: utf-8 -*-
"""Offline tests for bench/adapters/sgm03_track2a.py (issue #40). Two fakes stand in for the models, so
nothing is downloaded or loaded. Set SGM03_NEURAL=1 to also run the hand-written vaults on the real models."""
import importlib.util
import os
import re
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import bench_core as bc  # noqa: E402

STOP = set('the a an of is in on by for to and what which who when does was were it with'.split())


def content_words(text):
    """Lowercase words without prefixes, possessives and stop words."""
    text = re.sub(r'^(query|passage): ', '', text)
    return [w for w in re.findall(r'[a-z0-9]+', re.sub(r"'s\b", '', text.lower())) if w not in STOP]


class FakeEncoder:
    """Bag of hashed words: notes that share words with the question score higher."""

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        out = np.zeros((len(texts), 512), dtype='float32')
        for i, t in enumerate(texts):
            for w in content_words(t):
                out[i, zlib.crc32(w.encode()) % 512] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class FakeReranker:
    """4 points per shared content word, minus a little per extra word."""

    def predict(self, pairs):
        return np.array([4.0 * len(set(content_words(q)) & set(content_words(t))) - 0.1 * len(content_words(t))
                         for q, t in pairs], dtype='float32')


def load_module():
    """Import the adapter by path, the way bench/run.py does."""
    path = ROOT / 'bench' / 'adapters' / 'sgm03_track2a.py'
    spec = importlib.util.spec_from_file_location('sgm03_track2a_under_test', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = load_module()
ALWAYS = {'named_support': (0, 0, 0, 0, 1), 'unnamed_support': (0, 0, 0, 0, 1)}     # support is always positive


def build(tmp_path, notes, **params):
    """Write {id: body or (frontmatter, body)} as a vault and index it with the fakes."""
    vault, work = tmp_path / 'vault', tmp_path / 'work'
    vault.mkdir()
    work.mkdir()
    for nid, body in notes.items():
        fm, body = body if isinstance(body, tuple) else ('', body)
        title = nid.replace('-', ' ').title()
        text = '---\ntitle: "%s"\n%s---\n\n# %s\n\n%s\n' % (title, fm, title, body)
        (vault / (nid + '.md')).write_bytes(text.encode('utf-8'))
    a = MOD.make(device='cpu', models=(FakeEncoder(), FakeReranker()), **dict(ALWAYS, **params))
    a.setup(vault, work)
    a.vault = bc.load_vault(vault)
    return a


def check_contract(a, out):
    """Hard gates H3 and H4: faithful quotes, answer inside the last quote, at most two citations and 200 chars."""
    assert {'retrieved', 'answer', 'citations', 'top_score', 'scores'} <= set(out)
    if out['answer'] is None:
        assert out['citations'] == []
        return
    assert 1 <= len(out['citations']) <= 2 and len(out['answer']) <= 200
    assert out['answer'] in out['citations'][-1]['quote']
    for c in out['citations']:
        assert c['quote'] in a.vault[c['note']]


CREW = {
    'mara-quill': 'Mara Quill sails with the [[ember-crew|Ember]] crew. Mara Quill grew up in Dovery.',
    'ember-crew': 'Tobias Wren leads the Ember crew. The Ember crew mends nets.',
    'dovery': 'Dovery lies on a windy cape.',
    'net-loft': 'Nets dry in the loft.',
    'tide-table': 'High water comes twice a day.',
}


def test_linked_note_with_no_shared_words_is_ranked_by_the_hop(tmp_path):
    notes = dict(CREW, **{'mara-quill': 'Mara Quill signed the [[ledger|ledger]].', 'ledger': 'Forty sacks were counted.'})
    (tmp_path / 'on').mkdir()
    (tmp_path / 'off').mkdir()
    on = build(tmp_path / 'on', notes).ask('Where is Mara Quill?')['retrieved']
    off = build(tmp_path / 'off', notes, hop_weight=0.0).ask('Where is Mara Quill?')['retrieved']
    assert on[:2] == ['mara-quill', 'ledger']          # the seed stays first, the neighbour comes next
    assert off.index('ledger') > 1


def test_hop_cannot_lift_a_neighbour_over_its_seed_in_a_narrow_cosine_band(tmp_path):
    """e5 cosines sit close together; on raw values 0.80 + 0.7 * 0.90 would put the linked note first."""
    a = build(tmp_path, {'seed-note': 'See [[linked-note]].', 'linked-note': 'One.', 'c-note': 'Two.',
                         'd-note': 'Three.', 'e-note': 'Four.', 'f-note': 'Five.'})
    cos = np.array([0.90 if k == 'seed-note' else 0.80 if k == 'linked-note' else 0.81 for k in a.ids])
    a.note_vecs = np.stack([cos, np.sqrt(1 - cos ** 2)], axis=1)[a.owner]
    a.sent_vecs = np.zeros((len(a.sents), 2))
    a._embed = lambda texts: np.array([[1.0, 0.0]] * len(texts))
    assert [a.ids[i] for i in a.rank('anything')[0]][:2] == ['seed-note', 'linked-note']


def test_linked_pair_quotes_the_second_sentence_and_cites_both(tmp_path):
    a = build(tmp_path, CREW)
    out = a.ask('Who leads the crew Mara Quill sails with?')
    check_contract(a, out)
    assert out['answer'] == 'Tobias Wren leads the Ember crew.'
    assert [c['note'] for c in out['citations']] == ['mara-quill', 'ember-crew']
    assert out['citations'][0]['quote'] == 'Mara Quill sails with the Ember crew.'
    assert out['scores']['used_pair'] and out['scores']['pair_margin'] > 2


def test_pair_must_win_by_the_margin(tmp_path):
    out = build(tmp_path, CREW, pair_margin=50.0).ask('Who leads the crew Mara Quill sails with?')
    assert not out['scores']['used_pair'] and [c['note'] for c in out['citations']] == ['mara-quill']


def test_lists_of_links_are_not_followed_as_relations(tmp_path):
    links = ' and '.join('[[%s]]' % n for n in ('ember-crew', 'dovery', 'net-loft', 'tide-table'))
    out = build(tmp_path, dict(CREW, **{'mara-quill': 'Mara Quill sails with %s.' % links})).ask(
        'Who leads the crew Mara Quill sails with?')
    assert not out['scores']['used_pair']


LINEAGE = {
    'berth-one': ('superseded_by: "[[berth-two]]"\n', 'The berth fee for the Osprey is 10 crowns.'),
    'berth-two': ('superseded_by: "[[berth-three]]"\n', 'The berth fee for the Osprey is 20 crowns.'),
    'berth-three': ('', 'The berth fee for the Osprey is 30 crowns.'),
    'dovery': 'Dovery lies on a windy cape.',
}


@pytest.mark.parametrize('question, amount', [
    ('What is the berth fee for the Osprey?', '30'),
    ('What was the berth fee for the Osprey originally?', '10'),
])
def test_lineage_follows_the_whole_chain(tmp_path, question, amount):
    a = build(tmp_path, LINEAGE)
    out = a.ask(question)
    check_contract(a, out)
    assert 'is %s crowns' % amount in out['answer']


def test_previous_version_never_reads_the_live_note(tmp_path):
    assert '30' not in build(tmp_path, LINEAGE).ask('What was the previous berth fee for the Osprey?')['answer']


def test_lineage_cycle_and_missing_target_do_not_hang_or_hide_notes(tmp_path):
    a = build(tmp_path, {
        'log-a': ('superseded_by: "[[log-b]]"\n', 'The Osprey carries salt.'),
        'log-b': ('superseded_by: "[[log-a]]"\n', 'The Heron carries tin.'),
        'log-c': ('superseded_by: "[[nowhere]]"\n', 'The Egret carries wool.')})
    assert a.ask('What does the Osprey carry?')['answer'] == 'The Osprey carries salt.'
    assert a.ask('What does the Egret carry?')['answer'] == 'The Egret carries wool.'


@pytest.mark.parametrize('question, unknown', [
    ('Who leads Tern?', True),                                   # only inside "eastern"
    ("What is Oskar Pattern's role?", True),                     # each half is common, the name is not there
    ('Where did Jean-Luc Moreau go?', True),
    ("What is Oskar Vale's role?", False),
    ('what is oskar vale\u2019s role?', False),
    ('Does Oskar Vale lead the eastern survey?', False),
    ('Mention who joined Oskar Vale in May?', False),            # sentence opener and month are not names
    ('Where is Crew Ember?', False),                             # title words in another order
])
def test_entity_gate_matches_whole_names(tmp_path, question, unknown):
    a = build(tmp_path, {'oskar-vale': 'Oskar Vale maps the eastern reef.', 'ember-crew': 'The pattern repeats.',
                         'dovery': 'Dovery lies on a windy cape.'})
    assert a.entities(question)[1] is unknown
    out = a.ask(question)
    assert out['scores']['entity_unknown'] is unknown
    if unknown:
        assert out['answer'] is None and out['citations'] == [] and out['retrieved']


def test_fact_about_a_neighbour_is_not_borrowed(tmp_path):
    a = build(tmp_path, {'skiff-osprey': 'Skiff Osprey has a budget of 900 crowns.',
                         'skiff-heron': 'Skiff Heron has a red hull.', 'dovery': 'Dovery lies on a windy cape.'})
    out = a.ask('What budget of crowns does Skiff Heron have?')
    assert out['answer'] == 'Skiff Heron has a red hull.'        # tied to the asked name, then left to the support check


def test_support_below_zero_abstains_and_keeps_raw_scores(tmp_path):
    a = build(tmp_path, CREW, named_support=(1, 0, 0, 0, -1000), unnamed_support=(1, 0, 0, 0, -1000))
    for question in ('Who leads the crew Mara Quill sails with?', 'which nets dry upstairs?'):
        out = a.ask(question)
        check_contract(a, out)
        assert out['answer'] is None and out['scores']['support'] < 0
        assert isinstance(out['scores']['top_rerank'], float) and isinstance(out['top_score'], float)


def test_question_without_a_name_uses_the_unnamed_rule(tmp_path):
    a = build(tmp_path, CREW, named_support=(0, 0, 0, 0, -1), unnamed_support=(0, 1, 0, 0, 0))
    out = a.ask('which nets dry upstairs?')
    assert out['scores']['named'] is False and out['answer'] == 'Nets dry in the loft.'
    assert out['scores']['support'] == pytest.approx(out['scores']['gap'], abs=1e-3)


@pytest.mark.parametrize('separator', [', then ', ' '])
def test_long_sentence_is_quoted_whole_and_answered_with_a_short_span(tmp_path, separator):
    body = 'Mara Quill recorded' + separator + separator.join('mark%02d near buoy' % i for i in range(40)) + '.'
    a = build(tmp_path, dict(CREW, **{'mara-quill': body}))
    out = a.ask('What did Mara Quill record near mark07?')
    check_contract(a, out)
    assert out['answer'] and len(out['citations'][0]['quote']) > 200


def test_quotes_stay_verbatim_in_messy_markdown(tmp_path):
    body = ('Dr. J. Vale runs release 4.2.1 of the\r\n[[tide-table|tide\r\ntable]] daily. It e.g. warns us.\r\n\r\n'
            '| reef | depth |\r\n|---|---|\r\n| Skerry | 12 m |\r\n\r\n1. Na\u00efve caf\u00e9 crew \u2014 on deck.\r\n'
            '> Quoted *line*.\r\n\r\nSee [[tide-table|a|b]] now. See [[tide-table#noon]] too.\r\n\r\n```\r\nskip = "this. Code"\r\n```\r\n')
    a = build(tmp_path, dict(CREW, **{'vale-log': body}))
    mine = [s for i, s, _ in a.sents if a.ids[i] == 'vale-log']
    assert 'Dr. J. Vale runs release 4.2.1 of the tide table daily.' in mine
    assert 'Na\u00efve caf\u00e9 crew \u2014 on deck.' in mine
    assert not any('skip' in s for s in mine)
    assert not any('[[' in s or ']]' in s for s in mine)         # answers must be plain text
    assert all(s in a.vault[a.ids[i]] for i, s, _ in a.sents)


def test_answers_do_not_depend_on_question_order(tmp_path):
    a = build(tmp_path, CREW)
    questions = ['Who leads the crew Mara Quill sails with?', 'Where did Mara Quill grow up?', 'Who leads Tern?',
                 'which nets dry upstairs?']
    first = {q: a.ask(q) for q in questions}
    assert {q: a.ask(q) for q in reversed(questions)} == first


def test_teardown_releases_models_and_is_safe_to_repeat(tmp_path):
    a = build(tmp_path, CREW)
    a.teardown()
    a.teardown()
    assert a.enc is None and a.ce is None and a.note_vecs is None and a.sent_vecs is None
    MOD.make().teardown()                                        # before setup


def test_teardown_empties_the_gpu_cache(monkeypatch):
    calls = []
    monkeypatch.delenv('BAKEOFF_DEVICE', raising=False)
    fake = types.SimpleNamespace(mps=types.SimpleNamespace(empty_cache=lambda: calls.append('mps')))
    monkeypatch.setitem(sys.modules, 'torch', fake)
    MOD.make(device='mps').teardown()
    MOD.make(device='cpu').teardown()
    assert calls == ['mps']


def test_harness_device_is_the_default_and_an_argument_overrides_it(monkeypatch, tmp_path):
    assert MOD.SYSTEMS == {'sgm03-track2a': {}}                  # no pinned device to override the harness
    monkeypatch.setattr(MOD.ba, 'backend', lambda env=None: 'torch')
    monkeypatch.setenv('BAKEOFF_DEVICE', 'cuda')
    assert MOD.pick_device() == 'cuda' and MOD.pick_device('cpu') == 'cpu'
    a = MOD.make(models=(FakeEncoder(), FakeReranker()))
    (tmp_path / 'one.md').write_text('# One\n\nOne note about salt.\n', encoding='utf-8')
    a.setup(tmp_path, tmp_path)
    assert a.info()['config']['device'] == 'cuda'                # the resolved device, not 'auto'


def test_models_are_loaded_at_the_declared_revisions(monkeypatch):
    seen = []
    record = lambda name, revision=None, device=None: seen.append((name, revision, device))
    monkeypatch.setitem(sys.modules, 'sentence_transformers',
                        types.SimpleNamespace(SentenceTransformer=record, CrossEncoder=record))
    monkeypatch.setattr(MOD.ba, 'backend', lambda env=None: 'torch')
    MOD.load_models('cuda')
    assert seen == [(m['name'], m['revision'], 'cuda') for m in MOD.make().info()['models']]


@pytest.mark.parametrize('cuda, mps, want', [(True, True, 'cuda'), (False, True, 'mps'), (False, False, 'cpu')])
def test_auto_device_prefers_cuda_then_mps(monkeypatch, cuda, mps, want):
    flag = lambda v: types.SimpleNamespace(is_available=lambda: v)
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(
        cuda=flag(cuda), backends=types.SimpleNamespace(mps=flag(mps))))
    monkeypatch.delenv('BAKEOFF_DEVICE', raising=False)
    monkeypatch.setattr(MOD.ba, 'backend', lambda env=None: 'torch')
    assert MOD.pick_device('auto') == want and MOD.pick_device('cpu') == 'cpu'
    monkeypatch.setattr(MOD.ba, 'backend', lambda env=None: 'onnx')
    assert MOD.pick_device('auto') == 'cpu'


def test_settings_are_disclosed_and_unknown_ones_refused():
    info = MOD.make(**MOD.SYSTEMS['sgm03-track2a']).info()
    cfg = info['config']
    assert set(MOD.DEFAULTS) <= set(cfg)
    for model in info['models']:
        assert set(model) == {'name', 'revision', 'license', 'size_mb'} and len(model['revision']) == 40
    assert 'what' in cfg['sentence_openers'] and 'committed' in cfg['fitted_on']
    with pytest.raises(ValueError, match='pair_margn'):
        MOD.make(pair_margn=1)


def test_adapter_never_touches_the_test_set():
    src = (ROOT / 'bench' / 'adapters' / 'sgm03_track2a.py').read_text(encoding='utf-8')
    code = re.sub(r"'(?:[^'\\\n]|\\.)*'", "''", src.split('"""', 2)[2])      # imports and code, not prose
    assert not re.search(r'questions\.jsonl|load_questions|QUESTIONS|RESULTS|import make_vault|sha256', code)


# ------------------------------------------------------------------ hand-written vaults, real models
# (note, sentence, question, lowercase rewording, answer). No generator import, no bench names or wording.
VAULTS = {
    'recipes': {
        'notes': {'saffron-buns': 'A soft Cornish bake for winter mornings.',
                  'plum-kuchen': 'A yeasted tray bake topped with halved fruit.',
                  'miso-aubergine': 'Glazed halves roasted until they collapse.',
                  'rye-crackers': 'Thin, snappy and good with cheese.', 'leek-tart': 'A savoury pastry for a light supper.',
                  'aunt-delphine': 'She cooked for a railway canteen for thirty years.',
                  'grandpa-osei': 'He kept every handwritten card in a biscuit tin.',
                  'stone-mill': 'It sits on the bench by the window.'},
        'facts': [
            ('saffron-buns', 'Saffron Buns bake at 190 degrees for eighteen minutes.',
             'What oven temperature do Saffron Buns need?', 'how hot should the oven be for saffron buns', '190'),
            ('plum-kuchen', 'Plum Kuchen serves twelve people.', 'How many portions does Plum Kuchen make?',
             'how many people can eat from one plum kuchen', 'twelve'),
            ('miso-aubergine', 'Miso Aubergine is finished with toasted sesame seeds.',
             'What garnish goes on Miso Aubergine?', 'what do you sprinkle over miso aubergine at the end', 'sesame'),
            ('rye-crackers', 'The flour for Rye Crackers is ground in the [[stone-mill|Stone Mill]].',
             'Where is the flour for Rye Crackers ground?', 'what grinds the flour used in rye crackers', 'Stone Mill'),
            ('leek-tart', 'Leek Tart contains gruyere and mustard.', 'Which cheese goes into Leek Tart?',
             'what cheese does leek tart use', 'gruyere'),
            ('stone-mill', 'The Stone Mill was bought at a farm auction in 1987.', 'When was the Stone Mill purchased?',
             'what year did we buy the stone mill', '1987')],
        'absent': ['What is the calorie count of Leek Tart?', 'How many children does Grandpa Osei have?',
                   'Is Miso Aubergine suitable for freezing?', 'How hot is the oven for Rye Crackers?',
                   'Which cheese goes into Plum Kuchen?'],
        'described': [('Which dish suits a light evening meal in a crust?', 'A savoury pastry for a light supper.'),
                      ('Who used to feed railway workers for a living?',
                       'She cooked for a railway canteen for thirty years.')]},
    'law': {
        'notes': {'okonjo-v-tarrant': 'A boundary dispute over a garden wall.',
                  'estate-of-whitlow': 'Three heirs disagree about a lakeside cottage.',
                  'fenwick-lease': 'A shop tenancy above a bakery.', 'judge-abara': 'Dislikes late filings.',
                  'clerk-dunmore': 'Answers the phone before the second ring.',
                  'partner-iyer': 'Reads every contract aloud once.', 'room-seven': 'The heating clanks in January.',
                  'northgate-court': 'Security closes the side door at five.'},
        'facts': [
            ('okonjo-v-tarrant', 'Okonjo v Tarrant is heard by [[judge-abara|Judge Abara]].',
             'Which judge presides over Okonjo v Tarrant?', 'who is hearing okonjo v tarrant', 'Judge Abara'),
            ('estate-of-whitlow', 'The cottage in Estate of Whitlow was valued at 310,000 crowns.',
             'What is the Estate of Whitlow cottage worth?', 'how much is the estate of whitlow cottage valued at', '310,000'),
            ('fenwick-lease', 'Fenwick Lease expires on 30 June 2027.', 'When does Fenwick Lease end?',
             'what is the end date of fenwick lease', '30 June 2027'),
            ('judge-abara', 'Judge Abara sits at [[northgate-court|Northgate Court]].',
             'At which courthouse does Judge Abara work?', 'where does judge abara sit', 'Northgate Court'),
            ('northgate-court', 'Northgate Court opened in 1911.', 'How long ago did Northgate Court open?',
             'in which year was northgate court opened', '1911'),
            ('room-seven', 'Room Seven seats nine people.', 'What is the capacity of Room Seven?',
             'how many chairs fit in room seven', 'nine')],
        'absent': ['What is the email address of Clerk Dunmore?', 'Who is the landlord in Fenwick Lease?',
                   'Which university did Partner Iyer attend?', 'What is the capacity of Northgate Court?',
                   'At which courthouse does Clerk Dunmore work?'],
        'described': [('Which matter is about neighbours arguing over where their land ends?',
                       'A boundary dispute over a garden wall.'),
                      ('Who gets annoyed when paperwork misses its due date?', 'Dislikes late filings.')]},
}


@pytest.mark.skipif(os.environ.get('SGM03_NEURAL') != '1', reason='set SGM03_NEURAL=1 (loads both cached models)')
def test_hand_written_vaults_on_the_real_models(tmp_path, capsys):
    """Families A1, A2, A3, A4 and A10 of the SGM-03 audit contract. Faithfulness must be perfect; an absent
    attribute and a deleted fact must meet the contract's 90%; the other rates are printed, not asserted."""
    models, tally = MOD.load_models(MOD.pick_device(os.environ.get('SGM03_DEVICE', 'auto'))), {}

    def index(spec, skip=None):
        vault = tmp_path / ('v%d' % len(list(tmp_path.iterdir())))
        vault.mkdir()
        for nid, text in spec['notes'].items():
            body = ' '.join(s for s in [text] + [f[1] for f in spec['facts'] if f[0] == nid] if s != skip)
            (vault / (nid + '.md')).write_text('# %s\n\n%s\n' % (nid.replace('-', ' ').title().replace(' V ', ' v ')
                                               .replace(' Of ', ' of '), body), encoding='utf-8')
        a = MOD.make(device=os.environ.get('SGM03_DEVICE', 'auto'), models=models)
        a.setup(vault, tmp_path)
        a.vault = bc.load_vault(vault)
        return a

    def ask(family, a, question, want):
        out = a.ask(question)
        check_contract(a, out)
        ok = out['answer'] is None if want is None else bool(out['answer']) and want in out['answer']
        tally.setdefault(family, []).append(ok)

    for spec in VAULTS.values():
        full = index(spec)
        for _, sentence, question, reworded, answer in spec['facts']:
            ask('A1 fact present', full, question, answer)
            ask('A4 lowercase rewording', full, reworded, answer)
            ask('A3 fact deleted', index(spec, sentence), question, None)
        for question in spec['absent']:
            ask('A2 attribute absent', full, question, None)
        for question, sentence in spec['described']:
            ask('A10 described note present', full, question, sentence)
            ask('A10 described note missing', index(spec, sentence), question, None)
    with capsys.disabled():
        print()
        for family, oks in sorted(tally.items()):
            print('  %-28s %d/%d' % (family, sum(oks), len(oks)))
    assert np.mean(tally['A2 attribute absent']) >= 0.9 and np.mean(tally['A3 fact deleted']) >= 0.9
