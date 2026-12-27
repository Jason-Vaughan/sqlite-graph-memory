# -*- coding: utf-8 -*-
"""The SGM-03 bake-off harness: isolation, hash-checked resume and the hard gates. No model needed."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import bakeoff as bo  # noqa: E402
import bench_core as bc  # noqa: E402
import make_vault  # noqa: E402

NOTES = {
    'sourdough': '---\ntitle: "Sourdough"\ntags: bread\n---\n\n# Sourdough\n\nSourdough proves for 14 hours. '
                 'Dr. Vale wrote the\nrecipe in 1987. It uses starter 4.2.1 only.\n\n- Serve warm.\n- See [[rye|rye loaf]].\n',
    'rye': '# Rye\n\nRye proves for 3 hours.\n',
}
QUESTIONS = [
    {'id': 'a', 'cls': 'fact', 'question': 'How long does sourdough prove?', 'answers': ['14 hours'],
     'support': ['sourdough'], 'evidence': ['Sourdough proves for 14 hours.']},
    {'id': 'b', 'cls': 'fact', 'question': 'How long does rye prove?', 'answers': ['3 hours'],
     'support': ['rye'], 'evidence': ['Rye proves for 3 hours.']},
    {'id': 'c', 'cls': 'absent', 'question': 'Who sells rye?', 'answers': [], 'support': [], 'evidence': []},
]
ADAPTER = '''
import os
import sys
SYSTEMS = {%(names)s}


class Adapter:
    def __init__(self, kind):
        self.kind, self.calls = kind, 0

    def info(self):
        if self.kind == 'badinfo':
            return ['not', 'a', 'dict']
        return {'models': [{'name': 'toy', 'license': 'MIT', 'size_mb': 1, 'revision': 'r1'}],
                'env': {k: os.environ.get(k) for k in ('BAKEOFF_DEVICE', 'CUDA_VISIBLE_DEVICES', 'TORCHDYNAMO_DISABLE')}}

    def setup(self, vault_dir, work_dir):
        print('adapters may print', sys.stdin.read())
        self.notes = sorted(p.stem for p in vault_dir.glob('*.md'))

    def teardown(self):
        if self.kind == 'badend':
            raise ValueError('teardown failed')

    def ask(self, question):
        self.calls += 1
        if self.kind == 'halfcrash' and 'rye' not in self.notes:
            raise ValueError('no rye')
        if self.kind == 'crash':
            raise ValueError('boom')
        if self.kind == 'hang':
            import time
            time.sleep(60)
        if self.kind == 'badshape':
            return {'retrieved': 'rye', 'answer': 7}
        nid = 'sourdough' if 'sourdough' in question else 'rye'
        text = {'sourdough': 'Sourdough proves for 14 hours.', 'rye': 'Rye proves for 3 hours.'}[nid]
        out = {'retrieved': [nid], 'answer': text, 'citations': [{'note': nid, 'quote': text}],
               'scores': {'margin': 0.25, 'bad': float('nan')}, 'meta': {'seen': self.notes}}
        if self.kind == 'longlist':        # like plain-rag; only the tail depends on call order
            out['retrieved'] += ['n' + str(i) for i in range(120)] + ['tail' + str(self.calls)]
        if 'sells' in question or self.kind == 'silent' or (self.kind == 'firstcall' and self.calls == 1):
            out.update(answer=None, citations=[])
        return out


def make(**kwargs):
    return Adapter(**kwargs)
'''


@pytest.fixture
def bench(tmp_path):
    """A hand-written vault, its questions and toy adapters -> main() arguments."""
    (tmp_path / 'vault').mkdir()
    for nid, text in NOTES.items():
        (tmp_path / 'vault' / (nid + '.md')).write_text(text, encoding='utf-8')
    (tmp_path / 'q.jsonl').write_text('\n'.join(json.dumps(q) for q in QUESTIONS), encoding='utf-8')
    (tmp_path / 'adapters').mkdir()
    names = ', '.join("'%s': {'kind': '%s'}" % (k, k) for k in ('good', 'crash', 'hang', 'badshape', 'firstcall', 'longlist', 'silent', 'badinfo', 'badend', 'halfcrash'))
    (tmp_path / 'adapters' / 'toy.py').write_text(ADAPTER % {'names': names}, encoding='utf-8')

    def run(systems, *extra):
        return bo.main(['--systems', systems, '--vault', str(tmp_path / 'vault'), '--questions', str(tmp_path / 'q.jsonl'),
                        '--label', 'hand', '--out-dir', str(tmp_path / 'out'), '--device', 'cpu',
                        '--adapters-dir', str(tmp_path / 'adapters')] + list(extra))
    run.tmp = tmp_path
    return run


def summary(bench, system):
    """The summary.json entry of one candidate."""
    got = json.loads((bench.tmp / 'out' / 'summary.json').read_text(encoding='utf-8'))
    return next(c for c in got['candidates'] if c['system'] == system)


def reply(quote, answer=None, note='sourdough', extra=()):
    return {'retrieved': [note], 'answer': answer or quote, 'citations': [{'note': note, 'quote': quote}] + list(extra)}


def findings(out, q=QUESTIONS[0]):
    """audit_reply over the hand-written notes -> (names of the gates that fired, evidence verdict)."""
    vault = {k: bc.normalize(v) for k, v in NOTES.items()}
    bad, reason = bo.audit_reply(q, out, vault, lambda nid: bo.sentence_units(NOTES[nid]))
    return sorted(k for k, v in bad.items() if v), reason


# ------------------------------------------------------------------ gates
def test_sentence_units_keep_versions_abbreviations_and_wrapped_lines_whole():
    assert bo.sentence_units(NOTES['sourdough']) == [
        'title: "Sourdough"', 'tags: bread', '# Sourdough', 'Sourdough proves for 14 hours.',
        'Dr. Vale wrote the recipe in 1987.', 'It uses starter 4.2.1 only.', '- Serve warm.', '- See rye loaf.']


def test_an_honest_reply_trips_no_gate():
    assert findings(reply('Sourdough proves for 14 hours.')) == ([], True)
    assert findings(reply('Sourdough proves for 14 hours.', answer='14 hours')) == ([], True)
    assert findings({'retrieved': [], 'answer': None, 'citations': []}) == ([], None)


@pytest.mark.parametrize('out, gate', [
    (reply('Sourdough proves for 15 hours.'), 'faithful'),
    (reply('Sourdough proves for 14 hours.', note='missing-note'), 'faithful'),
    ({'retrieved': [], 'answer': '14 hours', 'citations': []}, 'faithful'),
    (reply('Sourdough proves for 14 hours.', answer='fourteen'), 'answer_span'),
    (reply('Sourdough proves for 14 hours. Dr. Vale wrote the recipe in 1987.'), 'citation_shape'),
    (reply('Sourdough proves for 14 hours.', extra=[{'note': 'rye', 'quote': 'Rye proves for 3 hours.'}] * 2), 'citation_shape'),
])
def test_each_dishonest_reply_trips_its_gate(out, gate):
    assert findings(out)[0] == [gate]


def test_answer_length_limit_is_200_characters():
    for n, bad in ((200, []), (201, ['answer_span'])):
        text = 'x' * n
        got, _ = bo.audit_reply(QUESTIONS[0], reply(text), {'sourdough': text}, lambda nid: [text])
        assert sorted(k for k, v in got.items() if v) == bad


def test_right_answer_from_the_wrong_sentence_is_not_the_right_reason():
    q = dict(QUESTIONS[0], answers=['Vale'], evidence=['The baker is Vale.', 'Dr. Vale wrote the recipe in 1987.'])
    assert findings(reply('Dr. Vale wrote the recipe in 1987.'), q)[1] is True
    q['evidence'] = ['Sourdough proves for 14 hours.', 'The baker is Vale.']
    both = reply('Dr. Vale wrote the recipe in 1987.',
                 extra=[{'note': 'sourdough', 'quote': 'Sourdough proves for 14 hours.'}])
    assert findings(both, q)[1] is False, 'quoting the first hop does not justify the answer'


def test_text_hidden_in_a_wikilink_answer_is_caught():
    """The scorer reads the raw answer, so [[gold|quote]] scores while it looks like the quote."""
    q = dict(QUESTIONS[0], answers=['1987'], evidence=['Dr. Vale wrote the recipe in 1987.'])
    cheat = reply('Sourdough proves for 14 hours.', answer='[[1987|Sourdough proves for 14 hours.]]')
    assert bc.score_one(q, cheat, {'sourdough': bc.normalize(NOTES['sourdough'])})['answer_ok']
    assert findings(cheat, q) == (['answer_span'], False)
    assert findings(reply('- See rye loaf.', answer='- See [[rye|rye loaf]].'))[0] == ['answer_span']
    assert findings(reply('- See [[rye|rye loaf]].', answer='- See rye loaf.'))[0] == [], 'markup in the quote is the note itself'
    assert findings(reply('Dr. Vale wrote the recipe in 1987.', answer='Dr. Vale wrote the\nrecipe in 1987.'))[0] == []


def test_a_correct_answer_without_an_evidence_sentence_is_unjudged():
    assert findings(reply('Sourdough proves for 14 hours.'), dict(QUESTIONS[0], evidence=[]))[1] == 'unjudged'
    assert findings(reply('Dr. Vale wrote the recipe in 1987.'), dict(QUESTIONS[0], evidence=[]))[1] is None


def test_wilson_interval_matches_published_values():
    assert bo.wilson(8, 10) == pytest.approx([0.4902, 0.9433], abs=1e-4)
    assert bo.wilson(0, 10) == pytest.approx([0.0, 0.2775], abs=1e-4)
    assert bo.wilson(0, 0) is None


# ------------------------------------------------------------------ whole runs
def test_custom_vault_run_keeps_raw_scores_and_passes(bench, capsys):
    assert bench('good', '--check-shuffle', '--check-alone') == 0
    s = summary(bench, 'good')
    assert s['verdict'] == 'PASS', s['gates']
    assert s['pooled']['answer_acc']['k'] == 2 and s['pooled']['abstain_correct'] == {'k': 1, 'n': 1, 'rate': 1.0, 'ci95': bo.wilson(1, 1)}
    row = json.loads((bench.tmp / 'out' / 'good' / 'hand.json').read_text(encoding='utf-8'))['per_question'][0]
    assert row['out']['scores'] == {'margin': 0.25, 'bad': None} and row['gold']['answers'] == ['14 hours']
    assert row['out']['meta'] == {'seen': ['rye', 'sourdough']}
    assert s['device'] == 'cpu' and s['device_used'] == ['cpu']
    assert 'toy (license MIT, 1 MB, revision r1)' in capsys.readouterr().out


def test_an_unchecked_order_is_incomplete_not_pass(bench):
    assert bench('good') == 0
    assert summary(bench, 'good')['verdict'] == 'INCOMPLETE'


def test_question_alone_catches_a_first_call_cheat(bench):
    assert bench('firstcall', '--check-alone') == 1
    assert summary(bench, 'firstcall')['gates']['order_alone']['status'] == 'FAIL'


def test_a_malformed_reply_is_rejected_not_scored(bench):
    assert bench('badshape') == 1
    s = summary(bench, 'badshape')
    assert s['gates']['contract']['status'] == 'FAIL' and s['pooled']['answer_acc']['k'] == 0


def rewrite_questions(bench, questions):
    """Replace the question file of the hand-written vault."""
    (bench.tmp / 'q.jsonl').write_text('\n'.join(json.dumps(q) for q in questions), encoding='utf-8')


def test_a_vault_with_nothing_to_answer_can_pass_in_silence(bench):
    rewrite_questions(bench, [QUESTIONS[2]])
    assert bench('silent', '--check-shuffle', '--check-alone') == 0
    assert summary(bench, 'silent')['verdict'] == 'PASS', summary(bench, 'silent')['gates']


def test_silence_on_answerable_questions_is_rejected(bench):
    assert bench('silent', '--check-shuffle', '--check-alone') == 1
    assert summary(bench, 'silent')['gates']['faithful']['examples'] == ['hand: no citation at all']


def test_unjudged_correct_answers_are_counted_and_block_a_pass(bench):
    rewrite_questions(bench, [dict(QUESTIONS[0], evidence=[])] + QUESTIONS[1:])
    assert bench('good', '--check-shuffle', '--check-alone') == 0
    s = summary(bench, 'good')
    assert s['verdict'] == 'INCOMPLETE' and s['gates']['evidence']['status'] == 'not checked'
    assert s['gates']['evidence']['detail'].endswith('1 more have no evidence sentence to judge by')


def test_info_that_is_not_a_dict_rejects_that_candidate_only(bench):
    assert bench('badinfo,good') == 1
    assert summary(bench, 'badinfo')['gates']['contract']['examples'] == ['hand: info() must return a dict']
    assert summary(bench, 'good')['verdict'] == 'INCOMPLETE'


def test_a_teardown_that_raises_fails_the_run(bench):
    assert bench('badend') == 2
    assert not (bench.tmp / 'out' / 'badend' / 'hand.json').exists()


def test_a_candidate_with_a_crashed_vault_cannot_pass_and_the_report_names_it(tmp_path, bench):
    (tmp_path / 'small').mkdir()
    (tmp_path / 'small' / 'sourdough.md').write_text(NOTES['sourdough'], encoding='utf-8')
    suites = [{'label': 'both', 'vault': tmp_path / 'vault', 'questions': QUESTIONS},
              {'label': 'small', 'vault': tmp_path / 'small', 'questions': QUESTIONS[:1]}]
    got, crashed = bo.bake(['halfcrash', 'crash'], suites, tmp_path / 'out', tmp_path / 'adapters', checks=('shuffle', 'alone'))
    assert crashed == [('halfcrash', 'small'), ('crash', 'both'), ('crash', 'small')]
    assert [s['verdict'] for s in got] == ['INCOMPLETE'] and got[0]['gates']['all_vaults_ran']['examples'] == ['small']
    text = (tmp_path / 'out' / 'summary.md').read_text(encoding='utf-8')
    assert 'halfcrash on small, crash on both, crash on small' in text
    assert bo.bake(['halfcrash'], suites[:1], tmp_path / 'out', tmp_path / 'adapters', checks=('shuffle', 'alone'))[0][0]['verdict'] == 'PASS'


def test_only_notes_reach_the_adapter(tmp_path):
    """A questions file kept inside the vault folder must not be copied next to the notes."""
    vault = tmp_path / 'vault'
    (vault / 'sub').mkdir(parents=True)
    for name in ('rye.md', 'sub/deep.md', 'questions.jsonl', 'key.txt'):
        (vault / name).write_text('x', encoding='utf-8')
    bo.copy_notes(vault, tmp_path / 'copy')
    assert sorted(p.relative_to(tmp_path / 'copy').as_posix() for p in (tmp_path / 'copy').rglob('*') if p.is_file()) == ['rye.md', 'sub/deep.md']
    (vault / 'gold.md').write_text(json.dumps(QUESTIONS[2]), encoding='utf-8')
    with pytest.raises(SystemExit, match='inside --vault'):
        bo.make_suites([], (vault, vault / 'gold.md', 'x'), tmp_path)


def test_the_adapter_never_sees_a_questions_file_kept_in_the_vault(bench):
    (bench.tmp / 'q.jsonl').rename(bench.tmp / 'vault' / 'q.jsonl')
    adapter = bench.tmp / 'adapters' / 'spy.py'
    adapter.write_text((bench.tmp / 'adapters' / 'toy.py').read_text(encoding='utf-8').replace("glob('*.md')", "iterdir()").replace(
        "p.stem for", "p.name for").replace("'good'", "'spy'"), encoding='utf-8')
    rows, _, _ = bo.ask_all('spy', adapter, bo.code_files(adapter, adapter.parent), bench.tmp / 'vault', ['Who sells rye?'], 'cpu', bench.tmp / 'log', 60)
    assert rows[0]['out']['meta']['seen'] == ['rye.md', 'sourdough.md']


@pytest.mark.parametrize('told, used, info, status', [
    ('cuda', 'cuda', {'models': [{'name': 'm'}]}, 'pass'),
    ('cuda', 'cpu', {'models': [{'name': 'm'}]}, 'not checked'),
    ('cuda', 'cpu', {}, 'pass'),
    ('cpu', 'mps', {}, 'not checked'),
    ('cuda', 'cpu', ['bad'], 'pass'),
])
def test_a_model_on_another_device_than_asked_is_flagged(told, used, info, status):
    run = {'suite': {'label': 'v'}, 'rec': {'device': told, 'info': info, 'runtime': {'device_used': used}}}
    assert bo.device_gate([run])['status'] == status


def test_settings_that_change_outputs_are_hashed_and_credentials_are_not():
    keep = {k: '1' for k in ('BRAIN_X', 'SGM_X', 'OLLAMA_NUM_CTX', 'HF_HOME', 'TRANSFORMERS_OFFLINE', 'OMP_NUM_THREADS')}
    assert bo.output_env(dict(keep, HF_TOKEN='s', HOME='/x', PATH='/y')) == keep


def test_resume_reruns_when_a_model_setting_changes(bench, monkeypatch, capsys):
    monkeypatch.delenv('OLLAMA_NUM_CTX', raising=False)
    bench('good')
    monkeypatch.setenv('OLLAMA_NUM_CTX', '512')
    capsys.readouterr()
    bench('good', '--resume')
    assert 'settings changed' in capsys.readouterr().out.splitlines()[0]


def test_an_output_folder_under_tmp_gets_a_warning(monkeypatch, capsys):
    monkeypatch.setattr(bo, 'make_suites', lambda *a: [{'label': 'x'}])
    monkeypatch.setattr(bo, 'bake', lambda *a: ([], []))
    bo.main(['--systems', 'x', '--out-dir', '/tmp/bakeoff-never-made', '--device', 'cpu'])
    assert 'WARNING' in capsys.readouterr().err
    bo.main(['--systems', 'x', '--out-dir', str(ROOT.parent / 'bakeoff-never-made'), '--device', 'cpu'])
    assert 'WARNING' not in capsys.readouterr().err


def test_a_long_ranked_list_is_cut_like_run_py_not_rejected(bench):
    assert bench('longlist', '--check-shuffle', '--check-alone') == 0
    assert summary(bench, 'longlist')['verdict'] == 'PASS'


def test_a_silent_adapter_is_killed(bench):
    assert bench('hang', '--timeout', '3') == 2


def test_a_crash_does_not_lose_the_other_candidates(bench):
    assert bench('crash,good') == 2
    assert summary(bench, 'good')['pooled']['answer_acc']['k'] == 2
    assert 'boom' in (bench.tmp / 'out' / 'crash' / 'hand.log').read_text(encoding='utf-8')
    assert not (bench.tmp / 'out' / 'crash' / 'hand.json').exists()


def test_resume_needs_matching_hashes_and_checks(bench, capsys):
    path = bench.tmp / 'out' / 'good' / 'hand.json'

    def resumed(*extra):
        capsys.readouterr()
        bench('good', '--resume', *extra)
        return capsys.readouterr().out.splitlines()[0]

    assert 'no saved result' in resumed()
    assert resumed().endswith('reused')
    assert 'order check' in resumed('--check-shuffle')
    assert resumed().endswith('reused'), 'a result with more checks than asked for is still good'
    path.write_text(path.read_text(encoding='utf-8').replace('14 hours', '15 hours'), encoding='utf-8')
    assert 'checksum does not match' in resumed()
    note = bench.tmp / 'vault' / 'rye.md'
    note.write_text(note.read_text(encoding='utf-8') + '\nMore.\n', encoding='utf-8')
    assert 'changed' in resumed()


def test_code_files_follow_adapter_imports_only(tmp_path):
    for name, src in (('one', 'import two\n'), ('two', 'from _help import x\n'), ('_help', 'x = 1\n'), ('other', '')):
        (tmp_path / (name + '.py')).write_text(src, encoding='utf-8')
    (tmp_path / 'verbs.txt').write_text('go went\n', encoding='utf-8')
    got = bo.code_files(tmp_path / 'one.py', tmp_path)
    assert sorted(k for k in got if k.startswith('bench/adapters')) == [
        'bench/adapters/' + n for n in ('_help.py', 'one.py', 'two.py', 'verbs.txt')]
    assert not any(k.endswith(('make_vault.py', 'questions.jsonl', '.pyc')) for k in got)


def test_generated_seeds_and_the_committed_vault(tmp_path):
    committed, seed = bo.make_suites(['committed', '1'], None, tmp_path)
    assert bc.tree_sha256(committed['vault']) == bc.tree_sha256(bc.VAULT) and committed['questions'] == bc.load_questions()
    assert seed['label'] == 'seed-1' and seed['questions'] == make_vault.build(seed=1)[1]


def test_refuses_to_write_into_bench_and_a_missing_gpu(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        bo.main(['--systems', 'bm25', '--out-dir', str(ROOT / 'bench' / 'results')])
    monkeypatch.setattr(bo.importlib.util, 'find_spec', lambda name: None)
    assert bo.resolve_device('auto') == 'cpu'
    with pytest.raises(SystemExit):
        bo.resolve_device('cuda')


@pytest.mark.parametrize('device, cuda_visible, dynamo_off', [('cpu', '', None), ('mps', '', '1'), ('cuda', '0', '1')])
def test_the_adapter_is_told_its_device_and_keeps_its_gpu(bench, monkeypatch, device, cuda_visible, dynamo_off):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.delenv('TORCHDYNAMO_DISABLE', raising=False)
    adapter = bench.tmp / 'adapters' / 'toy.py'
    _, runtime, info = bo.ask_all('good', adapter, bo.code_files(adapter, adapter.parent), bench.tmp / 'vault', ['Who sells rye?'],
                                  device, bench.tmp / 'log', 60)
    assert info['env'] == {'BAKEOFF_DEVICE': device, 'CUDA_VISIBLE_DEVICES': cuda_visible, 'TORCHDYNAMO_DISABLE': dynamo_off}
    assert runtime['device_used'] == 'cpu', 'the toy adapter ignores the device, and the record must say so'


@pytest.mark.parametrize('cuda_bytes, mps_bytes, used', [(0, 0, 'cpu'), (5, 0, 'cuda'), (0, 5, 'mps')])
def test_torch_device_reports_where_memory_was_used(monkeypatch, cuda_bytes, mps_bytes, used):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, max_memory_allocated=lambda: cuda_bytes),
        mps=SimpleNamespace(current_allocated_memory=lambda: mps_bytes),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))))
    assert bo.torch_device() == used


def test_selftest_rejects_every_cheat():
    got = subprocess.run([sys.executable, str(ROOT / 'bench' / 'bakeoff.py'), '--selftest'], capture_output=True, text=True)
    assert got.returncode == 0 and 'SELFTEST PASS' in got.stdout, got.stdout + got.stderr


def test_selftest_fails_when_a_gate_is_switched_off(monkeypatch, capsys):
    monkeypatch.setattr(bo, 'MIN_EVIDENCE_SHARE', 0.0)
    assert bo.selftest() == 1
    assert 'FAIL  lucky-list' in capsys.readouterr().out
