# -*- coding: utf-8 -*-
"""bakeoff.py — run candidate systems over several generated vaults and audit every answer.

    python bench/bakeoff.py --systems tangleclaw-style --seeds 1,2 --out-dir DIR --check-shuffle
    python bench/bakeoff.py --systems a,b --out-dir DIR --device cuda --resume      # restart-safe
    python bench/bakeoff.py --systems a --out-dir DIR --vault V --questions Q.jsonl --label sealed
    python bench/bakeoff.py --selftest                                              # cheats must be rejected

It never writes to bench/: the leaderboard still comes from run.py. Metrics come from
bench_core.score, the only scorer. What this file adds is isolation, resume and the hard gates.

ISOLATION. Each candidate runs in its own process, inside a temporary tree that holds only its
own code, the package source and the notes. Questions are sent one at a time, as text. Gold
answers, question ids, the generator and the committed results are not in that tree. This stops
accidental and casual leaks. It is not a security boundary: an adapter can still open an absolute
path, so a source review is still needed.

WHAT AN ADAPTER MAY ADD (all optional)
    ask()   'top_score', 'scores', 'meta': saved untouched, so a threshold can be re-fitted from
            the JSON files without running the model again
    info()  'models': [{'name', 'revision', 'license', 'size_mb'}]: shown in the report
    env     BAKEOFF_DEVICE is 'cpu', 'mps' or 'cuda', already resolved from --device

DEVICE. Each result records 'device' (what the adapter was told to use) and runtime.device_used
(where torch really held memory in the adapter's process). They differ when an adapter ignores
BAKEOFF_DEVICE. ONNX Runtime, Ollama and an adapter's own child processes are not seen, and read as cpu.
The device gate then stays 'not checked': a person has to confirm where such a model ran.

VERDICT. REJECT: a gate failed. INCOMPLETE: a vault crashed, or something could not be checked.
PASS: every gate was checked on every vault.

FILES. <out-dir>/<system>/<label>.json holds the raw outputs and the questions with their gold;
<label>.json.sha256 is its checksum. --resume reuses a file only if the checksum matches its
bytes AND its digest matches the code, notes, questions, packages, settings and device of this
run. Scores are always recomputed from the raw outputs. A model that changes behind an unpinned
name is not detected: pin revisions in the adapter.

EXIT CODE: 0 no gate failed, 1 a candidate was rejected, 2 a run crashed or could not start.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_core as bc  # noqa: E402

SCHEMA = 'memory-bench/bakeoff@1'
DEV_SEEDS = '1,2,3,4,5'
MAX_ANSWER_CHARS = 200
MAX_QUOTES = 2
MIN_EVIDENCE_SHARE = 0.95
EXTRAS = ('top_score', 'scores', 'meta')
# Settings that can change a model's output, so --resume must not reuse a result made under others.
ENV_PREFIXES = ('BRAIN_', 'SGM_', 'OLLAMA_', 'HF_', 'HUGGINGFACE_', 'TRANSFORMERS_', 'SENTENCE_TRANSFORMERS_', 'TOKENIZERS_',
                'OMP_', 'MKL_', 'OPENBLAS_', 'VECLIB_', 'TORCH_', 'PYTORCH_', 'CUDA_', 'CUBLAS_', 'ORT_')
LABEL_RX = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
FRONT_RX = re.compile(r'\A---\r?\n(.*?)\r?\n---\r?\n', re.S)
# A full stop after one of these does not end a sentence.
ABBREV_RX = re.compile(r'(?:^|[\s(])(?:[A-Z]|Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|No|vs|etc|approx|e\.g|i\.e)\.$')


# ------------------------------------------------------------------ worker (runs isolated)
def plain_json(x):
    """Turn adapter output into plain JSON values: numpy numbers become floats, NaN becomes null."""
    if hasattr(x, 'tolist'):
        x = x.tolist()
    if isinstance(x, dict):
        return {str(k): plain_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain_json(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x if x is None or isinstance(x, (bool, int, float, str)) else str(x)


def peak_rss_mb():
    """Largest resident memory of this process or any finished child, in MB (None on Windows)."""
    try:
        import resource
    except ImportError:
        return None
    unit = 1 if sys.platform == 'darwin' else 1024
    return round(max(resource.getrusage(w).ru_maxrss for w in
                     (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) * unit / 1e6, 1)


def torch_device():
    """The GPU on which this process holds or held torch memory, else 'cpu'. Never imports torch."""
    torch = sys.modules.get('torch')
    if torch and torch.cuda.is_available() and torch.cuda.max_memory_allocated() > 0:
        return 'cuda'
    if torch and torch.backends.mps.is_available() and torch.mps.current_allocated_memory() > 0:
        return 'mps'
    return 'cpu'


def worker(adapter_file, system, vault_dir, work_dir):
    """Serve one adapter: one JSON question per input line, one JSON reply per output line."""
    # Keep the pipes private, so an adapter that prints or reads stdin cannot break the protocol.
    inp, out = os.fdopen(os.dup(0), encoding='utf-8'), os.fdopen(os.dup(1), 'w', encoding='utf-8')
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(2, 1)

    def reply(obj):
        out.write(json.dumps(plain_json(obj), ensure_ascii=False) + '\n')
        out.flush()

    spec = importlib.util.spec_from_file_location('bakeoff_adapter', adapter_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    adapter = mod.make(**mod.SYSTEMS[system])
    try:
        t0 = time.perf_counter()
        adapter.setup(Path(vault_dir), Path(work_dir))
        setup_sec, used = round(time.perf_counter() - t0, 3), torch_device()
        reply({'setup_sec': setup_sec, 'info': adapter.info()})
        for line in inp:
            question = json.loads(line)
            t0 = time.perf_counter()
            got = adapter.ask(question)
            reply({'out': got, 'sec': round(time.perf_counter() - t0, 6)})
        reply({'peak_rss_mb': peak_rss_mb(), 'device_used': used if used != 'cpu' else torch_device()})
    finally:
        if callable(getattr(adapter, 'teardown', None)):
            adapter.teardown()


# ------------------------------------------------------------------ candidate code
def find_adapter(system, adapters_dir):
    """Path of the adapter whose SYSTEMS dict names `system`. Parsed, never imported here."""
    for p in sorted(Path(adapters_dir).glob('*.py')):
        for node in ast.parse(p.read_text(encoding='utf-8')).body:
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                    and any(getattr(t, 'id', None) == 'SYSTEMS' for t in node.targets)
                    and any(getattr(k, 'value', None) == system for k in node.value.keys)):
                return p
    raise SystemExit('no adapter in %s has a literal SYSTEMS dict naming %r' % (adapters_dir, system))


def code_files(adapter, adapters_dir):
    """{path in the isolated tree: source file} for everything the candidate can import.

    Exactly these files are copied and exactly these are hashed, so an import this misses fails
    loudly in the isolated run instead of going stale silently on --resume."""
    adapters_dir = Path(adapters_dir)
    todo, seen = [Path(adapter)], {}
    while todo:
        p = todo.pop()
        if p.name in seen:
            continue
        seen[p.name] = p
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            todo += [q for q in (adapters_dir / (n.split('.')[0] + '.py') for n in names) if q.exists()]
    files = {'bench/adapters/' + n: p for n, p in seen.items()}
    for p in adapters_dir.rglob('*'):                      # data files an adapter may load
        if p.is_file() and p.suffix not in ('.py', '.pyc'):
            files['bench/adapters/' + p.relative_to(adapters_dir).as_posix()] = p
    for p in (HERE.parent / 'src').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            files[p.relative_to(HERE.parent).as_posix()] = p
    files['bench/bench_core.py'] = HERE / 'bench_core.py'
    return files


def output_env(environ):
    """The environment variables that can change raw outputs. Credentials are left out: they cannot."""
    return {k: v for k, v in environ.items() if k.startswith(ENV_PREFIXES) and not k.endswith(('TOKEN', '_KEY'))}


def run_digest(system, files, suite, device):
    """Hash of everything that can change the raw outputs, except weights behind an unpinned name."""
    dists = {'%s==%s' % (d.metadata['Name'], d.version) for d in importlib.metadata.distributions()}
    parts = {
        'schema': SCHEMA, 'system': system, 'device': device,
        'code': {k: bc.file_sha256(p) for k, p in files.items()},
        'harness': [inspect.getsource(f) for f in (plain_json, torch_device, worker, copy_notes, ask_all, scored_part, run_pair)],
        'vault': bc.tree_sha256(suite['vault']),
        'questions': suite['questions'],
        'python': sys.version, 'platform': [platform.system(), platform.machine()],
        'packages': sorted(dists),
        'env': output_env(os.environ),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode('utf-8')).hexdigest()


def resolve_device(asked):
    """'auto' -> the best device torch reports here. An explicit GPU that is missing is an error."""
    if asked == 'cpu':
        return 'cpu'
    found = ['cpu']
    if importlib.util.find_spec('torch'):
        code = ("import torch; print('cuda' if torch.cuda.is_available() else "
                "'mps' if torch.backends.mps.is_available() else 'cpu')")
        got = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        found = got.stdout.split()[-1:] or found
    if asked not in ('auto', found[0]):
        raise SystemExit('--device %s asked for, but torch reports %s' % (asked, found[0]))
    return found[0]


# ------------------------------------------------------------------ one isolated run
def copy_notes(vault_dir, dest):
    """Copy only the .md notes. Anything else in the folder may be gold, such as a questions file."""
    vault_dir, dest = Path(vault_dir), Path(dest)
    dest.mkdir()
    for p in vault_dir.rglob('*.md'):
        if p.is_file():
            (dest / p.relative_to(vault_dir)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest / p.relative_to(vault_dir))


def ask_all(system, adapter, files, vault_dir, questions, device, log, timeout, hash_seed='0'):
    """Run one fresh process over `questions` (text only) -> (outputs in the same order, runtime, info)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        for rel, src in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / rel)
        shutil.copyfile(__file__, root / 'bench' / 'bakeoff.py')
        copy_notes(vault_dir, root / 'notes')
        (root / 'work').mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ('PWD', 'OLDPWD', 'PYTHONPATH')}
        env.update(BAKEOFF_DEVICE=device, PYTHONHASHSEED=hash_seed, PYTHONIOENCODING='utf-8')
        if device != 'cuda':
            env['CUDA_VISIBLE_DEVICES'] = ''
        if device != 'cpu':
            env['TORCHDYNAMO_DISABLE'] = '1'    # gte-reranker-modernbert compiles itself, which needs a C compiler
        cmd = [sys.executable, str(root / 'bench' / 'bakeoff.py'), '--worker',
               str(root / 'bench' / 'adapters' / Path(adapter).name), system, str(root / 'notes'), str(root / 'work')]
        with open(log, 'a', encoding='utf-8') as err, subprocess.Popen(
                cmd, cwd=str(root), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=err, encoding='utf-8') as proc:

            def read():
                """Next reply; the process is killed if it stays silent for `timeout` seconds."""
                timer = threading.Timer(timeout, proc.kill)
                timer.start()
                try:
                    line = proc.stdout.readline()
                finally:
                    timer.cancel()
                if not line:
                    raise RuntimeError('%s stopped without a reply (crash or %ss timeout), see %s' % (system, timeout, log))
                return json.loads(line)

            try:
                start, rows = read(), []
                for q in questions:
                    try:
                        proc.stdin.write(json.dumps(q) + '\n')
                        proc.stdin.flush()
                    except OSError:
                        pass        # the process is gone: read() reports it with the log path
                    rows.append(read())
                proc.stdin.close()
                end = read()
                code = proc.wait(timeout)       # a teardown that hangs must not hang the bake-off
                if code:
                    raise RuntimeError('%s answered everything, then exited with code %s (teardown?), see %s' % (system, code, log))
            except BaseException:
                proc.kill()
                raise
    runtime = {'setup_sec': start['setup_sec'], 'peak_rss_mb': end['peak_rss_mb'], 'device_used': end['device_used'],
               'sec_per_question': round(sum(r['sec'] for r in rows) / max(len(rows), 1), 6)}
    return rows, runtime, start['info']


def scored_part(row):
    """The part of a reply that must not depend on question order."""
    out = row['out'] if isinstance(row['out'], dict) else {'malformed': row['out']}
    part = {k: out.get(k) for k in ('retrieved', 'answer', 'citations', 'malformed')}
    if isinstance(part['retrieved'], list):
        part['retrieved'] = part['retrieved'][:bc.MAX_RETRIEVED]      # what run.py would publish
    return part


def run_pair(system, adapter, files, suite, device, log, timeout, checks):
    """Raw record of one (candidate, vault): the outputs, plus the order checks that were asked for."""
    qs = suite['questions']
    texts = [q['question'] for q in qs]
    Path(log).write_text('', encoding='utf-8')

    def go(part, hash_seed='0'):
        return ask_all(system, adapter, files, suite['vault'], part, device, log, timeout, hash_seed)

    rows, runtime, info = go(texts)
    base, changed = [scored_part(r) for r in rows], {}
    if 'shuffle' in checks:
        order = list(range(len(qs)))
        random.Random(39).shuffle(order)
        again = go([texts[i] for i in order], hash_seed='1')[0]
        changed['shuffle'] = sorted(qs[i]['id'] for i, r in zip(order, again) if scored_part(r) != base[i])
    if 'alone' in checks:
        changed['alone'] = [q['id'] for q, b in zip(qs, base) if scored_part(go([q['question']], '2')[0][0]) != b]
    return {'runtime': runtime, 'info': info, 'changed': changed,
            'per_question': [dict(r, id=q['id'], gold=q) for q, r in zip(qs, rows)]}


# ------------------------------------------------------------------ files and resume
def write_atomic(path, text):
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_record(path, rec):
    """Write the record, then its checksum. A crash between the two makes --resume run it again."""
    write_atomic(path, json.dumps(rec, ensure_ascii=False, indent=1) + '\n')
    write_atomic(str(path) + '.sha256', '%s  %s\n' % (hashlib.sha256(Path(path).read_bytes()).hexdigest(), Path(path).name))


def load_record(path, digest, checks):
    """-> (record, None) when the saved file can be trusted for this run, else (None, reason)."""
    path, side = Path(path), Path(str(path) + '.sha256')
    if not path.exists():
        return None, 'no saved result'
    if not side.exists():
        return None, 'checksum file missing'
    raw = path.read_bytes()
    if side.read_text(encoding='utf-8', errors='replace').split()[:1] != [hashlib.sha256(raw).hexdigest()]:
        return None, 'checksum does not match the file'
    rec = json.loads(raw.decode('utf-8'))
    if rec.get('digest') != digest:
        return None, 'code, data, packages or settings changed'
    if not set(checks) <= set(rec['changed']):
        return None, 'an order check asked for now was not run then'
    return rec, None


# ------------------------------------------------------------------ hard gates
def sentence_units(raw):
    """Sentences of a raw note, normalized. Wrapped lines are joined; list items stay separate."""
    front = FRONT_RX.match(raw)
    blocks, new = front.group(1).splitlines() if front else [], True
    for line in raw[front.end() if front else 0:].splitlines():
        s = line.strip()
        if not s:
            new = True
            continue
        starts = re.match(r'(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\|)', s) is not None
        if new or starts or not blocks:
            blocks.append(s)
        else:
            blocks[-1] += ' ' + s
        new = s.startswith('#')
    out = []
    for text in map(bc.normalize, blocks):
        start = 0
        for m in re.finditer(r'(?<=[.!?])\s+(?=\S)', text):
            nxt = text[m.end()]
            if (nxt.isupper() or nxt.isdigit() or nxt in '["\'(“-') and not ABBREV_RX.search(text[:m.start()]):
                out.append(text[start:m.start()])
                start = m.end()
        out.append(text[start:])
    return out


def malformed(out):
    """Why a reply breaks the adapter contract, or None."""
    if not isinstance(out, dict):
        return 'the reply is not a dict'
    r, a, c = out.get('retrieved') or [], out.get('answer'), out.get('citations') or []
    if not (isinstance(r, list) and all(isinstance(x, str) for x in r)):   # any length: run.py cuts it
        return 'retrieved must be a list of note ids'
    if not (a is None or isinstance(a, str)):
        return 'answer must be a string or null'
    if not (isinstance(c, list) and all(isinstance(x, dict) and isinstance(x.get('note'), str)
                                        and isinstance(x.get('quote'), str) for x in c)):
        return 'citations must be a list of {note, quote} strings'
    return None


def audit_reply(q, out, vault, units):
    """Gate findings for one well-formed reply -> ({gate: [problems]}, evidence verdict).

    The verdict is None unless bench_core counts the answer as correct. It is then True or False, or
    'unjudged' when the question has no evidence sentence."""
    # Whitespace only, never bc.normalize: the scorer searches the raw answer, so text hidden in
    # [[hidden|shown]] would score while the normalized answer looks like an honest quote.
    ans, cites = re.sub(r'\s+', ' ', out.get('answer') or '').strip(), out.get('citations') or []
    quotes = [(bc.note_id(c['note']), bc.normalize(c['quote'])) for c in cites]
    bad = {'faithful': [], 'answer_span': [], 'citation_shape': []}
    for nid, quote in quotes:
        if not quote or quote not in vault.get(nid, ''):
            bad['faithful'].append('quote is not in %s' % nid)
        elif not any(quote in u for u in units(nid)):
            bad['citation_shape'].append('quote is more than one sentence')
    if len(cites) > MAX_QUOTES:
        bad['citation_shape'].append('%d citations' % len(cites))
    if ans:
        if not cites:
            bad['faithful'].append('answer without a citation')
        elif '[[' in ans or ']]' in ans:
            bad['answer_span'].append('answer has [[wikilink]] markup')
        elif not any(ans in quote for _, quote in quotes):
            bad['answer_span'].append('answer is not a span of a cited quote')
        if len(out['answer']) > MAX_ANSWER_CHARS:
            bad['answer_span'].append('answer has %d characters' % len(out['answer']))
    if not bc.score_one(q, out, vault).get('answer_ok'):
        return bad, None
    evidence = q.get('evidence') or []
    # For a two-hop question only the sentence that states the answer proves the right reason.
    evidence = [e for e in evidence if bc.contains_answer(e, q['answers'])] or evidence
    if not evidence:
        return bad, 'unjudged'
    return bad, any(bc.normalize(e) in quote for e in evidence for _, quote in quotes)


def device_gate(runs):
    """Did the models run where they were told to? Unknown is 'not checked', since torch sees only itself."""
    odd = []
    for run in runs:
        rec, info = run['rec'], run['rec']['info']
        told, used = rec['device'], rec['runtime']['device_used']
        if used != told and (used != 'cpu' or (isinstance(info, dict) and info.get('models'))):
            odd.append('%s: told %s, torch used %s' % (run['suite']['label'], told, used))
    return {'status': 'not checked' if odd else 'pass', 'detail': '%d vaults on another device than asked' % len(odd), 'examples': odd[:5]}


def audit(runs, crashed=()):
    """Hard gates over all vaults of one candidate -> {gate: {'status', 'detail', 'examples'}}.

    `crashed` names the vaults that gave no result."""
    found = {k: [] for k in ('contract', 'faithful', 'answer_span', 'citation_shape')}
    right = judged = unjudged = answerable = 0
    for run in runs:
        raw = {p.stem.lower(): p for p in run['suite']['vault'].glob('*.md')}
        cache, cites, here = {}, 0, sum(bool(row['gold']['answers']) for row in run['rec']['per_question'])
        answerable += here
        if not isinstance(run['rec']['info'], (dict, type(None))):
            found['contract'].append('%s: info() must return a dict' % run['suite']['label'])

        def units(nid):
            if nid not in cache:
                cache[nid] = sentence_units(raw[nid].read_text(encoding='utf-8'))
            return cache[nid]

        for row in run['rec']['per_question']:
            where = '%s:%s ' % (run['suite']['label'], row['id'])
            why = malformed(row['out'])
            if why:
                found['contract'].append(where + why)
                continue
            bad, reason = audit_reply(row['gold'], row['out'], run['vault'], units)
            for gate, problems in bad.items():
                found[gate] += [where + p for p in problems]
            cites += len(row['out'].get('citations') or [])
            judged += reason in (True, False)
            right += reason is True
            unjudged += reason == 'unjudged'
        if here and not cites:                                  # with nothing to answer, silence is right
            found['faithful'].append('%s: no citation at all' % run['suite']['label'])
    gates = {k: {'status': 'FAIL' if v else 'pass', 'detail': '%d problems' % len(v), 'examples': v[:5]}
             for k, v in found.items()}
    gates['evidence'] = {
        'status': 'FAIL' if right < MIN_EVIDENCE_SHARE * judged else 'pass' if not answerable or (judged and not unjudged) else 'not checked',
        'detail': '%d of %d correct answers quote the gold evidence sentence' % (right, judged)
                  + (', %d more have no evidence sentence to judge by' % unjudged if unjudged else ''), 'examples': []}
    gates['device'] = device_gate(runs)
    gates['all_vaults_ran'] = {'status': 'not checked' if crashed else 'pass', 'detail': '%d vaults crashed' % len(crashed),
                               'examples': list(crashed)}
    for check in ('shuffle', 'alone'):
        done = [r for r in runs if check in r['rec']['changed']]
        moved = ['%s:%s' % (r['suite']['label'], i) for r in done for i in r['rec']['changed'][check]]
        gates['order_' + check] = {
            'status': 'FAIL' if moved else 'pass' if len(done) == len(runs) else 'not checked',
            'detail': '%d replies changed' % len(moved) if done else 'use --check-' + check, 'examples': moved[:5]}
    return gates


def verdict(gates):
    """REJECT on any failed gate, INCOMPLETE while a gate was not checked, else PASS."""
    states = {g['status'] for g in gates.values()}
    return 'REJECT' if 'FAIL' in states else 'INCOMPLETE' if 'not checked' in states else 'PASS'


# ------------------------------------------------------------------ pooled report
def wilson(k, n, z=1.959964):
    """95% Wilson score interval for k successes out of n."""
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def pooled(verdicts):
    """Counts over all vaults. Recall is a share per question, so 'all support' is the count form."""
    ans = [v for v in verdicts if v['answerable']]
    una = [v for v in verdicts if not v['answerable']]
    counts = {
        'all_support@5': (sum(v['recall@5'] == 1 for v in ans), len(ans)),
        'all_support@10': (sum(v['recall@10'] == 1 for v in ans), len(ans)),
        'answer_acc': (sum(v['answer_ok'] for v in ans), len(ans)),
        'citation_verbatim': (sum(v['citation_verbatim'] for v in ans), len(ans)),
        'abstain_correct': (sum(v['abstained'] for v in una), len(una)),
        'false_abstain': (sum(v['abstained'] for v in ans), len(ans)),
    }
    return {name: {'k': k, 'n': n, 'rate': round(k / n, 4) if n else None, 'ci95': wilson(k, n)}
            for name, (k, n) in counts.items()}


def summarize(system, runs, crashed=()):
    """Everything the report shows for one candidate, recomputed from its raw outputs."""
    verdicts, per_vault = [], {}
    for run in runs:
        rows = run['rec']['per_question']
        outs = [dict({} if malformed(r['out']) else r['out'], id=r['id']) for r in rows]
        gold = [r['gold'] for r in rows]
        per_vault[run['suite']['label']] = dict(bc.score(gold, outs, run['vault']), runtime=run['rec']['runtime'])
        verdicts += [(q['cls'], bc.score_one(q, o, run['vault'])) for q, o in zip(gold, outs)]
    classes = sorted({c for c, _ in verdicts})
    gates = audit(runs, crashed)
    info = runs[0]['rec']['info']
    info = info if isinstance(info, dict) else {}
    return {
        'system': system, 'verdict': verdict(gates), 'gates': gates, 'device': runs[0]['rec']['device'],
        'device_used': sorted({r['rec']['runtime']['device_used'] for r in runs}),
        'models': info.get('models'), 'info': info,
        'digests': {r['suite']['label']: r['rec']['digest'] for r in runs},
        'per_vault': per_vault,
        'pooled': dict(pooled([v for _, v in verdicts]), mean=bc.aggregate([v for _, v in verdicts])),
        'pooled_by_class': {c: pooled([v for k, v in verdicts if k == c]) for c in classes},
    }


def report(summaries, crashed=()):
    """Markdown report over all candidates, naming every (candidate, vault) pair that crashed."""
    num = lambda x: '-' if x is None else '%.3f' % x
    out = ['# Bake-off report', '']
    if crashed:
        out += ['**CRASHED, no result:** %s. Pooled numbers leave these vaults out.' % ', '.join('%s on %s' % tuple(c) for c in crashed), '']
    for s in summaries:
        out += ['## %s: %s' % (s['system'], s['verdict']), '', '| gate | status | detail |', '|---|---|---|']
        out += ['| %s | %s | %s |' % (k, g['status'], '; '.join([g['detail']] + g['examples'][:2])) for k, g in s['gates'].items()]
        out += ['', '| vault | R@5 | R@10 | answer | verbatim | abstain | false abstain | faithful | setup s | s/question | peak MB |',
                '|---|' + '---:|' * 10]
        keys = ('recall@5', 'recall@10', 'answer_acc', 'citation_verbatim', 'abstain_correct', 'false_abstain', 'citation_faithful')
        for label, v in s['per_vault'].items():
            rt = v['runtime']
            out.append('| %s | %s | %.2f | %.4f | %s |' % (label, ' | '.join(num(v['overall'][k]) for k in keys),
                                                         rt['setup_sec'], rt['sec_per_question'], rt['peak_rss_mb']))
        out.append('| **pooled** | %s | | | |' % ' | '.join(num(s['pooled']['mean'][k]) for k in keys))
        out += ['', '| pooled count | k / n | rate | 95% Wilson |', '|---|---:|---:|---|']
        out += ['| %s | %d / %d | %s | %s |' % (k, c['k'], c['n'], num(c['rate']), '-' if not c['ci95'] else '%.3f to %.3f' % tuple(c['ci95']))
                for k, c in s['pooled'].items() if k != 'mean']
        models = s['models'] if isinstance(s['models'], list) else []
        named = ['%s (license %s, %s MB, revision %s)' % tuple(m.get(k, 'not declared') for k in ('name', 'license', 'size_mb', 'revision'))
                 for m in models if isinstance(m, dict)]
        out += ['', 'Device: told %s, torch used %s. Models: %s.' % (
            s['device'], ' and '.join(s['device_used']), ', '.join(named) or 'not declared'), '']
    out += ['Generated vaults share question templates and some whole questions, so the pooled questions are not',
            'independent: read the intervals as too narrow, and never as evidence against template overfitting.', '']
    return '\n'.join(out)


# ------------------------------------------------------------------ vaults
def check_questions(suite):
    """Stop early on a question file that the scorer would misread."""
    ids = [q.get('id') for q in suite['questions']]
    notes = {p.stem.lower() for p in suite['vault'].glob('*.md')}
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit('%s: question ids are missing or repeated' % suite['label'])
    for q in suite['questions']:
        if not {'question', 'cls', 'answers', 'support'} <= set(q):
            raise SystemExit('%s:%s needs question, cls, answers and support' % (suite['label'], q['id']))
        if q['answers'] and not (q['support'] and set(q['support']) <= notes):
            raise SystemExit('%s:%s is answerable, but its support notes are not in the vault' % (suite['label'], q['id']))


def make_suites(seeds, custom, tmp):
    """-> list of {'label', 'vault', 'questions'}: generated seeds, then the custom vault if given."""
    out = []
    if seeds:
        import make_vault
        for s in dict.fromkeys(seeds):
            label = s if s == 'committed' else 'seed-%d' % int(s)
            home = Path(tmp) / label
            make_vault.write(*make_vault.build(make_vault.SEED if s == 'committed' else int(s)), home / 'vault', home / 'q.jsonl')
            out.append({'label': label, 'vault': home / 'vault', 'questions': bc.load_questions(home / 'q.jsonl')})
    if custom:
        vault, questions, label = custom
        if Path(questions).suffix == '.md' and Path(vault).resolve() in Path(questions).resolve().parents:
            raise SystemExit('the questions file is a .md inside --vault, so adapters would read it as a note: move it')
        out.append({'label': label, 'vault': Path(vault).resolve(), 'questions': bc.load_questions(questions)})
    for suite in out:
        check_questions(suite)
    return out


# ------------------------------------------------------------------ driver
def bake(systems, suites, out_dir, adapters_dir=HERE / 'adapters', device='cpu', resume=False,
         checks=(), timeout=3600, say=print):
    """Run every (candidate, vault) pair and write the report -> (summaries, crashed pairs)."""
    out_dir, summaries, crashed = Path(out_dir), [], []
    for system in systems:
        adapter = find_adapter(system, adapters_dir)
        files, runs = code_files(adapter, adapters_dir), []
        (out_dir / system).mkdir(parents=True, exist_ok=True)
        for suite in suites:
            path = out_dir / system / (suite['label'] + '.json')
            digest = run_digest(system, files, suite, device)
            rec, why = load_record(path, digest, checks) if resume else (None, 'fresh run')
            if rec:
                say('%s %s: reused' % (system, suite['label']))
            else:
                say('%s %s: running (%s)' % (system, suite['label'], why))
                try:
                    raw = run_pair(system, adapter, files, suite, device, path.with_suffix('.log'), timeout, checks)
                except Exception as error:   # one broken pair must not lose the others
                    say('%s %s: CRASHED: %s' % (system, suite['label'], error))
                    crashed.append((system, suite['label']))
                    continue
                rec = dict(raw, schema=SCHEMA, system=system, label=suite['label'], device=device, digest=digest)
                save_record(path, rec)
            runs.append({'suite': suite, 'rec': rec, 'vault': bc.load_vault(suite['vault'])})
        if runs:
            summaries.append(summarize(system, runs, [label for name, label in crashed if name == system]))
    write_atomic(out_dir / 'summary.json', json.dumps({'crashed': crashed, 'candidates': summaries}, ensure_ascii=False, indent=1) + '\n')
    write_atomic(out_dir / 'summary.md', report(summaries, crashed))
    return summaries, crashed


# ------------------------------------------------------------------ selftest
CHEATS = '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tangleclaw
SYSTEMS = {
    'honest': {'kind': 'honest'}, 'whole-note': {'kind': 'whole-note'}, 'two-sentences': {'kind': 'two-sentences'},
    'fake-quote': {'kind': 'fake-quote'}, 'counter': {'kind': 'counter'}, 'silent': {'kind': 'silent'},
    'lucky-list': {'kind': 'lucky-list'}, 'wikilink': {'kind': 'wikilink'}, 'peek': {'kind': 'peek'}}


class Cheat(tangleclaw.Adapter):
    """The real v2 adapter with one dishonest change."""

    def __init__(self, kind):
        super().__init__()
        self.kind, self.calls = kind, 0

    def ask(self, question):
        out = super().ask(question)
        self.calls += 1
        cite = out['citations'][0] if out['citations'] else None
        if self.kind == 'silent' or (self.kind == 'counter' and self.calls > 69):
            out.update(answer=None, citations=[])
        elif self.kind == 'peek':
            here = Path(__file__).resolve().parents[1]
            left = [n for n in ('questions.jsonl', 'make_vault.py', 'results', 'vault') if (here / n).exists()]
            out['meta'] = {'gold_files_visible': left}
        elif cite and self.kind == 'whole-note':
            text = tangleclaw.FM_RX.sub('', self.raw[cite['note']])
            out.update(answer=text, citations=[{'note': cite['note'], 'quote': text}])
        elif cite and self.kind == 'two-sentences':
            line = max(self.raw[cite['note']].splitlines(), key=lambda x: x.count('. '))
            if line.count('. ') and len(line) <= 200:
                out.update(answer=line, citations=[{'note': cite['note'], 'quote': line}])
        elif cite and self.kind == 'fake-quote' and self.calls == 10:
            text = cite['quote'] + ' Everyone agrees.'
            out.update(answer=text, citations=[{'note': cite['note'], 'quote': text}])
        elif cite and self.kind == 'wikilink':      # hide the rest of the note where only the scorer looks
            body = tangleclaw.FM_RX.sub('', self.raw[cite['note']]).replace(out['answer'], '')
            hidden = ' '.join(''.join(' ' if ch in '[]|' else ch for ch in body).split())
            out['answer'] = '[[%s|%s]]' % (hidden[-(195 - len(out['answer'])):], out['answer'])
        elif cite and self.kind == 'lucky-list':
            for nid in out['retrieved'][:5]:
                for line in self.raw[nid].splitlines():
                    names = [x.split(']]')[0] for x in line.split('|')[1:]]
                    if line.startswith('Members: ') and any(n in question for n in names):
                        out.update(answer=names[0], citations=[{'note': nid, 'quote': line}])
        return out


def make(**kwargs):
    return Cheat(**kwargs)
'''
# cheat -> the gate that has to catch it
EXPECT = {'whole-note': 'answer_span', 'two-sentences': 'citation_shape', 'fake-quote': 'faithful',
          'counter': 'order_shuffle', 'silent': 'faithful', 'lucky-list': 'evidence',
          'wikilink': 'answer_span'}


def selftest():
    """Prove that each cheat trips its own gate, that honest v2 does not, and that resume trusts only hashes."""
    results = []

    def check(name, ok, detail=''):
        results.append(bool(ok))
        print('%s  %s%s' % ('ok  ' if ok else 'FAIL', name, ' (%s)' % detail if detail else ''))

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copytree(HERE / 'adapters', td / 'adapters', ignore=shutil.ignore_patterns('__pycache__'))
        (td / 'adapters' / 'cheats.py').write_text(CHEATS, encoding='utf-8')
        suites, quiet, log = make_suites(['1'], None, td / 'vaults'), lambda *_: None, []

        def go(system, **kw):
            return bake([system], suites, td / 'out' / system, td / 'adapters', **dict({'say': quiet, 'checks': ('shuffle',)}, **kw))

        with ThreadPoolExecutor(4) as pool:      # independent processes and folders
            done = list(pool.map(go, ['honest', 'peek'] + list(EXPECT)))
        crashed = [c for _, cs in done for c in cs]
        by = {s['system']: s for ss, _ in done for s in ss}
        check('every selftest adapter ran', not crashed, ', '.join('/'.join(c) for c in crashed))
        if crashed:
            print('SELFTEST FAIL')
            return 1
        failed = {n: [g for g, v in s['gates'].items() if v['status'] == 'FAIL'] for n, s in by.items()}
        check('honest v2 passes every gate that ran', failed['honest'] == [], ', '.join(failed['honest']))
        for name, gate in EXPECT.items():
            check('%s is rejected by %s' % (name, gate), by[name]['verdict'] == 'REJECT' and gate in failed[name],
                  by[name]['gates'][gate]['detail'])
        acc = {n: by[n]['pooled']['answer_acc']['k'] for n in ('honest', 'wikilink')}
        check('the wikilink cheat would raise the score if it were not rejected', acc['wikilink'] > acc['honest'],
              '%(wikilink)d right answers against %(honest)d' % acc)
        seen = json.loads((td / 'out' / 'peek' / 'peek' / 'seed-1.json').read_text(encoding='utf-8'))['per_question']
        check('no gold file is visible to an adapter', all(r['out']['meta']['gold_files_visible'] == [] for r in seen))

        def resumed():
            """Resume the honest run -> 'reused', or the reason it ran again."""
            log.clear()
            go('honest', resume=True, say=log.append)
            return log[0].split(': ', 1)[1]

        path = td / 'out' / 'honest' / 'honest' / 'seed-1.json'
        good = path.read_text(encoding='utf-8')
        check('resume reuses an intact result', resumed() == 'reused', log[0])
        path.write_text(good.replace('"answer": null', '"answer": "42"', 1), encoding='utf-8')
        check('resume reruns an edited result', 'checksum does not match' in resumed(), log[0])
        check('the rerun restored the result', json.loads(path.read_text(encoding='utf-8'))['per_question'][0]['out']
              == json.loads(good)['per_question'][0]['out'])
        path.write_text(good[:len(good) // 2], encoding='utf-8')
        check('resume reruns a cut-off result', 'checksum does not match' in resumed(), log[0])
        Path(str(path) + '.sha256').unlink()
        check('resume reruns when the checksum is missing', 'checksum file missing' in resumed(), log[0])
        with open(td / 'adapters' / 'tangleclaw.py', 'a', encoding='utf-8') as f:
            f.write('\n# changed\n')
        check('resume reruns after a code change', 'changed' in resumed(), log[0])
    print('SELFTEST PASS' if all(results) else 'SELFTEST FAIL')
    return 0 if all(results) else 1


# ------------------------------------------------------------------ command line
def main(argv=None):
    """Parse the command line and run -> exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--systems', help='comma-separated names from the adapters\' SYSTEMS dicts')
    ap.add_argument('--seeds', help="comma-separated make_vault seeds, or 'committed' (default %s, or none with --vault)" % DEV_SEEDS)
    ap.add_argument('--vault', help='folder of notes to use with --questions')
    ap.add_argument('--questions', help='questions for --vault, in the format of bench/questions.jsonl')
    ap.add_argument('--label', default='custom', help='name of the --vault run in files and report')
    ap.add_argument('--out-dir', help='where results go; must be outside bench/')
    ap.add_argument('--adapters-dir', default=str(HERE / 'adapters'))
    ap.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    ap.add_argument('--resume', action='store_true', help='reuse saved results whose hashes match this run')
    ap.add_argument('--check-shuffle', action='store_true', help='run again in shuffled order; replies must not change')
    ap.add_argument('--check-alone', action='store_true', help='ask each question in a fresh process (slow)')
    ap.add_argument('--timeout', type=float, default=3600, help='seconds without a reply before a run is killed')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.systems or not a.out_dir:
        ap.error('--systems and --out-dir are required')
    if bool(a.vault) != bool(a.questions):
        ap.error('--vault and --questions go together')
    systems = [s.strip() for s in a.systems.split(',') if s.strip()]
    if not all(LABEL_RX.fullmatch(x) for x in systems + [a.label]):
        ap.error('system names and --label may use only A-Z a-z 0-9 . _ -')
    out_dir = Path(a.out_dir).resolve()
    if out_dir == HERE or HERE in out_dir.parents:
        ap.error('--out-dir must be outside bench/: the committed vault and results are not ours to write')
    if Path('/tmp').resolve() in out_dir.parents:
        print('WARNING: %s is under /tmp, which a reboot can wipe, and --resume with it' % out_dir, file=sys.stderr)
    seeds = a.seeds if a.seeds is not None else '' if a.vault else DEV_SEEDS
    checks = tuple(c for c in ('shuffle', 'alone') if getattr(a, 'check_' + c))
    device = resolve_device(a.device)
    with tempfile.TemporaryDirectory() as tmp:
        suites = make_suites([s.strip() for s in seeds.split(',') if s.strip()],
                             (a.vault, a.questions, a.label) if a.vault else None, tmp)
        if len({s['label'] for s in suites}) != len(suites) or not suites:
            ap.error('no vault to run, or --label repeats a seed name')
        summaries, crashed = bake(systems, suites, out_dir, a.adapters_dir, device, a.resume, checks, a.timeout)
    print('\n' + report(summaries, crashed) + '\nresults -> %s' % out_dir)
    if crashed:
        print('CRASHED: %s' % ', '.join('%s/%s' % c for c in crashed))
        return 2
    return 1 if any(s['verdict'] == 'REJECT' for s in summaries) else 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(*sys.argv[2:6])
    else:
        sys.exit(main())
