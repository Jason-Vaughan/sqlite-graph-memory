"""sgm-doctor: check this machine in plain words, one command, nothing downloaded.

Passport
  in:   environment (BRAIN_INDEX_DIR, HF_HOME, SGM_MODEL_CACHE), the installed packages
  out:  one line per check, ok / warn / fail, then a verdict; exit 1 if anything failed
  who:  a person who just ran `pip install sqlite-graph-memory` and got an error
  rail: stdlib only. torch is imported inside a try block, because importing it is the check.
"""
import os
import platform
import sqlite3
import sys
from pathlib import Path

OK, WARN, FAIL = 'ok', 'warn', 'fail'
MARK = {OK: '[ok]  ', WARN: '[warn]', FAIL: '[FAIL]'}
FEEDBACK = 'https://github.com/tonydzi/sqlite-graph-memory/discussions/categories/ideas'


def check_python(version=None):
    v = version or sys.version_info[:3]
    if v < (3, 9):
        return FAIL, 'Python %d.%d.%d is too old.' % v, 'Install Python 3.9 or newer.'
    return OK, 'Python %d.%d.%d.' % v, ''


def check_numpy():
    try:
        import numpy
        version = numpy.__version__    # a half-removed package imports, but as an empty namespace
    except Exception as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name == 'numpy':
            return FAIL, 'numpy is not installed.', 'pip install sqlite-graph-memory'
        lines = str(exc).strip().splitlines()   # numpy's own message starts with blank lines
        return FAIL, 'numpy is installed but broken (%s: %s).' % (
            type(exc).__name__, lines[0] if lines else ''), \
            'Reinstall in a fresh virtualenv: pip install --force-reinstall numpy'
    return OK, 'numpy %s.' % version, ''


def _intel_mac(system=None, machine=None):
    return (system or platform.system()) == 'Darwin' and (machine or platform.machine()) == 'x86_64'


def check_embeddings(system=None, machine=None):
    """The heavy half. Without it the graph and the SQLite parts work, indexing and recall do not."""
    try:
        from sqlite_graph_memory import brain_ask
        is_onnx = (brain_ask.backend() == 'onnx')
    except Exception:
        is_onnx = (os.getenv('SGM_BACKEND', '').strip().lower() == 'onnx')
    if is_onnx:
        try:
            import onnxruntime
            import tokenizers  # noqa: F401
            import huggingface_hub  # noqa: F401
        except Exception as exc:
            why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
            return FAIL, 'The light backend is incomplete (%s).' % why, \
                'Reinstall in a fresh virtualenv: pip install --force-reinstall "sqlite-graph-memory[lite]"'
        return OK, 'Light backend: onnxruntime %s, no torch needed.' % onnxruntime.__version__, ''
    try:
        import numpy
        np_major = int(numpy.__version__.split('.')[0])
    except Exception:
        np_major = 0
    try:
        import torch
        import sentence_transformers
    except ModuleNotFoundError as exc:
        if exc.name in ('torch', 'sentence_transformers'):
            return (WARN, 'The embeddings extra is not installed (%s missing).' % exc.name,
                    'Only needed to index and recall. Install it with: pip install "sqlite-graph-memory[lite]"'
                    '   (or [embeddings] for torch and a GPU)')
        why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
        return FAIL, 'torch or sentence-transformers fails to import (%s).' % why, \
            'Reinstall in a fresh virtualenv: pip install --force-reinstall "sqlite-graph-memory[embeddings]"'
    except Exception as exc:  # torch dies at import on a numpy it was not built for
        why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
        if _intel_mac(system, machine) and np_major >= 2:
            return (FAIL, 'torch cannot start on this Intel Mac with NumPy 2 (%s).' % why,
                    'pip install "numpy<2"')
        return FAIL, 'torch or sentence-transformers fails to import (%s).' % why, \
            'Reinstall in a fresh virtualenv: pip install --force-reinstall "sqlite-graph-memory[embeddings]"'
    if _intel_mac(system, machine) and np_major >= 2:
        return (WARN, 'Intel Mac with NumPy 2: torch imported, but this pairing is known to crash while indexing.',
                'pip install "numpy<2"')
    return OK, 'torch %s and sentence-transformers %s import cleanly.' % (
        torch.__version__, sentence_transformers.__version__), ''


def _env_folder(name):
    """The folder an environment variable names, with a leading `~` as the home folder.
    ValueError, worded for the report, when it is a `~name` that matches no user."""
    folder = os.path.expanduser(os.environ[name])
    if folder.startswith('~'):
        raise ValueError('%s=%s names a home folder that does not exist.' % (name, os.environ[name]))
    return folder


def _hf_cache_dirs():
    """The Hugging Face cache, read the way huggingface_hub.constants does: `~`, then $VARS."""
    if os.getenv('HF_HUB_CACHE'):
        hub = Path(os.path.expandvars(_env_folder('HF_HUB_CACHE')))
    elif os.getenv('HF_HOME'):
        hub = Path(os.path.expandvars(_env_folder('HF_HOME'))) / 'hub'
    elif os.getenv('XDG_CACHE_HOME'):
        hub = Path(os.path.expandvars(_env_folder('XDG_CACHE_HOME'))) / 'huggingface' / 'hub'
    else:
        hub = Path.home() / '.cache' / 'huggingface' / 'hub'
    roots = [hub]
    st = os.getenv('SENTENCE_TRANSFORMERS_HOME')
    if st:
        # sentence-transformers passes this on as it is. huggingface_hub 2.x expands a `~` there;
        # 1.5 and older take it for a folder of that name. So the models can be in either.
        roots += [Path(st), Path(os.path.expanduser(st))]
    return list(dict.fromkeys(roots))


def _model_cache_dirs(is_onnx):
    """Where the models are looked for. SGM_MODEL_CACHE replaces the Hugging Face cache for the
    light backend, as in onnx_backend._fetch(); the torch backend never reads it. A leading `~` is
    the home folder there too."""
    own = os.getenv('SGM_MODEL_CACHE')
    if not (own and is_onnx):
        return _hf_cache_dirs()
    return [Path(_env_folder('SGM_MODEL_CACHE'))]


def check_models():
    """Look for the model folders in the local cache. Never downloads anything.

    The reranker counts as missing only when SGM_RERANK=1 asks for it: with the rerank off
    (the default) neither indexing nor recall downloads it."""
    try:
        from sqlite_graph_memory import brain_ask
        e5, reranker = brain_ask.E5_MODEL, brain_ask.RERANK_MODEL
        rerank = brain_ask.rerank_enabled(argv=[])
        is_onnx = (brain_ask.backend() == 'onnx')
    except Exception:    # brain_ask needs numpy: keep these copies in step with it
        e5, reranker = 'intfloat/multilingual-e5-base', 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
        rerank = os.getenv('SGM_RERANK', '').strip() == '1'
        # Only matters when SGM_MODEL_CACHE is set, and only the light backend has that setting.
        is_onnx = os.getenv('SGM_BACKEND', '').strip().lower() != 'torch'
    try:
        dirs = _model_cache_dirs(is_onnx)
    except ValueError as exc:
        return FAIL, str(exc), 'Set it to a full path, or unset it to use the default cache.'

    def cached(name):
        folder = 'models--' + name.replace('/', '--')
        return any((d / folder).exists() for d in dirs)

    missing = [name for name in ((e5, reranker) if rerank else (e5,)) if not cached(name)]
    note = '' if rerank else ' The reranker is optional and off (--rerank or SGM_RERANK=1 turns it on%s).' % (
        '' if cached(reranker) else ' and downloads it, about 0.5 GB')
    if missing:
        size = {(e5,): '1.1', (reranker,): '0.5'}.get(tuple(missing), '1.6')
        return (WARN, 'Not downloaded yet: %s.%s' % (', '.join(missing), note),
                'Downloads on the first index or recall (about %s GB, needs internet once).' % size)
    if rerank:
        return OK, 'Both models are already in the local cache.', ''
    return OK, 'The embedding model is already in the local cache.' + note, ''


def check_index(index_dir=None):
    if index_dir:
        d = Path(index_dir)
    else:
        try:
            from sqlite_graph_memory import brain_ask
            d = brain_ask.INDEX_DIR
        except Exception:
            d = Path(os.getenv('BRAIN_INDEX_DIR', 'index'))
    emb, meta = d / '_brain_e5.npy', d / '_brain_e5_meta.pkl'
    if not emb.exists() and not meta.exists():
        return (WARN, 'No index in %s.' % d.resolve(),
                'Run: sgm-index /path/to/your/notes   (set BRAIN_INDEX_DIR to keep the index elsewhere)')
    if emb.exists() != meta.exists():
        left = meta.name if emb.exists() else emb.name
        return FAIL, 'The index is half there: %s is missing.' % left, 'Rebuild it: sgm-index /path/to/your/notes'
    if check_numpy()[0] != OK:    # says nothing about the index, so never advise a rebuild here
        return WARN, 'Not checked: reading the index needs a working numpy.', \
            'Fix numpy first, then run sgm-doctor again.'
    try:
        import pickle
        import numpy as np
        raw_meta = meta.read_bytes()
        if not raw_meta:
            return FAIL, 'The index is empty: %s is 0 bytes.' % meta.name, 'Rebuild it: sgm-index /path/to/your/notes'
        m = pickle.loads(raw_meta)
        if not isinstance(m, list):
            return FAIL, 'The index is corrupt: %s is not a list.' % meta.name, 'Rebuild it: sgm-index /path/to/your/notes'
        if emb.stat().st_size == 0:
            return FAIL, 'The index is empty: %s is 0 bytes.' % emb.name, 'Rebuild it: sgm-index /path/to/your/notes'
        e = np.load(emb)
        if len(e.shape) != 2 or e.shape[0] != len(m):
            rows = e.shape[0] if len(e.shape) > 0 else 0
            return FAIL, 'The index is corrupt: %s rows (%d) != %s chunks (%d).' % (
                emb.name, rows, meta.name, len(m)), 'Rebuild it: sgm-index /path/to/your/notes'
        if e.shape[0] == 0:
            return FAIL, 'The index has zero rows.', 'Rebuild it: sgm-index /path/to/your/notes'
    except Exception as exc:
        why = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return FAIL, 'The index is unreadable or truncated (%s).' % why, 'Rebuild it: sgm-index /path/to/your/notes'
    return OK, 'Index found in %s (%.1f MB).' % (d.resolve(), emb.stat().st_size / 1e6), ''


def check_sqlite():
    return OK, 'SQLite %s.' % sqlite3.sqlite_version, ''


def run_checks():
    return [('Python', check_python()), ('SQLite', check_sqlite()), ('numpy', check_numpy()),
            ('Embeddings', check_embeddings()), ('Models', check_models()), ('Index', check_index())]


def render(results):
    lines = []
    for name, (status, what, fix) in results:
        lines.append('%s %-10s %s' % (MARK[status], name, what))
        if fix:
            lines.append('       -> %s' % fix)
    fails = sum(1 for _, r in results if r[0] == FAIL)
    warns = sum(1 for _, r in results if r[0] == WARN)
    if fails:
        lines.append('\n%d problem(s) to fix first. Still stuck? Tell us: %s' % (fails, FEEDBACK))
    elif warns:
        lines.append('\nNothing is broken; %d step(s) above are still to do.' % warns)
    else:
        lines.append('\nAll good.')
    return '\n'.join(lines), fails


def main():
    if '-h' in sys.argv[1:] or '--help' in sys.argv[1:]:
        print('usage: sgm-doctor [-h]\n\n'
              'Check Python, SQLite, dependencies, cached models, and the embedding index.\n\n'
              '  -h, --help  show this help message and exit')
        return 0
    text, fails = render(run_checks())
    print(text)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
