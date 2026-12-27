# -*- coding: utf-8 -*-
"""sgm03-track2b — dense retrieval + one wikilink hop + linked-pair selector + extractive-QA abstention.

Experimental row of Charter SGM-03 (fork issue #41). Three open-weights models, no LLM, no API key.
Nothing here reads a note's `type:`, its id prefix, or any word list taken from the vault:

1. Retrieve. `multilingual-e5-base` cosine per note (best chunk), z-scored per question. The single
   best note passes `hop_weight` of its z-score to every note it links to. Raw e5 cosines sit in a
   narrow band, so without the z-score a share of the seed's score lifts every neighbour above it.
2. Resolve lineage. `status: superseded` + `superseded_by` sends a present-tense question to the live
   replacement. A question with a past-time cue keeps the old note.
3. Select. Every sentence of the best notes is scored by a cross-encoder plus e5 cosine. The links in
   the best sentences are then followed, and (linking sentence + sentence of the linked note) pairs
   are scored on the same scale.
4. Read and gate. A SQuAD 2.0 reader checks the leaders, best first: "best answer span" minus "no
   answer". The first text at or above `tau` (0.0, the reader's own decision point, not tuned) is
   used. If none reaches it, the adapter abstains.
5. Quote. The answer is one whole sentence, copied word for word from the note it cites: the
   sentence that holds the reader's span. If that is the second hop, the linking sentence is cited too.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_core import normalize  # noqa: E402

E5 = 'intfloat/multilingual-e5-base'
MMARCO = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
GTE = 'Alibaba-NLP/gte-reranker-modernbert-base'
MINILM_QA = 'deepset/minilm-uncased-squad2'
ROBERTA_QA = 'deepset/roberta-base-squad2'
DEBERTA_QA = 'deepset/deberta-v3-base-squad2'
# Pinned Hugging Face revision, parameters, weights in MB and license of every model used here.
MODELS = {
    E5: ('d128750597153bb5987e10b1c3493a34e5a4502a', '278M', 1112, 'MIT'),
    MMARCO: ('1427fd652930e4ba29e8149678df786c240d8825', '118M', 471, 'Apache-2.0'),
    GTE: ('f7481e6055501a30fb19d090657df9ec1f79ab2c', '150M', 598, 'Apache-2.0'),
    MINILM_QA: ('934656cdda79824eabf503ed56e15c01ddbdbe3f', '33M', 133, 'CC-BY-4.0'),
    ROBERTA_QA: ('adc3b06f79f797d1c575d5479d6f5efe54a9e3b4', '124M', 496, 'CC-BY-4.0'),
    DEBERTA_QA: ('eea39c60cc305c2e4a9504f5ff117294bebb42db', '184M', 735, 'CC-BY-4.0'),
}
# A literal dict: bench/bakeoff.py reads it without importing this file.
SYSTEMS = {
    'sgm03-track2b': {},
    'sgm03-track2b-gte': {'selector_model': 'Alibaba-NLP/gte-reranker-modernbert-base'},
    'sgm03-track2b-minilm': {'gate_model': 'deepset/minilm-uncased-squad2'},
    'sgm03-track2b-roberta': {'gate_model': 'deepset/roberta-base-squad2'},
    'sgm03-track2b-reranker-only': {'gate_model': 'reranker-only'},
    'sgm03-track2b-nogate': {'gate_model': 'none'},
    'sgm03-track2b-entity': {'entity_gate': True},
    'sgm03-track2b-gte-entity': {'selector_model': 'Alibaba-NLP/gte-reranker-modernbert-base', 'entity_gate': True},
    'sgm03-track2b-nodense': {'dense_weight': 0.0},
    'sgm03-track2b-gte-nodense': {'selector_model': 'Alibaba-NLP/gte-reranker-modernbert-base', 'dense_weight': 0.0},
    'sgm03-track2b-margin': {'pair_margin': 0.5},
    'sgm03-track2b-gte-margin': {'selector_model': 'Alibaba-NLP/gte-reranker-modernbert-base', 'pair_margin': 0.5},
}

HOP_WEIGHT = 0.7
TOPN = 20             # notes returned as `retrieved`
POOL = 5              # live notes whose sentences are candidates
BEAM = 4              # best single sentences whose links are followed for linked pairs
MAX_PAIRS = 256
READ_TOP = 3          # best singles and best pairs the reader looks at
MAX_ANSWER = 200      # characters
MAX_SPAN = 30         # tokens in one answer span
MAX_TOKENS = 512
STRIDE = 128
UNREADABLE = 1e4      # "no answer" score of a text without a single readable token
DECIMALS = 4          # scores are rounded before every comparison, then ties break on a stable key
PAST_CUES = {'originally', 'original', 'earlier', 'initial', 'initially', 'previous', 'previously'}
# General English words that can open a sentence with a capital. Used only by the optional entity gate.
OPENERS = set('''a about after an are at before by can could did do does during for from had has have how in
is of on should the to under was were what when where which who whom whose why will with would'''.split())

FM_RX = re.compile(r'^---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)', re.S)
LINK_RX = re.compile(r'\[\[([^\]\|]+)(?:\|[^\]]+)?\]\]')
CAP_RX = re.compile(r"\b[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)*")
BULLET_RX = re.compile(r'^(?:[-*+]|\d+[.)])\s+')
NAME_RX = re.compile(r'[^\W\d_]{2,}')
SPLIT_RX = re.compile(r'(?<=[.!?])\s+(?=[^\W\d_a-z]|\[|\d|["“(])')
# Common English abbreviations and initials that end in a period without ending the sentence.
ABBREV_RX = re.compile(r'\b(?:[A-Z]|Dr|Mr|Mrs|Ms|Prof|Rev|Capt|Col|Gen|Lt|Sgt|St|Sr|Jr|No|Fig|Vol|Inc|Ltd|v|vs|cf|ca|approx|'
                       r'e\.g|i\.e)\.$')


def frontmatter(raw):
    """Top-of-file YAML `key: value` lines as a dict with lowercase keys. Nested YAML is ignored."""
    m = FM_RX.match(raw)
    out = {}
    for line in (m.group(1).splitlines() if m else []):
        if ':' in line and not line[:1].isspace():
            k, v = line.split(':', 1)
            out[k.strip().lower()] = v.strip().strip('"\'')
    return out


def link_targets(text):
    """Lowercase note ids of the [[wikilinks]] in `text`, without folder, heading, block or `.md`."""
    out = []
    for m in LINK_RX.finditer(text):
        t = re.split(r'[#^]', m.group(1))[0].strip().replace('\\', '/').rsplit('/', 1)[-1].lower()
        t = t[:-3] if t.endswith('.md') else t
        if t and t not in out:
            out.append(t)
    return out


def blocks(raw):
    """Paragraphs, list items and table rows of a note body. Hard-wrapped lines are joined."""
    m = FM_RX.match(raw)
    out, cur, fenced = [], [], False

    def flush():
        """Close the paragraph being collected."""
        if cur:
            out.append(' '.join(cur))
            cur.clear()

    for line in (raw[m.end():] if m else raw).splitlines():
        s = line.strip()
        if s.startswith('```'):
            flush()
            fenced = not fenced
        elif fenced:
            continue
        elif not s or s.startswith('#'):
            flush()
        elif BULLET_RX.match(s):
            flush()
            cur.append(BULLET_RX.sub('', s, count=1))
        elif s[0] in '|>':
            flush()
            out.append(s)
        else:
            cur.append(s)
    flush()
    return out


def sentences(raw):
    """-> [(sentence, [linked note ids])]. Each sentence is normalized, so quoting it is verbatim."""
    out = []
    for block in blocks(raw):
        part = ''
        for piece in SPLIT_RX.split(block):
            part = (part + ' ' + piece) if part else piece
            if ABBREV_RX.search(part):
                continue                       # "Dr." or an initial does not end a sentence
            out.append((normalize(part), link_targets(part)))
            part = ''
        if part:
            out.append((normalize(part), link_targets(part)))
    return [(s, ls) for s, ls in out if s]


def clip(sentence, start=0, end=0, limit=MAX_ANSWER):
    """The sentence, or for a long one a window of at most `limit` characters around [start, end)."""
    if len(sentence) <= limit:
        return sentence
    lo = max(0, min(start - (limit - (end - start)) // 2, len(sentence) - limit))
    hi = lo + limit
    if lo and not sentence[lo - 1].isspace():
        lo = min(sentence.find(' ', lo) + 1 or lo, start)
    if hi < len(sentence) and not sentence[hi].isspace():
        hi = max(sentence.rfind(' ', lo, hi), min(end, hi))
    return sentence[lo:hi].strip()


def pick_device(name):
    """The named device. 'auto' -> $BAKEOFF_DEVICE if set, else cuda, mps or cpu, in that order."""
    name = name or 'auto'
    if name == 'auto':
        name = os.environ.get('BAKEOFF_DEVICE') or 'auto'
    if name != 'auto':
        return name
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def revision_of(model):
    """Pinned revision of a known model, or None for a model the caller supplies."""
    return MODELS.get(model, (None,))[0]


def load_model(auto_class, model, device):
    """A pinned model in float32 on `device`, ready for inference and never passed to torch.compile."""
    from transformers import AutoConfig
    rev = revision_of(model)
    config = AutoConfig.from_pretrained(model, revision=rev)
    if hasattr(config, 'reference_compile'):
        config.reference_compile = False       # ModernBERT compiles itself otherwise, which needs a C compiler
    return auto_class.from_pretrained(model, revision=rev, config=config).float().to(device).eval()


class PairScorer:
    """Cross-encoder relevance: raw logit of (question, text), float32."""

    def __init__(self, model, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision_of(model))
        self.net = load_model(AutoModelForSequenceClassification, model, device)
        self.device, self.truncated = device, 0

    def __call__(self, question, texts, batch=64):
        """-> one float per text, higher is more relevant."""
        import torch
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        out = [0.0] * len(texts)
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            enc = self.tok([question] * len(idx), [texts[i] for i in idx], padding=True,
                           truncation='only_second', max_length=MAX_TOKENS, return_tensors='pt')
            self.truncated += int((enc['attention_mask'].sum(1) >= MAX_TOKENS).sum())
            with torch.no_grad():
                logits = self.net(**{k: v.to(self.device) for k, v in enc.items()}).logits
            for i, v in zip(idx, logits[:, 0].float().cpu().tolist()):
                out[i] = v
        return out


class SpanReader:
    """SQuAD 2.0 reader: best answer span against the model's own "no answer" score, float32.

    Text longer than the model's window is read in overlapping windows, and the window with the
    largest margin wins."""

    def __init__(self, model, device):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision_of(model), use_fast=True)
        self.net = load_model(AutoModelForQuestionAnswering, model, device)
        self.device, self.windowed = device, 0

    def __call__(self, question, texts, quotable, batch=16):
        """-> one {'span', 'null', 'start', 'end'} per text; start and end are character offsets.

        `quotable` lists, per text, the (start, end) ranges an answer may come from. A title added in
        front of a sentence helps the reader but is not in the quote, so it cannot be the answer."""
        import torch
        enc = self.tok([question] * len(texts), list(texts), padding=True, truncation='only_second',
                       max_length=min(MAX_TOKENS, 384), stride=STRIDE, return_overflowing_tokens=True,
                       return_offsets_mapping=True, return_tensors='pt')
        owner = enc.pop('overflow_to_sample_mapping').tolist()
        offsets = enc.pop('offset_mapping').tolist()
        self.windowed += len(owner) - len(texts)
        best = [None] * len(texts)
        for b in range(0, len(owner), batch):
            with torch.no_grad():
                o = self.net(**{k: v[b:b + batch].to(self.device) for k, v in enc.items()})
            starts, ends = o.start_logits.float().cpu(), o.end_logits.float().cpu()
            for r in range(starts.shape[0]):
                w = b + r
                keep = [i for i, s in enumerate(enc.sequence_ids(w)) if s == 1]
                if not keep:
                    continue
                lo, hi = keep[0], keep[-1] + 1
                m = starts[r, lo:hi, None] + ends[r, None, lo:hi]
                ok = torch.ones_like(m, dtype=torch.bool).triu() & ~torch.ones_like(m, dtype=torch.bool).triu(MAX_SPAN)
                part = torch.tensor([next((n for n, (a, z) in enumerate(quotable[owner[w]]) if a < e and s < z), -1)
                                     for s, e in offsets[w][lo:hi]])
                ok &= (part[:, None] == part[None, :]) & (part[:, None] >= 0)      # inside one quotable part
                if not ok.any():
                    continue
                m = m.masked_fill(~ok, float('-inf'))
                i, j = divmod(int(m.argmax()), hi - lo)
                cand = {'span': float(m[i, j]), 'null': float(starts[r, 0] + ends[r, 0]),
                        'start': offsets[w][lo + i][0], 'end': offsets[w][lo + j][1]}
                old = best[owner[w]]
                if old is None or cand['span'] - cand['null'] > old['span'] - old['null']:
                    best[owner[w]] = cand
        return [x or {'span': 0.0, 'null': UNREADABLE, 'start': 0, 'end': 0} for x in best]


class Adapter:
    """See the module docstring. Every setting is a keyword argument and is echoed by info()."""

    def __init__(self, selector_model=MMARCO, gate_model=DEBERTA_QA, device='auto', tau=0.0,
                 pair_margin=0.0, dense_weight=1.0, entity_gate=False, hop_weight=HOP_WEIGHT,
                 rerank_floor=0.0):
        self.selector_model = selector_model
        self.gate_model = gate_model            # a SQuAD 2.0 reader, 'reranker-only' or 'none'
        self.device = device
        self.tau = float(tau)
        self.pair_margin = float(pair_margin)    # in z units, subtracted from every linked pair
        self.dense_weight = float(dense_weight)
        self.entity_gate = bool(entity_gate)
        self.hop_weight = float(hop_weight)
        self.rerank_floor = float(rerank_floor)  # used only by gate_model='reranker-only'
        self.device_used = None
        self.selector = self.reader = self.encoder = None

    # ------------------------------------------------------------------ models
    def _load_models(self):
        """Load the three models once. Tests replace this method with fakes."""
        from sentence_transformers import SentenceTransformer
        dev = pick_device(self.device)
        enc = SentenceTransformer(E5, device=dev, revision=revision_of(E5)).float()
        self.encoder = lambda texts: enc.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
        self.device_used = str(enc.device)
        self.selector = PairScorer(self.selector_model, dev)
        if self.gate_model not in ('none', 'reranker-only'):
            self.reader = SpanReader(self.gate_model, dev)

    def info(self):
        """Leaderboard metadata: every model, revision, license and threshold of this row."""
        def card(m):
            """One model's provenance."""
            rev, params, size, lic = MODELS.get(m, ('unpinned', 'unknown', None, 'unknown'))
            return {'name': m, 'revision': rev, 'parameters': params, 'size_mb': size, 'license': lic}
        reads = self.gate_model not in ('none', 'reranker-only')
        return {
            'version': 'reference',
            'url': 'https://github.com/Jason-Vaughan/sqlite-graph-memory',
            'models': [card(m) for m in [E5, self.selector_model] + ([self.gate_model] if reads else [])],
            'config': {
                'embedder': card(E5),
                'selector': card(self.selector_model),
                'gate': card(self.gate_model) if reads else self.gate_model,
                'attribution': ('SQuAD 2.0 reader %s by deepset, CC-BY-4.0, https://huggingface.co/%s'
                                % (self.gate_model, self.gate_model)) if reads else None,
                'device': self.device_used or self.device, 'dtype': 'float32',
                'retrieval': 'e5 cosine, best chunk per note, z-scored per question; no BM25',
                'hop': '1 seed; all outgoing wikilinks; neighbour = max(own, own + hop_weight * seed)',
                'hop_weight': self.hop_weight,
                'lineage': 'superseded notes resolve to their live superseded_by target unless a past-time cue is present',
                'past_cues': sorted(PAST_CUES),
                'pool_notes': POOL, 'pair_seed_sentences': BEAM, 'max_pairs': MAX_PAIRS,
                'selection': 'z(selector logit) + dense_weight * z(e5 cosine), standardized on the single sentences',
                'dense_weight': self.dense_weight, 'pair_margin': self.pair_margin, 'read_top': READ_TOP,
                'tau': self.tau if reads else None,
                'rerank_floor': self.rerank_floor if self.gate_model == 'reranker-only' else None,
                'entity_gate': self.entity_gate,
                'entity_gate_openers': sorted(OPENERS) if self.entity_gate else None,
                'max_answer_chars': MAX_ANSWER, 'max_span_tokens': MAX_SPAN,
                'max_tokens': MAX_TOKENS, 'stride': STRIDE, 'score_decimals': DECIMALS,
                'answer': 'one verbatim sentence; a linked pair also cites the linking sentence',
            },
        }

    # ------------------------------------------------------------------ index
    def setup(self, vault_dir, work_dir):
        """Read every note, split it into sentences, resolve links and lineage, embed the chunks."""
        from sqlite_graph_memory import index_notes as ix
        self.raw, self.title, self.sents, self.links, self.next = {}, {}, {}, {}, {}
        for p in sorted(Path(vault_dir).glob('*.md')):
            self.raw[p.stem.lower()] = p.read_text(encoding='utf-8')
        self.ids = sorted(self.raw)
        texts, self.owner = [], []
        for n, nid in enumerate(self.ids):
            raw = self.raw[nid]
            fm = frontmatter(raw)
            self.title[nid] = normalize(fm.get('title') or nid)
            if fm.get('status', '').lower() == 'superseded':
                target = [t for t in link_targets(fm.get('superseded_by', '')) if t in self.raw and t != nid]
                if target:
                    self.next[nid] = target[0]
            self.sents[nid] = sentences(raw)
            m = FM_RX.match(raw)
            body = raw[m.end():] if m else raw
            chunks = list(ix.chunks_of(body)) or [self.title[nid]]
            texts += ['passage: ' + c for c in chunks]
            self.owner += [n] * len(chunks)
        for nid in self.ids:
            self.links[nid] = [t for t in dict.fromkeys(x for _, ls in self.sents[nid] for x in ls)
                               if t in self.raw and t != nid and t != self.next.get(nid)]
        self.blob = ' '.join(normalize(r) for r in self.raw.values()).lower()
        if self.encoder is None:
            self._load_models()
        self.vectors = self.encoder(texts) if texts else None

    def teardown(self):
        """Drop the index and the models."""
        self.encoder = self.selector = self.reader = self.vectors = None

    def _live(self, nid):
        """Follow superseded_by to the newest note. A cycle returns the note itself."""
        seen, cur = {nid}, nid
        while cur in self.next:
            cur = self.next[cur]
            if cur in seen:
                return nid
            seen.add(cur)
        return cur

    # ------------------------------------------------------------------ retrieval
    def _rank(self, question):
        """-> every note id, best first: z-scored cosine plus one hop from the best note."""
        import numpy as np
        sims = self.vectors @ self.encoder(['query: ' + question])[0]
        own = np.full(len(self.ids), -np.inf)
        np.maximum.at(own, np.asarray(self.owner), sims)
        z = (own - own.mean()) / (own.std() + 1e-9)
        score = {nid: float(v) for nid, v in zip(self.ids, z)}
        seed = min(self.ids, key=lambda k: (-round(score[k], DECIMALS), k))
        out = dict(score)
        for nb in self.links[seed]:
            out[nb] = max(score[nb], score[nb] + self.hop_weight * score[seed])
        self.last_scores = out
        return sorted(self.ids, key=lambda k: (-round(out[k], DECIMALS), k))

    def _resolve(self, ranked, past):
        """-> (ranking, answer pool). Present tense: the live note precedes, and replaces, an old one."""
        if past:
            return ranked, ranked
        out = []
        for nid in ranked:
            for x in (self._live(nid), nid):
                if x not in out:
                    out.append(x)
        return out, [n for n in out if self._live(n) == n]

    # ------------------------------------------------------------------ candidates
    def _text(self, nid, sentence):
        """The sentence, with the note title in front when the two share no word ("She carries salt.")."""
        title = self.title[nid]
        shared = set(NAME_RX.findall(title.lower())) & set(NAME_RX.findall(sentence.lower()))
        return sentence if shared else '%s: %s' % (title, sentence)

    def _singles(self, pool):
        """One candidate per sentence of the pool notes: the text to score and where the sentence sits."""
        out = []
        for nid in pool[:POOL]:
            for s, ls in self.sents[nid]:
                text = self._text(nid, s)
                out.append({'text': text, 'links': ls, 'parts': [(nid, s, len(text) - len(s))]})
        return out

    def _pairs(self, seeds, past):
        """Follow the links of the best single sentences: linking sentence + each sentence of the linked note."""
        out, seen = [], set()
        for c in seeds:
            nid, s1, off = c['parts'][0]
            for t in dict.fromkeys((x if past else self._live(x)) for x in c['links'] if x in self.raw):
                for s2, _ in (self.sents[t] if t != nid else []):
                    text = c['text'] + ' ' + self._text(t, s2)
                    if text not in seen:
                        seen.add(text)
                        out.append({'text': text, 'parts': [(nid, s1, off), (t, s2, len(text) - len(s2))]})
        return out[:MAX_PAIRS]

    def _score(self, question, qvec, cands, scale=None):
        """Set c['score'] = z(selector) + dense_weight * z(e5 cosine). Returns the scale that was used.

        Both parts are standardized on the single sentences of this question, and pairs reuse that
        scale, so a pair and a single sentence can be compared."""
        import numpy as np
        if not cands:
            return scale
        texts = [c['text'] for c in cands]
        raw = np.asarray(self.selector(question, texts), dtype='float64')
        cos = np.asarray(self.encoder(['passage: ' + t for t in texts]) @ qvec, dtype='float64')
        if scale is None:
            scale = (raw.mean(), raw.std() + 1e-9, cos.mean(), cos.std() + 1e-9)
        total = (raw - scale[0]) / scale[1] + self.dense_weight * (cos - scale[2]) / scale[3]
        for c, r, t in zip(cands, raw, total):
            c['rerank'], c['score'] = round(float(r), DECIMALS), round(float(t), DECIMALS)
        return scale

    def _unknown_entity(self, question):
        """True when a capitalized name in the question occurs nowhere in the vault as whole words."""
        for m in CAP_RX.finditer(question):
            words = [w for w in m.group(0).split() if w.lower() not in OPENERS]
            name = re.sub(r"['’]s$", '', ' '.join(words).lower())
            if name and not re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', self.blob):
                return True
        return False

    def _scored(self, question):
        """Everything the decision needs: ranking, best singles and pairs, reader output for each."""
        past = bool(set(re.findall(r'\w+', question.lower())) & PAST_CUES)
        ranked, pool = self._resolve(self._rank(question), past)
        qvec = self.encoder(['query: ' + question])[0]

        def best(cs, n):
            """The top n candidates, ties broken by text."""
            return sorted(cs, key=lambda c: (-c['score'], c['text']))[:n]
        singles = self._singles(pool)
        scale = self._score(question, qvec, singles)
        pairs = self._pairs(best(singles, BEAM), past)
        self._score(question, qvec, pairs, scale)
        singles, pairs = best(singles, READ_TOP), best(pairs, READ_TOP)
        if self.reader is not None and singles + pairs:
            leaders = singles + pairs
            spans = self.reader(question, [c['text'] for c in leaders],
                                [[(off, off + len(q)) for _, q, off in c['parts']] for c in leaders])
            for c, r in zip(leaders, spans):
                c['read'] = dict(r, span=round(r['span'], DECIMALS), null=round(r['null'], DECIMALS),
                                 margin=round(r['span'] - r['null'], DECIMALS))
        return {'ranked': ranked, 'singles': singles, 'pairs': pairs,
                'unknown': self._unknown_entity(question) if self.entity_gate else False}

    # ------------------------------------------------------------------ decision
    def _accepts(self, cand):
        """Does the gate believe this text answers the question?"""
        if self.gate_model == 'reranker-only':
            return cand['rerank'] >= self.rerank_floor
        return 'read' not in cand or cand['read']['margin'] >= self.tau

    @staticmethod
    def _quoted(cand):
        """Index of the part that holds the answer: the one the reader's span falls in, else the last."""
        if len(cand['parts']) == 1 or 'read' not in cand:
            return len(cand['parts']) - 1
        return 1 if cand['read']['end'] > cand['parts'][1][2] else 0

    def _decide(self, sc):
        """-> (candidate to answer from or None, best candidate for diagnostics).

        Candidates are tried best first. The first one the gate accepts gives the answer; if it
        accepts none, the adapter abstains."""
        order = sorted([(c['score'], 0, c['text'], c) for c in sc['singles']]
                       + [(round(c['score'] - self.pair_margin, DECIMALS), 1, c['text'], c) for c in sc['pairs']],
                       key=lambda x: (-x[0], x[1], x[2]))
        if not order:
            return None, None
        hit = None if sc['unknown'] else next((x[3] for x in order if self._accepts(x[3])), None)
        return hit, hit or order[0][3]

    def _counters(self):
        """-> (texts the selector truncated, extra windows the reader needed) since the models were loaded."""
        return getattr(self.selector, 'truncated', 0), getattr(self.reader, 'windowed', 0)

    def ask(self, question):
        """Rank, select, gate and quote -> the adapter contract dict plus raw diagnostic scores."""
        before = self._counters()
        sc = self._scored(question)
        cut, windows = (now - was for now, was in zip(self._counters(), before))
        hit, shown = self._decide(sc)
        read = (shown or {}).get('read', {})
        out = {
            'retrieved': sc['ranked'][:TOPN], 'answer': None, 'citations': [],
            'top_score': round(self.last_scores[sc['ranked'][0]], DECIMALS) if sc['ranked'] else 0.0,
            'scores': {
                'qa_margin': read.get('margin'), 'qa_span': read.get('span'), 'qa_null': read.get('null'),
                'rerank_single': sc['singles'][0]['rerank'] if sc['singles'] else None,
                'rerank_pair': sc['pairs'][0]['rerank'] if sc['pairs'] else None,
                'used_pair': bool(hit) and self._quoted(hit) == 1, 'unknown_entity': sc['unknown'],
                'selector_truncated': cut, 'reader_extra_windows': windows,
            },
        }
        if hit is None:
            return out
        at = self._quoted(hit)
        _, sentence, offset = hit['parts'][at]
        read = hit.get('read', {})
        start = min(max(read.get('start', 0) - offset, 0), len(sentence))
        end = min(max(read.get('end', 0) - offset, start), len(sentence))
        out['answer'] = clip(sentence, start, end)
        cited = [hit['parts'][at]] + ([hit['parts'][0]] if at == 1 else [])
        out['citations'] = [{'note': n, 'quote': q} for n, q, _ in cited]
        return out


def make(**kwargs):
    """Factory used by bench/run.py; kwargs come from the SYSTEMS entry."""
    return Adapter(**kwargs)
