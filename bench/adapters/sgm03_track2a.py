# -*- coding: utf-8 -*-
"""sgm03-track2a: dense retrieval + one wikilink hop + evidence scoring, on the two models this repo ships.

Experimental row (Charter SGM-03, Track 2A). No new model and no LLM: the bi-encoder and the
cross-encoder are the ones `sqlite-graph-memory` already uses. What changes is the unit that is scored.

1. Retrieval. e5 cosine per note, z-scored per query. The best live note passes `hop_weight` of its
   z-score to the notes it links to. Raw e5 cosines sit in a band about 0.1 wide, so adding a share of
   a raw seed score would lift every neighbour above every seed; the z-score is what makes the hop safe.
2. Lineage. `superseded_by` chains are followed to the live note (cycles and missing targets are left
   alone). A question with a past-time cue reads the start of the chain instead.
3. Entity gate. Names in the question are matched as whole words against note titles, link labels and
   the vault text. An unknown capitalized name means "not in the vault". Evidence has to be tied to the
   known names: they must appear in the quoted sentence, its note title, or the sentence that linked to it.
4. Evidence. The cross-encoder scores single sentences and linked pairs (the sentence holding the
   [[wikilink]] followed by one sentence of the linked note). When a pair wins by `pair_margin`, the
   answer is the second sentence and both sentences are cited. Nothing is joined or rewritten.
5. Support check. See `_support()`: one rule for questions that name something, one for those that do not.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / 'src'), str(ROOT / 'bench')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from bench_core import WIKI_RX, normalize  # noqa: E402
from sqlite_graph_memory import brain_ask as ba  # noqa: E402
from sqlite_graph_memory import index_notes as ix  # noqa: E402

# The device comes from BAKEOFF_DEVICE, else the best one present. For a row that has to reproduce on a CPU
# runner, set BAKEOFF_DEVICE=cpu.
SYSTEMS = {'sgm03-track2a': {}}

MODELS = {
    'embedder': {'name': ba.E5_MODEL, 'revision': 'd128750597153bb5987e10b1c3493a34e5a4502a',
                 'license': 'MIT', 'size_mb': 1112},
    'reranker': {'name': ba.RERANK_MODEL, 'revision': '1427fd652930e4ba29e8149678df786c240d8825',
                 'license': 'Apache-2.0', 'size_mb': 471},
}
DEFAULTS = {
    'hop_weight': 0.7,        # share of the seed's z-score a linked note inherits
    'hop_seeds': 1,           # notes whose links are followed for ranking
    'hop_neighbours': 8,      # linked notes admitted per seed, best own score first
    'pool': 5,                # live notes whose sentences are read
    'path_seeds': 2,          # notes whose links are followed for linked pairs
    'path_links': 3,          # a sentence with more links than this is a list, not a relation
    'pair_margin': 2.0,       # how far a linked pair must beat the best single sentence
    'chain_margin': 1.5,      # the same for a question that names nothing
    'masked_weight': 1.0,     # picking a sentence: weight of the score with the names masked out
    'cosine_weight': 100.0,   # picking a sentence: weight of the e5 cosine (its useful range is about 0.05)
    # Support = weights . features + bias; answer when it is >= 0. Fitted on DEV seeds 1..5 only.
    'named_support': (0.067, 0.364, 26.87, 2.786, -22.248),   # rerank, masked rerank, cosine, is_pair, bias
    'unnamed_support': (25.208, 36.58, 78.998, -3.341, -23.818),   # lead, gap, relief, is_pair, bias
}
TOPN = 20
MAX_ANSWER = 200
DIGITS = 3                    # model scores are rounded, then ties break on the note id / sentence order

FM_RX = re.compile(r'^---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)', re.S)
BLOCK_RX = re.compile(r'^\s*(?:[-*+]\s+|\d+[.)]\s+|>\s?|\|)')
MARKER_RX = re.compile(r'^\s*(?:[-*+]\s+|\d+[.)]\s+|>\s?)+')
# Sentence ends and abbreviations as bench/bakeoff.py defines them, so a quote is one sentence there too.
SPLIT_RX = re.compile(r'(?<=[.!?])["\')\]]*\s+(?=["\'(\[\u201c-]|[^\W_a-z])')
ABBREV_RX = re.compile(r'(?:^|[\s(])(?:[A-Z]|Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|No|vs|etc|approx|e\.g|i\.e)\.$')
WORD_RX = re.compile(r"[^\W_]+(?:['\u2019.-][^\W_]+)*")
POSS_RX = re.compile(r"['\u2019]s$", re.I)

# Closed classes of English only: words that open a sentence with a capital, and calendar names.
OPENERS = set('''what which who whom whose when where why how in on at to from by for of with about after before
during under over into is are was were be do does did has have had can could will would should shall may might must
the a an and or but if i tell name give list show find please say explain describe'''.split())
CALENDAR = set('''january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday'''.split())
FIRST_CUES = {'originally', 'original', 'initially', 'initial'}
PAST_CUES = {'previously', 'previous', 'formerly', 'former', 'earlier'}


def frontmatter(text):
    """Top-of-file `key: value` lines -> dict with lowercase keys."""
    m = FM_RX.match(text)
    out = {}
    for line in (m.group(1).splitlines() if m else []):
        if ':' in line:
            k, v = line.split(':', 1)
            out[k.strip().lower()] = v.strip().strip('"\'')
    return out


def blocks(text):
    """Paragraphs, list items and table rows of a note body. Hard-wrapped lines are joined; headings are dropped."""
    out, cur, fenced = [], [], False
    body = FM_RX.sub('', text, count=1)
    for line in body.splitlines() + ['']:
        fence = line.lstrip().startswith(('```', '~~~'))
        fenced ^= fence
        new_block = bool(BLOCK_RX.match(line))
        if fence or fenced or not line.strip() or new_block or re.match(r'\s*#{1,6}\s', line):
            if cur:
                out.append(' '.join(cur))
            cur = []
            if new_block and not fenced:
                cur = [MARKER_RX.sub('', line)]
        else:
            cur.append(line)
    return out


def split_sentences(block):
    """-> [(plain sentence, [link targets inside it])]. Links are shown by their label, as the scorer does."""
    plain, spans, last = '', [], 0
    raw = re.sub(r'\s+', ' ', block).strip()
    for m in WIKI_RX.finditer(raw):
        plain += raw[last:m.start()]
        label = m.group(2) or m.group(1)
        spans.append((len(plain), m.group(1).split('#')[0]))
        plain += label
        last = m.end()
    plain += raw[last:]
    cuts = [0]
    for m in SPLIT_RX.finditer(plain):
        head = plain[cuts[-1]:m.start()]
        if not ABBREV_RX.search(head):
            cuts.append(m.end())
    cuts.append(len(plain))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        s = re.sub(r'\s+', ' ', plain[a:b]).strip()
        if s:
            out.append((s, [t for x, t in spans if a <= x < b]))
    return out


def word_list(text):
    """Lowercase words of `text`, possessive endings removed."""
    return [POSS_RX.sub('', w.lower()) for w in WORD_RX.findall(text)]


def zscore(x):
    """Centre and scale one query's scores."""
    return (x - x.mean()) / (x.std() + 1e-9)


def pick_device(device='auto'):
    """'auto' -> BAKEOFF_DEVICE if set, else cuda, mps or cpu. An explicit device wins; ONNX always runs on cpu."""
    if ba.backend() == 'onnx':
        return 'cpu'
    if device == 'auto':
        device = os.environ.get('BAKEOFF_DEVICE') or 'auto'
    if device != 'auto':
        return device
    import torch
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_models(device):
    """(encoder, cross-encoder). The ONNX [lite] stack goes through the library's loaders; torch is pinned."""
    if ba.backend() == 'onnx':
        return ba.load_encoder(), ba.load_reranker()
    from sentence_transformers import CrossEncoder, SentenceTransformer
    e, r = MODELS['embedder'], MODELS['reranker']
    return (SentenceTransformer(e['name'], revision=e['revision'], device=device),
            CrossEncoder(r['name'], revision=r['revision'], device=device))


class Adapter:
    """One indexed vault. `ask()` depends only on the question and the index, never on earlier questions."""

    def __init__(self, device='auto', models=None, **params):
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError('unknown settings: %s' % ', '.join(sorted(unknown)))
        self.device, self.models, self.p = device, models, dict(DEFAULTS, **params)
        self.enc = self.ce = None

    def info(self):
        """Leaderboard metadata with every setting and word list that can change an answer. After setup(),
        `device` is the one really used."""
        return {'version': 'experimental', 'url': 'https://github.com/Jason-Vaughan/sqlite-graph-memory/issues/40',
                'models': [dict(m) for m in MODELS.values()],
                'config': dict(
                    self.p, device=self.device, backend=ba.backend(), models=MODELS, topn=TOPN, max_answer_chars=MAX_ANSWER,
                    score_digits=DIGITS, retrieval='e5 cosine per note, z-scored per query, + 1 outgoing wikilink hop',
                    lineage='frontmatter superseded_by, followed to the live note; past-time cues read the older note',
                    answer='one whole vault sentence (a clause of it when over max_answer_chars); at most 2 citations',
                    abstain='unknown capitalized name, no sentence tied to the asked name, or support < 0',
                    fitted_on='make_vault.build(seed=1..5): original and reworded questions, and the same questions '
                              'with their evidence sentence deleted; never the committed vault',
                    sentence_openers=sorted(OPENERS), calendar_words=sorted(CALENDAR),
                    first_version_cues=sorted(FIRST_CUES), older_version_cues=sorted(PAST_CUES))}

    # ------------------------------------------------------------------ index
    def setup(self, vault_dir, work_dir):
        """Read the notes, then embed their chunks (as sqlite-graph-memory does) and their sentences."""
        self.device = pick_device(self.device)
        self.enc, self.ce = self.models or load_models(self.device)
        paths = {p.stem.lower(): p for p in map(Path, ix.iter_notes(vault_dir))}
        self.ids = sorted(paths)
        self.pos = {k: i for i, k in enumerate(self.ids)}
        self.sents, self.titles, metas, chunks, owner = [], [], [], [], []
        for i, k in enumerate(self.ids):
            text = paths[k].read_text(encoding='utf-8-sig')
            fm, whole = frontmatter(text), normalize(text)
            head = re.search(r'^#\s+(.+)$', FM_RX.sub('', text, count=1), re.M)
            self.titles.append(normalize(fm.get('title') or (head.group(1) if head else k.replace('-', ' '))))
            metas.append(fm)
            for b in blocks(text):
                for s, links in split_sentences(b):
                    if s in whole and WORD_RX.search(s) and '[[' not in s and ']]' not in s:   # broken link markup
                        self.sents.append((i, s, [self._resolve(t) for t in links]))
            texts = ix._chunk_note(paths[k])[1] or ['passage: ' + self.titles[-1]]
            chunks += texts
            owner += [i] * len(texts)
        self.sents = [(i, s, [t for t in dict.fromkeys(ls) if t is not None and t != i]) for i, s, ls in self.sents]
        self.by_note = [[] for _ in self.ids]
        for j, (i, _, _) in enumerate(self.sents):
            self.by_note[i].append(j)
        self.owner, self.note_vecs = np.array(owner), self._embed(chunks)
        self.sent_vecs = self._embed(['passage: ' + s for _, s, _ in self.sents])
        self._index_lineage(metas)
        self._index_names()

    def _resolve(self, target):
        """A wikilink target -> note index, by file name, or None."""
        return self.pos.get(ba._normalize_target(target).rsplit('/', 1)[-1])

    def _embed(self, texts):
        """Normalized float32 e5 vectors."""
        return np.asarray(self.enc.encode(texts, normalize_embeddings=True, convert_to_numpy=True), dtype='float32')

    def _index_lineage(self, metas):
        """`superseded_by` pointers -> for each note its live replacement and the first note of its chain."""
        nxt = {}
        for i, fm in enumerate(metas):
            m = re.search(r'\[\[([^\]|#]+)', fm.get('superseded_by', ''))
            t = self._resolve(m.group(1) if m else fm.get('superseded_by', '')) if fm.get('superseded_by') else None
            if t is not None and t != i:
                nxt[i] = t
        self.live, self.replaced = {}, set(nxt)
        for i in nxt:
            seen, j = {i}, i
            while j in nxt and nxt[j] not in seen:
                j = nxt[j]
                seen.add(j)
            if j not in nxt:                       # a cycle has no live end: leave its notes as they are
                self.live[i] = j
        self.replaced &= set(self.live)
        has_older = set(nxt.values())
        self.first = {i for i in self.replaced if i not in has_older}

    def _index_names(self):
        """Titles and link labels are the vault's own name list; document frequency says how rare a word is."""
        self.doc_words = [set(word_list(self.titles[i])) | {w for j in self.by_note[i] for w in word_list(self.sents[j][1])}
                          for i in range(len(self.ids))]
        self.df = {}
        for ws in self.doc_words:
            for w in ws:
                self.df[w] = self.df.get(w, 0) + 1
        self.names = {tuple(word_list(t)) for t in self.titles} | {tuple(word_list(k.replace('-', ' '))) for k in self.ids}
        self.names.discard(())
        self.name_sets = [frozenset(n) for n in self.names]
        self.text = ' ' + ' \n '.join(' '.join(word_list(t)) for t in self.titles + [s for _, s, _ in self.sents]) + ' '

    def teardown(self):
        """Drop the models and vectors, and give GPU memory back."""
        self.enc = self.ce = self.models = self.note_vecs = self.sent_vecs = None
        torch = sys.modules.get('torch')
        if torch is not None and self.device in ('cuda', 'mps'):
            getattr(torch, self.device).empty_cache()

    # ------------------------------------------------------------------ question
    def _known(self, words):
        """True when the words occur in the vault next to each other, or together inside one note title."""
        return ' %s ' % ' '.join(words) in self.text or any(set(words) <= n for n in self.name_sets)

    def entities(self, question):
        """-> (known names as word tuples, True if a capitalized name is not in the vault)."""
        toks = [(m.group(0), m.start(), m.end()) for m in WORD_RX.finditer(question)]
        low = [POSS_RX.sub('', t.lower()) for t, _, _ in toks]
        cap = [t[0].isupper() and w not in CALENDAR for (t, _, _), w in zip(toks, low)]
        known, used, unknown = [], set(), False
        for n in range(min(6, len(toks)), 0, -1):                 # vault names first, longest first, any case
            for i in range(len(toks) - n + 1):
                span, words = set(range(i, i + n)), tuple(low[i:i + n])
                rare = min(self.df.get(w, 0) for w in words) <= max(3, len(self.ids) // 10)
                if words in self.names and not span & used and (n > 1 and rare or cap[i] and i or rare and words[0] not in OPENERS):
                    known.append(words)
                    used |= span
        i = 0
        while i < len(toks):                                      # then runs of capitalized words
            if not cap[i] or i in used:
                i += 1
                continue
            j = i + 1
            while j < len(toks) and cap[j] and j not in used and question[toks[j - 1][2]:toks[j][1]].isspace():
                j += 1
            run = list(range(i, j))
            while run and low[run[0]] in OPENERS:
                run.pop(0)
            if run == [0] and not self.df.get(low[0]) or (run and run[0] == 0 and j in used):
                run = run[1:]                                     # a sentence opener, not a name
            words = tuple(low[x] for x in run)
            if words and self._known(words):
                known.append(words)
            elif words:
                unknown = True
            i = j
        return known, unknown

    def _covers(self, name, context_words):
        """True when a known name is present in the words of an evidence context."""
        return set(name) <= context_words

    # ------------------------------------------------------------------ ranking
    def _swap(self, order, cue):
        """Put the chain member the question asks about in front of the others, and drop those from the pool."""
        if cue == 'live':
            order = [x for i in order for x in ((self.live[i], i) if i in self.replaced else (i,))]
        order = list(dict.fromkeys(order))
        if cue == 'live':
            pool = [i for i in order if i not in self.replaced]
        else:
            newest = set(self.live.values())
            pool = [i for i in order if i not in newest and (cue == 'past' or i not in self.replaced or i in self.first)]
        return order, pool

    def rank(self, question):
        """-> (ranked note indexes, readable note indexes, seed notes by own score, per-sentence cosine)."""
        qv = self._embed(['query: ' + question])[0]
        sims = np.full(len(self.ids), -1.0)
        np.maximum.at(sims, self.owner, self.note_vecs @ qv)
        own = np.round(zscore(sims), DIGITS)
        words = set(word_list(question))
        cue = 'first' if words & FIRST_CUES else 'past' if words & PAST_CUES else 'live'
        order, pool = self._swap(list(np.argsort(-own, kind='stable')[:TOPN]), cue)
        score = {i: own[i] for i in range(len(self.ids))}
        seeds = pool
        for s in seeds[:self.p['hop_seeds']]:
            linked = {t for j in self.by_note[s] for t in self.sents[j][2]} - {s}
            for t in sorted(linked, key=lambda x: (-own[x], x))[:self.p['hop_neighbours']]:
                score[t] = max(score[t], own[t] + self.p['hop_weight'] * max(own[s], 0.0))
        order, pool = self._swap(sorted(score, key=lambda i: (-score[i], i))[:TOPN], cue)
        return order[:TOPN], pool, seeds, np.round(self.sent_vecs @ qv, DIGITS + 1)

    # ------------------------------------------------------------------ evidence
    def _rerank(self, question, texts):
        """Cross-encoder scores for (question, text) pairs, rounded."""
        if not texts:
            return []
        return [round(float(x), DIGITS) for x in np.ravel(self.ce.predict([(question, t) for t in texts]))]

    def _context(self, note, text):
        """Words that tie a sentence to a name: the sentence itself plus its note title."""
        return set(word_list(text)) | set(word_list(self.titles[note]))

    def _singles(self, pool, known):
        """Readable sentences of the pool that mention as many of the asked names as any sentence does."""
        rows = []
        for i in pool[:self.p['pool']]:
            for j in self.by_note[i]:
                ctx = self._context(i, self.sents[j][1])
                rows.append((sum(self._covers(n, ctx) for n in known), j))
        need = max((c for c, _ in rows), default=0)
        if known and not need:
            return []
        return [j for c, j in rows if c == need]

    def _pairs(self, seeds, known, cos):
        """(describing sentence, linking sentence, linked note's sentence) triples out of the seed notes."""
        if known:
            seeds = [i for i in seeds if any(self._covers(n, self.doc_words[i]) for n in known)]
        out = []
        for i in seeds[:self.p['path_seeds']]:
            lead = max(self.by_note[i], key=lambda j: (cos[j], -j), default=None)
            for j in self.by_note[i]:
                _, link, targets = self.sents[j]
                if len(targets) > self.p['path_links']:
                    continue
                if known and not any(self._covers(n, self._context(i, link)) for n in known):
                    continue
                for t in targets:
                    if t in self.replaced:
                        continue
                    for k in self.by_note[t]:
                        # a sentence that names the subject itself is a single, not a second hop
                        if not known or not all(self._covers(n, self._context(t, self.sents[k][1])) for n in known):
                            out.append((lead, j, k))
        return out

    def _mask(self, text, known):
        """Replace the asked names by X, so the score reflects the relation and not the name match."""
        for name in known:
            text = re.sub(r'(?<!\w)' + r'[\s-]+'.join(map(re.escape, name)) + r'(?!\w)', 'X', text, flags=re.I)
        return text

    def evidence(self, question):
        """Everything the decision needs, as plain numbers: ranking, best single sentence, best linked pair."""
        known, unknown = self.entities(question)
        order, pool, seeds, cos = self.rank(question)
        ev = {'retrieved': [self.ids[i] for i in order], 'named': bool(known), 'unknown': unknown,
              'single': None, 'pair': None, 'lead': 0.0, 'gap': 0.0, 'relief': 0.0}
        singles, text = self._singles(pool, known), lambda j: self.sents[j][1]
        if unknown or not singles:
            return ev
        rr = self._rerank(question, [text(j) for j in singles])
        masked_q = self._mask(question, known)
        mm = self._rerank(masked_q, [self._mask(text(j), known) for j in singles]) if known else rr
        key = ((lambda r, m, c: r + self.p['masked_weight'] * m + self.p['cosine_weight'] * c) if known
               else (lambda r, m, c: c))
        r, m, c, j = max(((r, m, float(cos[j]), j) for r, m, j in zip(rr, mm, singles)),
                         key=lambda x: (round(key(*x[:3]), DIGITS), -x[3]))
        ev['single'] = {'sent': j, 'rerank': r, 'masked': m, 'cosine': c}
        per_note = {}
        for x in singles:
            per_note[self.sents[x][0]] = max(per_note.get(self.sents[x][0], -1.0), float(cos[x]))
        best = sorted(per_note.values(), reverse=True)
        ev['lead'] = best[0]
        ev['gap'] = best[0] - best[1] if len(best) > 1 else 0.0
        ev['relief'] = best[0] - float(np.mean([cos[x] for x in singles]))
        pairs = self._pairs(seeds, known, cos)
        if pairs:
            join = (lambda p: ' '.join(map(text, p[1:]))) if known else (lambda p: ' '.join(dict.fromkeys(map(text, p))))
            scores = self._rerank(question, [join(p) for p in pairs])
            r, (_, link, k) = max(zip(scores, pairs), key=lambda x: (x[0], -x[1][1], -x[1][2]))
            m = self._rerank(masked_q, [self._mask(text(link) + ' ' + text(k), known)])[0] if known else r
            ev['pair'] = {'sent': k, 'link': link, 'rerank': r, 'masked': m, 'cosine': float(cos[k])}
        return ev

    # ------------------------------------------------------------------ decision
    def _choose(self, ev):
        """The linked pair when it beats the single sentence by the margin, else the single sentence."""
        margin = self.p['pair_margin' if ev['named'] else 'chain_margin']
        use = ev['pair'] and ev['pair']['rerank'] > ev['single']['rerank'] + margin
        return ev['pair'] if use else ev['single']

    def _support(self, ev, pick):
        """How well the evidence supports an answer; below zero means abstain.

        A question that names something is judged on relevance scores of the chosen evidence. One that only
        describes something is judged on whether a single note stands out: every vault has a nearest note,
        so a high similarity by itself says little."""
        pair = float('link' in pick)
        if ev['named']:
            w, f = self.p['named_support'], (pick['rerank'], pick['masked'], pick['cosine'], pair)
        else:
            w, f = self.p['unnamed_support'], (ev['lead'], ev['gap'], ev['relief'], pair)
        return round(sum(a * b for a, b in zip(w, f)) + w[-1], DIGITS)

    def _span(self, question, sentence):
        """The sentence, or its best-scoring run of whole clauses when it is longer than MAX_ANSWER."""
        if len(sentence) <= MAX_ANSWER:
            return sentence
        cuts = [0] + [m.end() for m in re.finditer(r'[,;:]\s+|\s+[\u2013\u2014-]\s+', sentence)] + [len(sentence)]
        spans = [sentence[a:b].strip() for x, a in enumerate(cuts) for b in cuts[x + 1:] if 0 < b - a <= MAX_ANSWER]
        words = [m.start() for m in re.finditer(r'\S+', sentence)]
        spans = spans or [sentence[a:a + MAX_ANSWER].rsplit(' ', 1)[0].strip() for a in words[::10]]
        scores = self._rerank(question, spans)
        return max(zip(scores, spans), key=lambda x: (x[0], len(x[1]), x[1]))[1]

    def ask(self, question):
        """Rank, gather evidence, decide -> the adapter contract dict plus raw `scores`."""
        ev = self.evidence(question)
        single, pair = ev['single'], ev['pair']
        pick = self._choose(ev) if single else None
        support = self._support(ev, pick) if pick else None
        out = {'retrieved': ev['retrieved'], 'answer': None, 'citations': [],
               'top_score': pick['rerank'] if pick else 0.0,
               'scores': {'top_rerank': single and single['rerank'], 'masked_rerank': single and single['masked'],
                          'cosine': single and single['cosine'], 'pair_rerank': pair and pair['rerank'],
                          'pair_margin': round(pair['rerank'] - single['rerank'], DIGITS) if single and pair else None,
                          'used_pair': bool(pick and 'link' in pick), 'support': support, 'named': ev['named'],
                          'entity_unknown': ev['unknown'], 'lead': round(ev['lead'], 4), 'gap': round(ev['gap'], 4),
                          'relief': round(ev['relief'], 4)}}
        if pick is None or support < 0:
            return out
        cited = [pick['link'], pick['sent']] if 'link' in pick else [pick['sent']]
        out['answer'] = self._span(question, self.sents[pick['sent']][1])
        out['citations'] = [{'note': self.ids[self.sents[j][0]], 'quote': self.sents[j][1]} for j in cited]
        return out


def make(**kwargs):
    """Factory used by bench/run.py; kwargs come from the SYSTEMS entry."""
    return Adapter(**kwargs)
