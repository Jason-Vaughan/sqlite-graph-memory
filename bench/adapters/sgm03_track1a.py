# -*- coding: utf-8 -*-
"""sgm03-track1a — experimental: v2 retrieval, answers bound to the entity the question names.

Charter SGM-03, Track 1. Standard library and SQLite only: no model, no key. Ranking is
`tangleclaw-style` v2 unchanged. What is new is how the answer sentence is chosen.

1. Entity. The longest note titles (or link labels that always mean one note) found in the question.
   A capitalized name that the vault does not hold, or a first name that two notes share, abstains.
2. Candidates. A sentence counts only if it is about that entity: it is in the entity's note and does
   not open with another note's title, or it mentions the entity from another note.
3. Linked pairs. A sentence that links the entity to a second note, plus one sentence of that note.
   Both are cited, and the second is the answer. The question must point at the second note: it shares a
   word with the linking sentence or uses the second note's own frontmatter `type` as a word ("the ship
   that ..."). Without that, a fact about a neighbour would pass for a fact about the entity.
4. Score. The share of the question's remaining words found in the sentence or pair, weighted by how
   rare each word is, plus a small preference for people on "who" and for places on "where", minus a
   small cost for a second note.
5. Shape. "How many" needs any expression of quantity and "when" any expression of time, else it
   abstains. Both lists are ordinary English, written from general knowledge. Among those that pass,
   a plain number or a calendar date is preferred.
6. Lineage. `superseded_by` is followed to the end of the chain. "Original" goes to its start.

It has no synonym table and no list of note types beyond generic words for a person. If the question
names no entity it answers like v2, from the best overlapping sentence, and abstains only when nothing
overlaps, so its abstention check covers only questions that name one. It cannot tell an attribute
that was never written down from one written in other words: that is what sgm03_track1b tries.
"""
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tangleclaw  # noqa: E402
from bench_core import WIKI_RX, normalize  # noqa: E402

SYSTEMS = {'sgm03-track1a': {}}
MAX_ANSWER = 200
PERSON_TYPES = {'person', 'people', 'contact'}
FRONT_RX = re.compile(r'\A---\r?\n.*?\r?\n---\r?\n', re.S)
WORD_RX = re.compile(r'[^\W_]+')
NAME_RX = re.compile(r"[^\W\d_][\w'’-]*")
BLOCK_RX = re.compile(r'(?:[-*+]\s|\d+[.)]\s|\|)')
BRACKETS_RX = re.compile(r'\[\[|\]\]')
ABBREV_RX = re.compile(r'(?:^|[\s(])(?:[A-Z]|Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|No|vs|etc|approx|e\.g|i\.e)\.$')
MONTH = r'(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*'
DATE_RX = re.compile(r'\b(?:1[0-9]|20)\d\d(?:-\d\d-\d\d)?\b|\b\d{1,2} %s\b|\b%s \d{1,2}\b' % (MONTH, MONTH), re.I)
# Dates that cannot be the count asked for. "1500 people" and "in 1200 homes" stay numbers.
NOT_A_COUNT_RX = re.compile(r'\b\d{4}-\d\d-\d\d\b|\b\d{1,2} %s\b(?: \d{4}\b)?|\b%s \d{1,2}\b(?:,? \d{4}\b)?|\b%s,? \d{4}\b|'
                            r'\b(?:in|since|by|until|from|before|after) (?:1[0-9]|20)\d\d\b(?!\s+[a-z])' % (MONTH, MONTH, MONTH), re.I)
NUMBER_RX = re.compile(
    r'(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w.]*\.?\d)|[\u00bc-\u00be\u2150-\u215e]|\b(?:zero|one|two|three|four|five|six|seven|eight|'
    r'nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|'
    r'hundreds?|thousands?|millions?|billions?|trillions?|dozens?)\b', re.I)
QUANTITY_RX = re.compile(
    r'\b(?:no|none|nobody|nothing|never|single|sole|only|alone|once|twice|thrice|both|double|triple|twins?|triplets|pairs?|couple|trio|'
    r'quartet|score|gross|half|halves|thirds?|quarters?|few|several|many|much|numerous|countless|all|every|each|enough|free|any|some|'
    r'little|most|unlimited|entire|whole|full|empty)\b', re.I)
TIME_RX = re.compile(
    r'\b\d{1,2}[:.]\d\d\b|\b\d{1,2} ?[ap]\.?m\b|\b\d+(?:st|nd|rd|th|s)\b|\b\d{3,4}\b|\b(?:%s)\b' % '|'.join((
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?|(?:mon|tues|wednes|thurs|fri|satur|sun)days?|springs?|summers?|autumns?|fall|winters?|seasons?",
        r"seconds?|minutes?|hours?|days?|nights?|weeks?|weekends?|fortnights?|months?|quarters?|years?|decades?|century|centuries|ages?|era",
        r"now|today|tonight|tomorrow|yesterday|mornings?|noon|midday|afternoons?|evenings?|midnight|dawn|dusk|sunrise|sunset|o'clock|"
        r"daily|nightly|weekly|monthly|quarterly|yearly|annual(?:ly)?|hourly|christmas|easter|holidays?|birthday|anniversary",
        r"when|whenever|while|once|before|after|afterwards|during|until|till|since|ago|later|earlier|early|late|soon|recently|lately|"
        r"formerly|previously|currently|always|never|immediately|eventually|first|last|next|then|upon|as soon as|by the time")), re.I)
PLACE_RX = re.compile(r'\b(?:in|at|from|near) (?:the )?[^\W\d_a-z]')
SLOT_RX = re.compile(r'\b(?:what|which)\s+(.+)', re.I)
SHAPES = (('number', re.compile(r'\bhow (?:many|much)\b', re.I)),
          ('date', re.compile(r'\bwhen\b|\b(?:what|which) (?:year|date|day|month)\b', re.I)),
          ('person', re.compile(r'\bwho(?:m|se)?\b', re.I)), ('place', re.compile(r'\bwhere\b', re.I)))
ORIGINAL = {'original', 'originally', 'initial', 'initially'}
# Snowball English stopword list, whole and unedited: 174 entries, as shipped by Apache Lucene in
# analysis/snowball/english_stop.txt (BSD licence, file sha256 2107506a5699...). Chosen before scoring.
STOP_TEXT = """i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her
hers herself it its itself they them their theirs themselves what which who whom this that these those am is are was
were be been being have has had having do does did doing would should could ought i'm you're he's she's it's we're
they're i've you've we've they've i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll they'll isn't aren't
wasn't weren't hasn't haven't hadn't doesn't don't didn't won't wouldn't shan't shouldn't can't cannot couldn't mustn't
let's that's who's what's here's there's when's where's why's how's a an the and but if or because as until while of at
by for with about against between into through during before after above below to from up down in out on off over under
again further then once here there when where why how all any both each few more most other some such no nor not only
own same so than too very"""


def words(text):
    """Lowercase words of any script; an apostrophe splits, so a possessive leaves a lone 's'."""
    return WORD_RX.findall(text.lower())


STOP = set(words(STOP_TEXT))


class Sentence:
    """One sentence of a note: its verbatim text, the notes it links to and its words."""

    def __init__(self, note, index, raw):
        self.note, self.index, self.text = note, index, normalize(raw)
        self.links = [m.group(1).split('#')[0].rsplit('/', 1)[-1].strip().lower() for m in WIKI_RX.finditer(raw)]
        self.words = words(self.text)
        self.line = ' %s ' % ' '.join(self.words)


def split_note(raw):
    """Sentences of a note body as raw text. Headings are skipped, wrapped lines are joined.

    A link is never split, whatever its label holds. A sentence is left out if it could not be
    quoted: it keeps raw brackets, or it is not verbatim in the normalized note.
    """
    blocks, new, whole = [], True, normalize(raw)
    for line in FRONT_RX.sub('', raw, count=1).splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            new = True
        elif re.fullmatch(r'\|[\s|:-]+', line):
            if blocks and blocks[-1].startswith('|'):
                blocks.pop()                                            # a table's header is not a fact
        elif new or BLOCK_RX.match(line):
            blocks.append(line)
            new = False
        else:
            blocks[-1] += ' ' + line
    for text in blocks:
        start, links, found = 0, [m.span() for m in WIKI_RX.finditer(text)], []
        for m in re.finditer(r'(?<=[.!?])\s+(?=\S)', text):
            nxt = text[m.end()]
            if any(a < m.start() < b for a, b in links):
                continue
            if (nxt.isupper() or nxt.isdigit() or nxt in '["\'(“-') and not ABBREV_RX.search(text[:m.start()]):
                found.append(text[start:m.start()])
                start = m.end()
        yield from (s for s in found + [text[start:]] if normalize(s) in whole and not BRACKETS_RX.search(normalize(s)))


class Adapter(tangleclaw.Adapter):
    """v2 retrieval with entity-bound, one-hop answer extraction."""

    def __init__(self, hop_cost=0.05, preference=0.25, incoming_cost=0.05, bind=True, pairs=True, point=True,
                 type_word=True, shape=True, person=True, min_support=0.0):
        """The three weights are set on DEV seeds 1-5. The switches exist for the ablation."""
        super().__init__()
        self.hop_cost, self.preference, self.incoming_cost = hop_cost, preference, incoming_cost
        self.bind, self.pairs, self.shape, self.person, self.min_support = bind, pairs, shape, person, min_support
        self.point, self.type_word = point, type_word

    def info(self):
        """Leaderboard metadata with every setting of this row."""
        out = super().info()
        out['config'].update({
            'implementation': 'SGM-03 Track 1 experiment on top of tangleclaw-style v2 retrieval (stdlib + SQLite)',
            'answer': 'sentence about the named entity, or a linking sentence plus one sentence of the linked note',
            'abstain': 'unknown or ambiguous name; no quantity for "how many"; no time for "when"; support below min_support',
            'unnamed_questions': 'no entity in the question: best overlapping sentence of the top 3 notes, abstains only on no overlap',
            'hop_cost': self.hop_cost, 'preference': self.preference, 'incoming_cost': self.incoming_cost,
            'min_support': self.min_support,
            'switches': {k: getattr(self, k) for k in ('bind', 'pairs', 'point', 'type_word', 'shape', 'person')},
            'type_word': "a question word equal to a linked note's own `type` counts as pointing at that note",
            'number_pattern': NUMBER_RX.pattern, 'quantity_pattern': QUANTITY_RX.pattern,
            'date_pattern': DATE_RX.pattern, 'time_pattern': TIME_RX.pattern, 'place_pattern': PLACE_RX.pattern,
            'person_types': sorted(PERSON_TYPES),
            'stopwords': 'Snowball English, 174 entries, via Apache Lucene english_stop.txt, sha256 2107506a5699',
            'stemmer': None,
        })
        return out

    # ------------------------------------------------------------------ index
    def norm(self, ws):
        """Words as they are compared. T1-A compares them unchanged."""
        return list(ws)

    def setup(self, vault_dir, work_dir):
        """v2's index, plus sentences, titles and word rarity."""
        super().setup(vault_dir, work_dir)
        front = {k: tangleclaw.parse_frontmatter(t) for k, t in self.raw.items()}
        self.type_keys = {k: set(self.norm(words(f.get('type', '')))) for k, f in front.items()}
        self.people = {k for k, f in front.items() if f.get('type', '').lower() in PERSON_TYPES}
        self.sents = {k: [Sentence(k, i, s) for i, s in enumerate(split_note(t))] for k, t in self.raw.items()}
        every = [s for ss in self.sents.values() for s in ss]
        for s in every:
            s.keys = set(self.norm(s.words))
        df = Counter(w for s in every for w in s.keys)
        self.rare = {w: math.log(1 + (len(every) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.unseen = math.log(1 + (len(every) + 0.5) / 0.5)
        self.blob = '\n'.join(' %s ' % ' '.join(words(normalize(t))) for t in self.raw.values())
        self._index_titles(front, every)
        self.mentions = {k: [s for s in every if s.note != k and self._mentions(s, k)] for k in self.raw}

    def _index_titles(self, front, every):
        """self.titles: {title words: note ids}. A link label counts only if it always means one note."""
        titles, labels = {}, {}
        for k, raw in self.raw.items():
            heading = re.search(r'^#\s+(.+)$', raw, re.M)
            for t in (front[k].get('title', ''), heading.group(1) if heading else ''):
                titles.setdefault(tuple(words(normalize(t))), set()).add(k)
            for m in WIKI_RX.finditer(raw):
                target = m.group(1).split('#')[0].rsplit('/', 1)[-1].strip().lower()
                if m.group(2) and target in self.raw:
                    labels.setdefault(tuple(words(m.group(2))), set()).add(target)
        for t, ids in labels.items():
            if len(ids) == 1:
                titles.setdefault(t, ids)
        for t, ids in list(titles.items()):
            if t[:1] == ('the',):
                titles.setdefault(t[1:], ids)
        self.titles = {t: ids for t, ids in titles.items() if set(t) - STOP}
        self.names = {}
        for t, ids in self.titles.items():
            for k in ids:
                self.names.setdefault(k, []).append(' %s ' % ' '.join(t))
        self.title_word = {}
        for t, ids in self.titles.items():
            for w in set(t) - STOP:
                self.title_word.setdefault(w, set()).update(ids)
        self.longest = max(map(len, self.titles), default=0)

    def _mentions(self, s, note):
        """True when the sentence links to the note or writes one of its titles."""
        return note in s.links or any(n in s.line for n in self.names.get(note, ()))

    def _title_at(self, ws, i):
        """Longest title starting at word i -> (note ids, length) or (None, 0)."""
        for n in range(min(self.longest, len(ws) - i), 0, -1):
            ids = self.titles.get(tuple(ws[i:i + n]))
            if ids:
                return ids, n
        return None, 0

    # ------------------------------------------------------------------ lineage
    def _live(self, note):
        """End of the superseded_by chain. A missing target or a cycle leaves the note as it is."""
        seen, cur = {note}, note
        while self.meta_map[cur][0] == 'superseded' and self.meta_map[cur][1] in self.raw:
            cur = self.meta_map[cur][1]
            if cur in seen:
                return note
            seen.add(cur)
        return cur

    def _usable(self, note, past, original):
        """Current notes on a present question; on "original", not a note that replaced another one."""
        if not past:
            return self._live(note) == note
        return not (original and any(m == ('superseded', note) and self._live(k) != k for k, m in self.meta_map.items()))

    # ------------------------------------------------------------------ question
    def _names_in(self, question):
        """Capitalized names as word lists. A lone first word is capitalized by position, not as a name."""
        runs, end = [], None
        for m in NAME_RX.finditer(question):
            if not m.group(0)[0].isupper():
                continue
            ws = [w for w in words(m.group(0)) if len(w) > 1]
            joined = end is not None and not question[end:m.start()].strip()
            runs[-1][1].extend(ws) if joined else runs.append([m.start(), ws])
            end = m.end()
        first = NAME_RX.search(question)
        out = []
        for at, ws in runs:
            if ws and first and at == first.start() and (len(ws) == 1 or ws[0] in STOP):
                ws = ws[1:]
            ws = [w for w in ws if w not in STOP]
            if ws:
                out.append(ws)
        return out

    def _read(self, question):
        """-> (entity note ids, required phrases, content words, those that may point at a second note, shape), or None to abstain."""
        ws = words(question)
        found, rest, i = [], [], 0
        while i < len(ws):
            ids, n = self._title_at(ws, i)
            if ids:
                found.append((ids, ws[i:i + n]))
            else:
                rest.append(ws[i])
            i += n or 1
        covered = {w for _, t in found for w in t}
        entity, phrases = [k for ids, _ in found for k in sorted(ids)], []
        for name in self._names_in(question):
            left = [w for w in name if w not in covered]
            if not left:
                continue
            if any(' %s ' % w not in self.blob for w in left):
                return None                                             # a name the vault never writes
            if len(left) < len(name):
                continue                                                # a title plus a known word
            if len(name) > 1 and ' %s ' % ' '.join(name) not in self.blob:
                return None                                             # known words, unknown name
            owners = self.title_word.get(name[0], set()) if len(name) == 1 else set()
            if len(owners) > 1:
                return None                                             # a name that several notes share
            if owners:
                entity += sorted(owners)
            else:
                phrases.append(' %s ' % ' '.join(name))
            rest = [w for w in rest if w not in name]
        kind = None
        for name, rx in SHAPES:
            m = rx.search(question)
            if m:
                kind, used = name, words(m.group(0))
                rest = [w for w in rest if w not in used]
                break
        content = list(dict.fromkeys(self.norm([w for w in rest if w not in STOP and len(w) > 1])))
        slot = []                                                       # "which tool ...": the answer itself
        m = SLOT_RX.search(question)
        for w in words(m.group(1)) if m else ():
            if w in STOP:
                break
            slot.append(w)
        pointers = set(content) - set(self.norm(slot))
        return entity, phrases, content, pointers, kind

    # ------------------------------------------------------------------ scoring
    def _weight(self, w):
        """Rarity of a word over the vault's sentences; a word never seen weighs the most."""
        return self.rare.get(w, self.unseen)

    def _support(self, content, keys):
        """Rarity-weighted share of the question's content words found in `keys`."""
        total = sum(map(self._weight, content))
        return sum(self._weight(w) for w in content if w in keys) / total if total else 1.0

    def _fits(self, s, kind, entity):
        """Does the sentence plainly hold the kind of answer the question asks for?"""
        if kind == 'number':
            return NUMBER_RX.search(NOT_A_COUNT_RX.sub(' ', s.text)) is not None
        if kind == 'date':
            return DATE_RX.search(s.text) is not None
        if kind == 'person':
            return self.person and any(t in self.people and t not in entity for t in s.links)
        return kind == 'place' and PLACE_RX.search(s.text) is not None

    def _possible(self, s, kind):
        """Could the sentence answer "how many" or "when" in any ordinary wording?"""
        wide = {'number': QUANTITY_RX, 'date': TIME_RX}.get(kind)
        return wide is None or self._fits(s, kind, ()) or wide.search(s.text) is not None

    def _about(self, s, note):
        """True unless a sentence in this note opens with another note's title and never names this one."""
        if not self.bind or self._mentions(s, note):
            return True
        start = 1 if s.words[:1] == ['the'] else 0
        ids, _ = self._title_at(s.words, start)
        return not ids or note in ids

    def _candidates(self, entity, phrases, past, original):
        """Yield (linking sentence or None, answer sentence, comes from another note)."""
        ok = {k for k in self.raw if self._usable(k, past, original)}
        for k in entity:
            own = [s for s in self.sents[k] if self._about(s, k)] if k in ok else []
            near = [s for s in self.mentions[k] if s.note in ok]
            if not self.bind:
                near = [s for n in self.last_ranked[:3] if n in ok for s in self.sents[n]]
            for s in own:
                yield None, s, False
            for s in near:
                yield None, s, True
            if not self.pairs:
                continue
            for link in own:
                for t in dict.fromkeys(link.links):
                    if t in ok and t != k:
                        for s in self.sents[t]:
                            if self._about(s, t):
                                yield link, s, False
            for link in near:
                for s in self.sents[link.note]:
                    if s is not link and self._about(s, link.note):
                        yield link, s, True
        if phrases and not entity:
            for k in sorted(ok):
                for s in self.sents[k]:
                    if all(p in s.line for p in phrases):
                        yield None, s, False

    def _best(self, cands, content, pointers, kind, entity):
        """Highest-scoring candidate -> (score, support, link, sentence, margin) or None."""
        scored, seen = [], set()
        for link, s, incoming in cands:
            if len(s.text) > MAX_ANSWER or (link, s) in seen:
                continue
            seen.add((link, s))
            fits = self._fits(s, kind, entity)
            if self.shape and not self._possible(s, kind):
                continue
            keys = s.keys
            if link:
                named = self.type_keys[s.note] & pointers if self.type_word else set()
                if self.point and not (link.keys & pointers or named):
                    continue                                            # the question never points there
                if not fits and not any(w in s.keys and w not in link.keys for w in content):
                    continue                                            # the second note adds nothing
                keys = s.keys | link.keys | named
            support = self._support(content, keys)
            score = (support + self.preference * fits - self.hop_cost * (link is not None)
                     - self.incoming_cost * incoming)
            tie = self._support(content, s.keys)                        # prefer the answer sentence itself
            scored.append(((-round(score, 9), -round(tie, 9), link is not None, s.note, s.index,
                            link.note if link else '', link.index if link else 0), support, link, s))
        if not scored:
            return None
        scored.sort(key=lambda x: x[0])
        top = scored[0]
        margin = scored[1][0][0] - top[0][0] if len(scored) > 1 else -top[0][0]
        return -top[0][0], top[1], top[2], top[3], margin

    def ask(self, question):
        """v2's ranking with this adapter's answer -> the adapter contract dict, plus raw scores."""
        base = super().ask(question)
        cues = set(words(question))
        past, original = bool(cues & (tangleclaw.PAST_CUES | ORIGINAL)), bool(cues & ORIGINAL)
        ranked = list(dict.fromkeys(n for k in base['retrieved'] for n in ((k,) if past else (self._live(k), k))))
        self.last_ranked = ranked = ranked[:tangleclaw.TOPN]
        out = {'retrieved': ranked, 'answer': None, 'citations': [], 'top_score': base['top_score'],
               'scores': {'named': None, 'support': None, 'score': None, 'margin': None, 'pair': None}}
        read = self._read(question)
        if read is None:
            out['scores']['named'] = 'unknown'
            return out
        entity, phrases, content, pointers, kind = read
        named = bool(entity or phrases)
        if named:
            best = self._best(self._candidates(entity, phrases, past, original), content, pointers, kind, entity)
        else:
            pool = [n for n in ranked if self._usable(n, past, False)][:3]
            best = self._best(((None, s, False) for n in pool for s in self.sents[n]), content, pointers, None, ())
        out['scores']['named'] = 'yes' if named else 'no'
        if best is None:
            return out
        score, support, link, s, margin = best
        out['scores'].update(support=round(support, 6), score=round(score, 6), margin=round(margin, 6), pair=link is not None)
        if (support < self.min_support) if named else support == 0:
            return out
        out['answer'] = s.text
        out['citations'] = [{'note': x.note, 'quote': x.text} for x in ((link, s) if link else (s,))]
        return out


def make(**kwargs):
    """Factory used by bench/run.py and bench/bakeoff.py."""
    return Adapter(**kwargs)
