# -*- coding: utf-8 -*-
"""sgm03-track1b — experimental: sgm03-track1a plus published stemming and a support check.

Charter SGM-03, Track 1. Two changes from T1-A, nothing else:

1. Words are compared by stem ("headed" = "head"). The stemmer is SQLite's own FTS5 `porter` tokenizer,
   the published Porter algorithm, used as it is. Irregular forms ("led", "written") stay different.
2. When the question names an entity, the sentence about it must also support what was asked: the
   rarity-weighted share of the question's other words found in the answer sentence (or linked pair)
   must reach `min_support`. Below that it abstains.

The price is stated, not hidden: a fact written in words that share no stem with the question looks
exactly like a fact that is missing, so this check abstains on both.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sgm03_track1a  # noqa: E402

SYSTEMS = {'sgm03-track1b': {}}


class Adapter(sgm03_track1a.Adapter):
    """T1-A with Porter stems and a minimum support for the asked relation."""

    def __init__(self, min_support=0.1, stem=True, **kwargs):
        """`min_support` is set on DEV seeds 1-5. `stem` exists for the ablation."""
        super().__init__(min_support=min_support, **kwargs)
        self.stem, self.stems, self.porter = stem, {}, None

    def info(self):
        """T1-A's metadata with the stemmer named."""
        out = super().info()
        out['config']['stemmer'] = 'SQLite %s FTS5 porter unicode61' % sqlite3.sqlite_version if self.stem else None
        return out

    def setup(self, vault_dir, work_dir):
        """Open the stemmer, then build T1-A's index with it."""
        self.stems = {}
        self.porter = sqlite3.connect(':memory:')
        self.porter.execute("CREATE VIRTUAL TABLE w USING fts5(x, tokenize='porter unicode61')")
        self.porter.execute('CREATE VIRTUAL TABLE v USING fts5vocab(w, instance)')
        super().setup(vault_dir, work_dir)

    def teardown(self):
        """Close the stemmer as well as the index."""
        if self.porter is not None:
            self.porter.close()
            self.porter = None
        super().teardown()

    def norm(self, ws):
        """Porter stem of each word, cached for the life of the adapter."""
        if not self.stem:
            return list(ws)
        new = sorted(set(ws) - set(self.stems))
        if new:
            self.porter.execute('DELETE FROM w')
            self.porter.executemany('INSERT INTO w(rowid, x) VALUES (?, ?)', enumerate(new, 1))
            got = dict(self.porter.execute('SELECT doc, term FROM v'))
            self.stems.update((w, got.get(i, w)) for i, w in enumerate(new, 1))
        return [self.stems[w] for w in ws]


def make(**kwargs):
    """Factory used by bench/run.py and bench/bakeoff.py."""
    return Adapter(**kwargs)
