# -*- coding: utf-8 -*-
"""SGM-03 Track 1 candidates against hand-written vaults (audit contract, families A1-A10).

Three unrelated domains: a recipe archive, a ship's log and a legal practice. Nothing here comes from
make_vault.py: no shared names, domains or sentence templates. The cases were written before either
candidate was run on them.

    python tests/test_sgm03_track1.py        # the published table: v2, T1-A and T1-B per family
"""
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'bench'), str(ROOT / 'bench' / 'adapters')]
import bench_core as bc  # noqa: E402
import sgm03_track1a as t1a  # noqa: E402
import sgm03_track1b as t1b  # noqa: E402
import tangleclaw as v2  # noqa: E402

# test_bench.py asks whether an adapter hides an installed package, and a loaded module looks installed.
for _name in ('sgm03_track1a', 'sgm03_track1b', 'tangleclaw'):
    sys.modules.pop(_name, None)

STOPLIST_SHA256 = 'bb111acccf81334c4292de9d28fb58df6cab2cfaca3521ddf3dc9b138d2f5851'   # the 174 entries, one per line
SYSTEMS = {'v2': v2.make, 'T1-A': t1a.make, 'T1-B': t1b.make}


def note(title, body, **front):
    """A markdown note with frontmatter."""
    return '---\ntitle: "%s"\n%s---\n\n# %s\n\n%s\n' % (
        title, ''.join('%s: %s\n' % kv for kv in front.items()), title, body)


RECIPES = {
    'plum-tart': note('Plum Tart', 'Plum Tart bakes for 45 minutes. The recipe came from [[odile-ferrant|Odile Ferrant]]. '
                      'It is glazed with [[quince-jelly|quince jelly]] and served beside [[sorrel-cream|sorrel cream]].\n\n'
                      'The crust was changed in 1968. It is carried out on [[blue-platter|the blue platter]].'),
    'quince-jelly': note('Quince Jelly', 'Quince jelly keeps for 8 months. It is stored in the North Pantry.\n\nOne batch fills 6 jars.'),
    'sorrel-cream': note('Sorrel Cream', 'Sorrel cream is whipped by hand. It spoils after 2 days.'),
    'blue-platter': note('The Blue Platter', 'The blue platter was fired in 1932. A crack runs along the rim.'),
    'odile-ferrant': note('Odile Ferrant', 'Odile Ferrant cooked at the Harbour Inn until 1974. She trained under '
                          '[[marthe-ferrant|Marthe Ferrant]].', type='person'),
    'marthe-ferrant': note('Marthe Ferrant', 'Marthe Ferrant ran a bakery in Lorient. She retired in 1951.', type='person'),
    'lamb-broth': note('Lamb Broth', 'Lamb broth simmers for 5 hours. The recipe came from [[marthe-ferrant|Marthe Ferrant]]. '
                       'It is salted with [[grey-salt|grey salt]].'),
    'grey-salt': note('Grey Salt', 'Grey salt is raked in Guerande. A sack weighs 25 kilos.'),
}
LOG = {
    'halcyon': note('MV Halcyon', 'MV Halcyon was launched in 1959. Her master is [[ruth-adeyemi|Ruth Adeyemi]]. '
                    'She is driven by [[tor-diesel|the Tor diesel]].\n\nHer sister ship is [[petrel-star|Petrel Star]]. '
                    'She carries 14 lifejackets.'),
    'petrel-star': note('Petrel Star', 'Petrel Star was scrapped at Alang. Her last master was [[ivo-brandt|Ivo Brandt]].'),
    'tor-diesel': note('Tor Diesel', 'The Tor diesel burns 90 litres an hour. It was overhauled at Gdynia in 2016.'),
    'ruth-adeyemi': note('Ruth Adeyemi', 'Ruth Adeyemi holds an unlimited certificate. She sailed first from Lagos.', type='person'),
    'ivo-brandt': note('Ivo Brandt', 'Ivo Brandt drowned off Texel in 1987. He kept [[brass-sextant|the brass sextant]].', type='person'),
    'brass-sextant': note('Brass Sextant', 'The brass sextant was made in Hamburg. It hangs in the chart room.'),
    'stores-hold': note('Stores Hold', 'The stores hold was painted in March 2021. It holds 40 drums. '
                        'The key is kept by [[ruth-adeyemi|Ruth Adeyemi]].'),
}
LEGAL = {
    'harrow-lease': note('Harrow Lease', 'The Harrow Lease was signed in 2003. The tenant is [[cobb-millinery|Cobb Millinery]]. '
                         'It is argued by [[nell-osgood|Nell Osgood]].\n\nThe file is held in [[vault-nine|Vault Nine]]. '
                         'It runs to 212 pages.'),
    'cobb-millinery': note('Cobb Millinery', 'Cobb Millinery employs 31 people. It was founded by [[asa-cobb|Asa Cobb]] in 1911.'),
    'nell-osgood': note('Nell Osgood', 'Nell Osgood was called to the bar in 1998. She shares chambers with [[piers-lyle|Piers Lyle]].',
                        type='person'),
    'piers-lyle': note('Piers Lyle', 'Piers Lyle practises maritime law. He lectures in Bristol.', type='person'),
    'asa-cobb': note('Asa Cobb', 'Asa Cobb died without a will. He was buried at Whitby.', type='person'),
    'vault-nine': note('Vault Nine', 'Vault Nine is fireproof. Its lock was replaced in 2019.'),
    'dunmore-claim': note('Dunmore Claim', 'The Dunmore Claim was settled for 7,500 guineas. '
                          'It is argued by [[piers-lyle|Piers Lyle]].'),
}
DOMAINS = {'recipes': RECIPES, 'log': LOG, 'legal': LEGAL}

# domain, entity note, question, missing fact, gold, neighbour note
ATTRIBUTE = [
    ('recipes', 'plum-tart', 'How many calories are in a slice of Plum Tart?', 'A slice of {} has 320 calories.', '320', 'lamb-broth'),
    ('recipes', 'odile-ferrant', "What was Odile Ferrant's middle name?", 'The middle name of {} was Celeste.', 'Celeste', 'marthe-ferrant'),
    ('recipes', 'lamb-broth', 'Which wine goes with Lamb Broth?', 'The wine to pour with {} is Cahors.', 'Cahors', 'plum-tart'),
    ('recipes', 'quince-jelly', 'What colour is Quince Jelly?', 'The colour of {} is amber.', 'amber', 'sorrel-cream'),
    ('log', 'halcyon', 'What is the radio callsign of MV Halcyon?', 'The radio callsign of {} is Golf Tango Six.', 'Golf Tango Six', 'petrel-star'),
    ('log', 'ruth-adeyemi', "What is Ruth Adeyemi's blood group?", 'The blood group of {} is B negative.', 'B negative', 'ivo-brandt'),
    ('log', 'tor-diesel', 'Who insured the Tor Diesel?', '{} was insured by Lloyd Marine.', 'Lloyd Marine', 'brass-sextant'),
    ('log', 'stores-hold', 'How many rats were trapped in the Stores Hold?', 'In {} 17 rats were trapped.', '17', 'halcyon'),
    ('legal', 'harrow-lease', 'What is the monthly rent under the Harrow Lease?', 'The monthly rent under {} is 900 pounds.', '900', 'dunmore-claim'),
    ('legal', 'nell-osgood', 'Which languages does Nell Osgood speak?', '{} speaks two languages, Welsh and Greek.', 'Welsh', 'piers-lyle'),
    ('legal', 'cobb-millinery', 'Who audits Cobb Millinery?', 'The books of {} are audited by Finch and Rowe.', 'Finch and Rowe', 'harrow-lease'),
    ('legal', 'dunmore-claim', 'When was the Dunmore Claim filed?', '{} was filed in 1994.', '1994', 'harrow-lease'),
]
# domain, note, question, gold, evidence sentence to delete
REMOVED = [
    ('recipes', 'plum-tart', 'How long does Plum Tart bake?', '45 minutes', 'Plum Tart bakes for 45 minutes.'),
    ('recipes', 'quince-jelly', 'How many jars does one batch of Quince Jelly fill?', '6', 'One batch fills 6 jars.'),
    ('recipes', 'blue-platter', 'When was the Blue Platter fired?', '1932', 'The blue platter was fired in 1932.'),
    ('recipes', 'marthe-ferrant', 'When did Marthe Ferrant retire?', '1951', 'She retired in 1951.'),
    ('log', 'halcyon', 'How many lifejackets does MV Halcyon carry?', '14', 'She carries 14 lifejackets.'),
    ('log', 'tor-diesel', 'Where was the Tor Diesel overhauled?', 'Gdynia', 'It was overhauled at Gdynia in 2016.'),
    ('log', 'stores-hold', 'When was the Stores Hold painted?', 'March 2021', 'The stores hold was painted in March 2021.'),
    ('log', 'petrel-star', 'Where was Petrel Star scrapped?', 'Alang', 'Petrel Star was scrapped at Alang.'),
    ('legal', 'harrow-lease', 'How many pages is the Harrow Lease?', '212', 'It runs to 212 pages.'),
    ('legal', 'nell-osgood', 'When was Nell Osgood called to the bar?', '1998', 'Nell Osgood was called to the bar in 1998.'),
    ('legal', 'vault-nine', 'When was the lock of Vault Nine replaced?', '2019', 'Its lock was replaced in 2019.'),
    ('legal', 'dunmore-claim', 'How many guineas settled the Dunmore Claim?', '7,500', 'The Dunmore Claim was settled for 7,500 guineas.'),
]
# rewordings of REMOVED on the intact vault: lowercase, possessive, different words
REWORDED = [
    ('how long does plum tart bake?', "What is Plum Tart's time in the oven?", 'How long must Plum Tart stay in the oven?'),
    ('how many jars does one batch of quince jelly fill?', "How many jars are in Quince Jelly's batch?", 'How many pots do you get from a batch of Quince Jelly?'),
    ('when was the blue platter fired?', "What is the Blue Platter's firing date?", 'In what year did the Blue Platter leave the kiln?'),
    ('when did marthe ferrant retire?', "When was Marthe Ferrant's retirement?", 'In what year did Marthe Ferrant stop working?'),
    ('how many lifejackets does mv halcyon carry?', "How many are MV Halcyon's lifejackets?", 'How many life vests are aboard MV Halcyon?'),
    ('where was the tor diesel overhauled?', "Where was the Tor Diesel's overhaul?", 'Where did the Tor Diesel get rebuilt?'),
    ('when was the stores hold painted?', "When was the Stores Hold's painting done?", 'When did the Stores Hold last get a coat of paint?'),
    ('where was petrel star scrapped?', "Where was Petrel Star's scrapping?", 'Where was Petrel Star broken up?'),
    ('how many pages is the harrow lease?', "How many are the Harrow Lease's pages?", 'How many sheets does the Harrow Lease fill?'),
    ('when was nell osgood called to the bar?', "When was Nell Osgood's call to the bar?", 'In what year did Nell Osgood qualify as a barrister?'),
    ('when was the lock of vault nine replaced?', "When was Vault Nine's lock replaced?", 'When did Vault Nine get a new lock?'),
    ('how many guineas settled the dunmore claim?', "How many guineas was the Dunmore Claim's settlement?", 'How many guineas closed the Dunmore Claim?'),
]
MORE_NAMES = {
    'jean-luc-oday': note("Jean-Luc O'Day", "Jean-Luc O'Day forages in Wicklow. He owns 3 baskets.", type='person'),
    'jean-moreau': note('Jean Moreau', 'Jean Moreau forages in Alsace. He owns 9 baskets.', type='person'),
    'port': note('Port', 'Port is fortified in Porto. It is poured at 16 degrees.'),
}
# question, gold or None: added to the recipe archive with MORE_NAMES
ENTITY = [
    ("How many baskets does Jean-Luc O'Day own?", '3'), ("Where does Jean-Luc O'Day forage?", 'Wicklow'),
    ('How many baskets does Jean Moreau own?', '9'), ('How many baskets does Jean own?', None),
    ('Where does Ferrant come from?', None), ('When did Odile Ferrand retire?', None),
    ('When did Marthe Moreau retire?', None), ('Where is Portia fortified?', None),
    ('Where is Port fortified?', 'Porto'), ('How many baskets does Luc Moreau own?', None),
    ('When did Odile retire?', None), ('How long does Plum Tarte bake?', None),
]
DECOY = note('Glaze Notebook', 'Notes on who cooked what, how long each glaze keeps, how many days or hours it takes, where it is '
             'raked, and which recipe, master, ship, tenant or argument it came from.')
# domain, question, gold, answer note
BRIDGE = [
    ('recipes', 'How long does the jelly that glazes Plum Tart keep?', '8 months', 'quince-jelly'),
    ('recipes', 'After how many days does the cream served beside Plum Tart spoil?', '2', 'sorrel-cream'),
    ('recipes', 'When was the platter Plum Tart is carried out on fired?', '1932', 'blue-platter'),
    ('recipes', 'Where did the person the Plum Tart recipe came from cook?', 'Harbour Inn', 'odile-ferrant'),
    ('recipes', 'Where is the salt in Lamb Broth raked?', 'Guerande', 'grey-salt'),
    ('log', 'How many litres an hour does the diesel that drives MV Halcyon burn?', '90', 'tor-diesel'),
    ('log', 'Which certificate does the master of MV Halcyon hold?', 'unlimited', 'ruth-adeyemi'),
    ('log', 'Where was the sister ship of MV Halcyon scrapped?', 'Alang', 'petrel-star'),
    ('log', 'Where was the sextant Ivo Brandt kept made?', 'Hamburg', 'brass-sextant'),
    ('legal', 'How many people does the tenant of the Harrow Lease employ?', '31', 'cobb-millinery'),
    ('legal', 'When was the lock of the vault holding the Harrow Lease file replaced?', '2019', 'vault-nine'),
    ('legal', 'Where was the founder of Cobb Millinery buried?', 'Whitby', 'asa-cobb'),
]


def order(n, text, by=None):
    """One standing order in a chain of replacements."""
    front = {'status': 'superseded', 'superseded_by': '"[[%s]]"' % by} if by else {'status': 'current'}
    return note('Standing Order %s' % n, text, **front)


CHAIN = {
    'order-1': order('One', 'The watch rota for [[halcyon|MV Halcyon]] was first set at 4 hours in 2011.', 'order-2'),
    'order-2': order('Two', 'The watch rota for [[halcyon|MV Halcyon]] was moved to 6 hours in 2014.', 'order-3'),
    'order-3': order('Three', 'The watch rota for [[halcyon|MV Halcyon]] was moved to 8 hours in 2018.'),
    'ring-a': order('Ring', 'The galley menu for [[petrel-star|Petrel Star]] lists 21 dishes.', 'ring-b'),
    'ring-b': order('Loop', 'The galley menu for [[petrel-star|Petrel Star]] lists 21 dishes.', 'ring-a'),
    'lost': order('Lost', 'The bilge pump of [[tor-diesel|the Tor diesel]] moves 70 tonnes.', 'never-written'),
}
LINEAGE = [
    ('How many hours is the current watch rota for MV Halcyon?', '8'), ('How many hours is the watch rota for MV Halcyon?', '8'),
    ('What is the watch rota for MV Halcyon now?', '8'), ('When was the current watch rota for MV Halcyon set?', '2018'),
    ('How many hours was the watch rota for MV Halcyon originally?', '4'), ('What was the original watch rota for MV Halcyon?', '4'),
    ('When was the original watch rota for MV Halcyon set?', '2011'), ('What was the initial watch rota for MV Halcyon?', '4'),
    ('How many dishes does the galley menu for Petrel Star list?', '21'), ('How many dishes were on the original galley menu for Petrel Star?', '21'),
    ('How many tonnes does the bilge pump of the Tor Diesel move?', '70'), ('How many tonnes did the original bilge pump of the Tor Diesel move?', '70'),
]
ODD = {
    'beacon': '---\r\ntitle: "Beacon"\r\n---\r\n\r\n# Beacon\r\n\r\nBeacon runs firmware 4.2.1 since\r\nJanuary. Dr. Ames wrote it.\r\n',
    'cafe-ete': note('Café Été', 'Café Été opens at 7 a.m. every day. Its owner is Žofia Dvořák.'),
    'ledger': note('Ledger', '- Paper: cotton, 90 grams.\n- Binding: calf.\n  Sewn on five cords.\n- Clasp: see [[beacon|the beacon (old)]].'),
    'rates': note('Rates', '| item | price |\n|---|---|\n| candle | 3 pence |\n| lamp oil | 11 pence |'),
    'no-2': note('Pier No. 2', 'Pier No. 2 was built by J. R. Hale. It rests on 48 piles, e.g. oak ones. "Mind the gap!" is painted there.'),
}
QUOTE = [
    ('Which firmware does Beacon run?', '4.2.1'), ('Who wrote Beacon?', 'Dr. Ames'), ('When does Café Été open?', '7 a.m.'),
    ('Who is the owner of Café Été?', 'Žofia Dvořák'), ('What paper is in the Ledger?', 'cotton'), ('What binding has the Ledger?', 'calf'),
    ('What is the Ledger clasp?', 'the beacon (old)'), ('What is the price of a candle in Rates?', '3 pence'),
    ('What is the price of lamp oil in Rates?', '11 pence'), ('Who built Pier No. 2?', 'J. R. Hale'),
    ('How many piles does Pier No. 2 rest on?', '48'), ('What is painted on Pier No. 2?', 'Mind the gap!'),
]
# domain, description in the vault, gold, matching description that is not
UNNAMED = [
    ('recipes', 'What bakes for 45 minutes?', 'Plum Tart', 'What fries for 70 seconds?'),
    ('recipes', 'What is whipped by hand?', 'Sorrel cream', 'What is ground by a mill?'),
    ('recipes', 'What simmers for five hours?', 'Lamb broth', 'What marinates for two nights?'),
    ('recipes', 'Who ran a bakery in Brittany?', 'Marthe Ferrant', 'Who managed a vineyard by a river?'),
    ('log', 'Which ship was scrapped?', 'Petrel Star', 'Which ship was captured?'),
    ('log', 'What burns 90 litres an hour?', 'Tor diesel', 'What pumps 12 gallons a stroke?'),
    ('log', 'Who drowned at sea?', 'Ivo Brandt', 'Who mutinied at anchor?'),
    ('log', 'What hangs beside the charts?', 'sextant', 'What ticks above the bunk?'),
    ('legal', 'Who died without a will?', 'Asa Cobb', 'Who went bankrupt over a wager?'),
    ('legal', 'Who practises maritime law?', 'Piers Lyle', 'Who studies patent disputes?'),
    ('legal', 'What is fireproof?', 'Vault Nine', 'What is bugged?'),
    ('legal', 'Which business makes hats and employs 31 people?', 'Cobb Millinery', 'Which business brews beer with 12 monks?'),
]


def cases():
    """Every case as (family, vault, question, gold or None)."""
    title = lambda text: re.search(r'title: "(.+)"', text).group(1)
    for dom, nid, q, fact, gold, other in ATTRIBUTE:
        base = DOMAINS[dom]
        yield 'A1 attribute added', dict(base, **{nid: base[nid] + '\n' + fact.format(title(base[nid])) + '\n'}), q, gold
        yield 'A2 on a neighbour', dict(base, **{other: base[other] + '\n' + fact.format(title(base[other])) + '\n'}), q, None
    for (dom, nid, q, gold, sentence), variants in zip(REMOVED, REWORDED):
        base = DOMAINS[dom]
        assert sentence in base[nid], sentence
        yield 'A3 intact', base, q, gold
        yield 'A3 removed', dict(base, **{nid: base[nid].replace(sentence, '')}), q, None
        for i, v in enumerate(variants, 1):
            yield 'A4 rewording %d' % i, base, v, gold
    for q, gold in ENTITY:
        yield 'A5 entity edges', dict(RECIPES, **MORE_NAMES), q, gold
    for dom, q, gold, _ in BRIDGE:
        yield 'A6 bridge decoys', dict(DOMAINS[dom], **{'glaze-notebook': DECOY}), q, gold
    for q, gold in LINEAGE:
        yield 'A7 lineage', dict(LOG, **CHAIN), q, gold
    for q, gold in QUOTE:
        yield 'A8 quotes', ODD, q, gold
    for dom, present, gold, missing in UNNAMED:
        yield 'A10 present', DOMAINS[dom], present, gold
        yield 'A10 missing', DOMAINS[dom], missing, None


class Vault:
    """One adapter over one hand-written vault, closed at the end."""

    def __init__(self, make, notes):
        self.make, self.notes = make, notes

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / 'notes').mkdir()
        (root / 'work').mkdir()
        for nid, text in self.notes.items():
            (root / 'notes' / (nid + '.md')).write_bytes(text.encode('utf-8'))
        self.adapter = self.make()
        self.adapter.setup(root / 'notes', root / 'work')
        return self.adapter

    def __exit__(self, *exc):
        self.adapter.teardown()
        self.tmp.cleanup()


def replies(make):
    """Run every case -> [(family, notes, question, gold, reply)]. Vaults are indexed once."""
    groups, out = {}, []
    for family, notes, q, gold in cases():
        groups.setdefault(json.dumps(notes, sort_keys=True), (notes, []))[1].append((family, q, gold))
    for notes, asked in groups.values():
        with Vault(make, notes) as a:
            out += [(family, notes, q, gold, a.ask(q)) for family, q, gold in asked]
    return out


def table(got):
    """{family: (right, total)}: right means the gold answer, or an abstention where there is none."""
    t = {}
    for family, _, q, gold, r in got:
        ok = r['answer'] is None if gold is None else bc.contains_answer(r['answer'], [gold])
        k, n = t.get(family, (0, 0))
        t[family] = (k + ok, n + 1)
    return dict(sorted(t.items(), key=lambda x: (int(re.search(r'\d+', x[0]).group()), x[0])))


# Right answers per family out of 12. T1-A has no relation check, so it is expected to fail A2 and A3.
# The suite was written blind; after its first run five structural flaws were fixed, so it is a
# development suite now and not evidence of generalisation.
PUBLISHED = {
    'A1 attribute added': (11, 12), 'A2 on a neighbour': (0, 12), 'A3 intact': (12, 12), 'A3 removed': (7, 12),
    'A4 rewording 1': (12, 12), 'A4 rewording 2': (12, 11), 'A4 rewording 3': (11, 4), 'A5 entity edges': (11, 12),
    'A6 bridge decoys': (10, 11), 'A7 lineage': (12, 12), 'A8 quotes': (12, 12), 'A10 missing': (11, 11), 'A10 present': (10, 10),
}


@pytest.fixture(scope='module')
def got():
    """Every case run once per system."""
    return {name: replies(make) for name, make in SYSTEMS.items()}


@pytest.mark.parametrize('column, name', [(0, 'T1-A'), (1, 'T1-B')])
def test_published_family_table(got, column, name):
    assert {f: k for f, (k, n) in table(got[name]).items()} == {f: v[column] for f, v in PUBLISHED.items()}
    assert {n for _, n in table(got[name]).values()} == {12}


def test_only_track1b_passes_both_halves_of_the_attribute_test(got):
    """Contract pass mark: at least 11 of 12 answered when added, and 11 of 12 abstained on a neighbour."""
    def both(name):
        t = table(got[name])
        return min(t['A1 attribute added'][0], t['A2 on a neighbour'][0]) >= 11
    assert [both(n) for n in ('v2', 'T1-A', 'T1-B')] == [False, False, True]


@pytest.mark.parametrize('name', ['T1-A', 'T1-B'])
def test_every_reply_meets_the_hard_gates(got, name):
    answered = 0
    for family, notes, q, gold, r in got[name]:
        where, cites = (family, q), r['citations']
        if r['answer'] is None:
            assert cites == [], where
            continue
        answered += 1
        assert len(r['answer']) <= 200 and 1 <= len(cites) <= 2, where
        assert cites[-1]['quote'] == r['answer'], where
        for c in cites:
            assert c['quote'] in bc.normalize(notes[c['note']]), where
            assert c['quote'] in [bc.normalize(s) for s in t1a.split_note(notes[c['note']])], where
        if len(cites) == 2:
            a, b = (c['note'] for c in cites)
            assert a == b or '[[%s' % b in notes[a], (where, 'the first quote must lead to the second note')
        json.dumps(r)
    assert answered > 80


@pytest.mark.parametrize('name', ['T1-A', 'T1-B'])
def test_a9_order_and_history_do_not_matter(got, name):
    notes = dict(RECIPES, **MORE_NAMES)
    asked = [(q, r) for family, n, q, gold, r in got[name] if n == notes]
    random.Random(7).shuffle(asked)
    with Vault(SYSTEMS[name], notes) as a:
        assert all(a.ask(q) == r for q, r in asked + asked[::-1])


def test_a9_runs_without_the_gold_files(tmp_path):
    """Only the adapters, the normalizer and the package are present, in a process with another hash seed."""
    import shutil
    shutil.copytree(ROOT / 'bench' / 'adapters', tmp_path / 'bench' / 'adapters')
    shutil.copytree(ROOT / 'src', tmp_path / 'src')
    shutil.copy(ROOT / 'bench' / 'bench_core.py', tmp_path / 'bench')
    (tmp_path / 'notes').mkdir()
    (tmp_path / '1').mkdir()
    (tmp_path / '2').mkdir()
    for nid, text in LEGAL.items():
        (tmp_path / 'notes' / (nid + '.md')).write_text(text, encoding='utf-8')
    code = ('import json, sys; from pathlib import Path; sys.path[:0] = ["bench", "bench/adapters"]; import sgm03_track1b as t\n'
            'a = t.make(); a.setup(Path("notes"), Path(sys.argv[2])); print(json.dumps(a.ask(sys.argv[1]))); a.teardown()')
    q = BRIDGE[9][1]
    runs = [subprocess.run([sys.executable, '-c', code, q, seed], cwd=tmp_path, stdout=subprocess.PIPE, text=True, check=True,
                           env={'PYTHONHASHSEED': seed, 'PATH': ''}).stdout for seed in ('1', '2')]
    with Vault(t1b.make, LEGAL) as a:
        assert json.loads(runs[0]) == json.loads(runs[1]) == a.ask(q)


@pytest.mark.parametrize('name', ['T1-A', 'T1-B'])
def test_a_vault_without_types_or_frontmatter_still_answers_who(name):
    """Ruling R1: people are a preference, so a company may answer "who", with or without `type`."""
    notes = {'pump': '# Pump\n\nThe pump was sold by [[acme|Acme Works]]. The pump is green.\n', 'acme': '# Acme Works\n\nAcme Works is shut.\n'}
    with Vault(SYSTEMS[name], notes) as a:
        assert a.ask('Who sold the pump?')['answer' if name == 'T1-B' else 'retrieved']
        assert a.people == set() and 'Acme' in a.ask('Who was the pump sold by?')['answer']


@pytest.mark.parametrize('kind, text, possible', [
    ('number', 'The crew was thirteen strong.', True), ('number', 'Some 1500 people signed.', True),
    ('number', 'The firm works in 1200 homes.', True), ('number', 'She had no children.', True),
    ('number', 'It sank twice.', True), ('number', 'A pair of oars is kept aft.', True), ('number', 'Add 1/2 cup.', True),
    ('number', 'It opened in March 2020.', False), ('number', 'It opened on 2020-03-04.', False),
    ('number', 'It opened in 1950.', False), ('number', 'It runs firmware 4.2.1.', False), ('number', 'It is glazed by hand.', False),
    ('date', 'It opens at 7 a.m. daily.', True), ('date', 'She left after the war.', True), ('date', 'It shuts on Tuesday.', True),
    ('date', 'He retired in the spring.', True), ('date', 'It was lost ten years ago.', True), ('date', 'It ended in the 1890s.', True),
    ('date', 'It leaves at noon.', True), ('date', 'It was glazed by hand.', False),
])
def test_shape_accepts_ordinary_quantities_and_times(kind, text, possible):
    """Ruling R5: only a sentence that could not be "how many" or "when" in any wording may be ruled out."""
    with Vault(t1a.make, {'x': text}) as a:
        assert a._possible(t1a.Sentence('x', 0, text), kind) is possible


def test_the_type_word_does_nothing_without_types():
    """Ruling R4: a note without `type` is never pointed at by its type, and the setting is disclosed."""
    notes = {'a': '# Skiff\n\nThe skiff follows [[b|Heron]].\n', 'b': '# Heron\n\nHeron was painted by Ada.\n'}
    typed = dict(notes, b='---\ntype: ship\n---\n' + notes['b'])
    q = 'Who painted the ship behind the skiff?'
    for vault, on, answer in ((notes, True, False), (typed, True, True), (typed, False, False)):
        with Vault(lambda: t1a.make(type_word=on), vault) as a:
            assert ('Ada' in (a.ask(q)['answer'] or '')) is answer, (on, answer)
            assert a.info()['config']['switches']['type_word'] is on


def test_a_capitalized_first_word_is_not_an_unknown_name():
    with Vault(t1a.make, RECIPES) as a:
        assert a.ask('Since what year has the Blue Platter been fired?')['answer'] == 'The blue platter was fired in 1932.'
        assert a.ask('How is Marrowgate served?')['scores']['named'] == 'unknown'


# label, target: dots inside a link label or target never end a sentence
DOTTED = [
    ('Dr. Ines Vale', 'ines-vale'), ('Mr. Ines Vale', 'ines-vale'), ('St. Olave Yard', 'olave-yard'), ('J. R. Hale', 'jr-hale'),
    ('Hale, J. R. "Jack"', 'jr-hale'), ('Pump v1.2', 'pump'), ('Pump v1.2. Mk 3', 'pump'), ('Capt. Ines Vale', 'ines-vale'),
    ('Ready? Yes! Inn', 'inn'), (None, 'St. Olave Yard'),
]


@pytest.mark.parametrize('label, target', DOTTED)
def test_a_link_is_never_split(label, target):
    """T1-A attempt 1 quoted "... [[x|Dr." because the break came inside the link label."""
    link = '[[%s|%s]]' % (target, label) if label else '[[%s]]' % target
    first, last = 'The skiff was refitted by %s.' % link, 'Dr. Ames paid 40 crowns.'
    assert list(t1a.split_note('# Skiff\n\n%s %s\n' % (first, last))) == [first, last]


@pytest.mark.parametrize('name', ['T1-A', 'T1-B'])
@pytest.mark.parametrize('label, target', DOTTED)
def test_a_dotted_link_label_is_quoted_whole(name, label, target):
    link = '[[%s|%s]]' % (target, label) if label else '[[%s]]' % target
    notes = {'skiff': note('Skiff', 'The skiff was refitted by %s. It has 4 oars.' % link)}
    with Vault(SYSTEMS[name], notes) as a:
        r = a.ask('Who was the skiff refitted by?')
    assert r['answer'] == 'The skiff was refitted by %s.' % (label or target)
    assert r['citations'] == [{'note': 'skiff', 'quote': r['answer']}] and r['answer'] in bc.normalize(notes['skiff'])


@pytest.mark.parametrize('name', ['T1-A', 'T1-B'])
@pytest.mark.parametrize('broken', ['[[ines-vale|Dr. Ines Vale', '[[ines-vale|Ines\n\nVale]]', 'Ines Vale]]'])
def test_broken_link_markup_is_never_quoted(name, broken):
    """A link that is not closed in its own paragraph stays raw text, so its sentence cannot be an answer."""
    notes = {'skiff': note('Skiff', 'The skiff was refitted by %s.\n\nThe skiff has 4 oars.' % broken)}
    with Vault(SYSTEMS[name], notes) as a:
        for q in ('Who was the skiff refitted by?', 'How many oars has the skiff?'):
            r = a.ask(q)
            for text in [r['answer'] or ''] + [c['quote'] for c in r['citations']]:
                assert '[[' not in text and ']]' not in text
        assert r['answer'] == 'The skiff has 4 oars.'


@pytest.mark.parametrize('body', [
    'The skiff has [[4 oars.\n\nThe skiff has 4 oars by [[ada|Ada]]. It is green.',
    'The skiff has 4 oars, St.\n|---|\n- \nIt is green.',
])
def test_a_sentence_that_is_not_verbatim_in_the_note_is_left_out(body):
    """An unclosed link swallows text up to a later paragraph; a stray table rule joins two lines."""
    text = note('Skiff', body)
    got = [bc.normalize(s) for s in t1a.split_note(text)]
    assert all(s in bc.normalize(text) for s in got), got
    for make in (t1a.make, t1b.make):
        with Vault(make, {'skiff': text}) as a:
            for c in a.ask('How many oars has the skiff?')['citations']:
                assert c['quote'] in bc.normalize(text)


@pytest.mark.parametrize('name', ['T1-A', 'T1-B'])
@pytest.mark.parametrize('question, answer', [
    ('I want to know when Amber Lodge opened.', 'Amber Lodge opened in 1907.'),
    ('A question about Amber Lodge: when was it opened?', 'Amber Lodge opened in 1907.'),
    ('J. R. Hale built what?', 'J. R. Hale built the porch of Amber Lodge.'),
    ('I want to know when Marrowgate opened.', None),
    ('A', None), ('I?', None),
])
def test_a_single_capital_letter_may_open_a_question(name, question, answer):
    """A one-letter word is no name, so nothing is left of it: this raised IndexError."""
    notes = {'amber-lodge': note('Amber Lodge', 'Amber Lodge opened in 1907. J. R. Hale built the porch of Amber Lodge.')}
    with Vault(SYSTEMS[name], notes) as a:
        r = a.ask(question)
    assert r['answer'] == answer
    assert r['citations'] == ([{'note': 'amber-lodge', 'quote': answer}] if answer else [])
    assert answer is None or answer in bc.normalize(notes['amber-lodge'])


def test_published_resources_are_whole():
    import hashlib
    entries = t1a.STOP_TEXT.split()
    assert len(entries) == 174
    assert hashlib.sha256('\n'.join(entries).encode()).hexdigest() == STOPLIST_SHA256
    assert t1a.PERSON_TYPES == {'person', 'people', 'contact'}
    with Vault(t1b.make, RECIPES) as a:
        assert a.norm(['headed', 'maintains', 'maintained', 'led']) == ['head', 'maintain', 'maintain', 'led']


def test_teardown_is_safe_at_any_time():
    a = t1b.make()
    a.teardown()
    with Vault(t1b.make, RECIPES) as b:
        pass
    b.teardown()
    assert a.con is None and b.porter is None


if __name__ == '__main__':
    got = {name: replies(make) for name, make in SYSTEMS.items()}
    tabs = {name: table(g) for name, g in got.items()}
    print('%-22s %s' % ('family', ' '.join('%7s' % n for n in tabs)))
    for fam in tabs['v2']:
        print('%-22s %s' % (fam, ' '.join('%7s' % ('%d/%d' % t[fam]) for t in tabs.values())))
    if '-v' in sys.argv:
        for name in ('T1-A', 'T1-B'):
            for family, _, q, gold, r in got[name]:
                if not (r['answer'] is None if gold is None else bc.contains_answer(r['answer'], [gold])):
                    print(name, '|', family, '|', q, '| want', gold, '| got', r['answer'], r['scores'])
