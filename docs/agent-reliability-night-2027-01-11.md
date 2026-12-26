# Agent Reliability Night, Mon 11 Jan 2027, 17:00 UTC / 09:00 PT: opening slot runbook

**Speaker:** Lord JSON (Jason Vaughan). **Format:** 15 minutes, zero slides, one terminal.
**Working title:** *Memory that says "that changed": what a 202-note bench taught TangleClaw about agent recall.*

Everything in the core twelve minutes runs offline, with no model and no API key: the `memory-bench`
reference adapters and one pytest file. The only optional network-touching piece is the closer, and it
has a prep step and a fallback. Every note shown on screen is synthetic (the bench's fictional lab and
the trap vault from `tests/test_lexical_trap_lineage.py`); no real or private notes appear.

---

## 0. Prep checklist (T-1 day, then again T-1 hour)

- [ ] The demo commit must be the fork's `main` at `f4477b2` or later (it contains PRs #8, #9 and #11). If
      block F prints `0.768  0.790`, the checkout is older and still has the v1 `tangleclaw-style` row.
- [ ] Clone at the demo commit, `cd` into the repo root. Python 3.12 virtualenv:
      `pip install -e . pytest` (numpy and pytest are all the core demo needs).
- [ ] Terminal: 100 columns x 30 rows, font 18+, dark theme. `export TQDM_DISABLE=1 SGM_NO_STAR_PROMPT=1`.
- [ ] Pre-flight, must print exactly these tails:
      - `python -m pytest -q tests/test_lexical_trap_lineage.py` -> `20 passed, 1 xfailed`
      - `python bench/validate.py --reproduce tangleclaw-style --tolerance 0` -> `ok   tangleclaw-style reproduces`
      - `python bench/run.py --system bm25` -> an `OVERALL  91  0.768  0.790 ...` row in about a second
- [ ] Optional closer only: `pip install 'sqlite-graph-memory[lite]'`, then `sgm-index bench/vault`
      (downloads the 1.1 GB embedding model once) and one `sgm-ask --ab --rerank "..."` run (caches the
      0.5 GB reranker). Then turn Wi-Fi off and run the closer once more. If it does not run offline,
      drop the closer and show `docs/demo.gif` instead.
- [ ] Have this file and `docs/v0312-upstream-delta-audit.md` open in a second tab for Q&A.
- [ ] Clear the shell history or start a fresh shell; keep the command blocks below in a scratch file to paste from.

---

## 1. Timeline

| clock | segment | on screen |
|---|---|---|
| 00:00 | Hook | nothing yet, talk |
| 01:30 | The bench in one command | block A |
| 03:30 | Lesson 1 (#92): a dense pool sized for 28k notes is a third of a 200-note vault | block B |
| 05:30 | Lessons 2 and 3 (#113, #114): words are not meaning; names switch the graph off | block C |
| 07:30 | Lesson 4 (#132/#144) and the lexical trap, live | blocks D and E |
| 11:00 | What TangleClaw #3700 took from it, and the receipt | block F |
| 13:00 | Optional closer: a hop the plain search cannot make | block G, or `docs/demo.gif` |
| 14:00 | Close and the four numbers | talk |

### 00:00 Hook (90 s, talk)

Agents forget between sessions. The worse failure is remembering the wrong version: the deadline that
moved, the rule that was replaced, the decision that was retracted. Reliability for a memory layer is
four things: find the note, quote it word for word, know when it changed, and say "not in the vault"
when it is not. The next twelve minutes measure each of those on a public bench, then show the one
failure plain search cannot see, and the one frontmatter line that fixes it.

### 01:30 Block A: the bench in one command (2 min)

```bash
python bench/run.py --system bm25
```

Expected (about a second, stdlib only):

```
class                  n    R@5   R@10     ans  cite_vb faithful  abstain  f_abst
absent_attribute      12    -      -       -        -      1.000    0.000     -
absent_entity         10    -      -       -        -      1.000    0.800     -
bridge                15  1.000  1.000   0.133    0.133    1.000      -     0.000
fact                  28  1.000  1.000   0.607    0.607    1.000      -     0.000
paraphrase            10  0.000  0.100   0.000    0.000    1.000      -     0.200
paraphrase_bridge      6  0.000  0.083   0.000    0.000    1.000      -     0.167
temporal              10  1.000  1.000   1.000    1.000    1.000      -     0.000
OVERALL               91  0.768  0.790   0.420    0.420    1.000    0.364   0.043
```

Say: 202 synthetic notes about a fictional lab, 91 questions, 22 of them unanswerable on purpose. Seven
classes, no combined score: a system that retrieves well and invents an answer to an unanswerable
question must look bad somewhere. CI recomputes every number on the board from per-question outputs,
so a typed-in number cannot get onto it.

### 03:30 Block B: Lesson 1, the pool (#92) (2 min)

```bash
python eval/run_ablation.py --list-grid
```

```
cell               hops ghops gmax topk  entity_gate
0-hop                 0    15   40   60  True
1-hop                 1    15   40   60  True
...
topk-15               1    15   40   15  True
topk-20               1    15   40   20  True
topk-80               1    15   40   80  True
...
entity-gate-off       1    15   40   60  False
```

Say: the pilot that shipped this code indexes ~28k curated notes, so a 60-note dense pool is a sliver.
On a 200-note vault the same pool is a third of everything you own: the graph hop and the reranker are
then sorting noise. `#92` added `--pool N` (`BRAIN_TOPK_RETRIEVE`) to `sgm-ask` and the ablation runner,
and `topk-15` to the default grid, so the pool is a measured parameter instead of a constant. Lesson:
every constant in a retrieval pipeline is a vault-size assumption.

### 05:30 Block C: Lessons 2 and 3, meaning and names (#113, #114) (2 min)

Point back at the Block A table, `paraphrase` row: `0.000`. Then:

```bash
python -c "import sys; sys.path.insert(0,'src'); from sqlite_graph_memory.brain_ask import looks_like_entity as f; print(f('Project Heron deadline'), f('approaches to agent memory'), f('NotebookLM'), f('RAG'))"
```

```
True False True False
```

Say, lesson 2 (`#113`): the paraphrase class shares zero content words with its note by construction. BM25
and FTS5 score exactly 0.00 on it, `tangleclaw-style` reaches 0.20 by following a link and still answers
none of them, and the dense baseline scores 1.00. Keep the two failure modes apart in your metrics: "could
not find it" and "answered anyway". The abstention column is the second one, and it is the weak column for
everybody: the best any system on the board does is decline 45% of the unanswerable questions.

Lesson 3 (`#114`): the wikilink graph helps theme queries and hurts name queries, because a name's card
links to everything. So the entity gate switches the hop off for name-shaped queries only. Conservative
by design: on doubt it returns `False` and the graph stays on. Since `#94`, a gated query still follows
one kind of link, `superseded_by`, which is where the next segment starts.

### 07:30 Block D: Lesson 4, the zero-overlap trap (#132/#144), and Block E: the lexical trap live (3.5 min)

Say first (30 s): the 1-hop neighbour trap. A note linked from the top hit, with zero direct similarity or
zero shared words, never enters the candidate set if admission requires its own score to be positive.
`#132`/`#144` is that trap in `brain_ask.py`, and `bench/adapters/tangleclaw.py` had the same line (`if
bm25_scores.get(nb, 0.0) > 0`). Fork PRs #11 and #9 fix the two. The honest ablation columns `gate_rate`,
`hop_applied_rate` and `rank_churn` exist because a metric can stay flat for two opposite reasons: the gate
fired, or the hop fired and admitted nothing the ranker needed.

Then the trap you can see. Run from the repo root:

```bash
python - <<'PY'
import importlib.util, sys, tempfile
from pathlib import Path
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / 'tests'))
from test_lexical_trap_lineage import write_trap_vault, CURRENT_Q, ORIGINAL_Q

def adapter(name, vault, work):
    p = ROOT / 'bench' / 'adapters' / name
    spec = importlib.util.spec_from_file_location('demo_' + p.stem, p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    a = m.make(); work.mkdir(); a.setup(vault, work); return a

with tempfile.TemporaryDirectory() as td:
    vault = write_trap_vault(Path(td) / 'notes')
    print('vault: %d synthetic notes' % len(list(vault.glob('*.md'))))
    rows = {n: adapter(n, vault, Path(td) / ('work-' + n[:-3])) for n in ('bm25.py', 'sqlite_fts5.py', 'tangleclaw.py')}
    for q in (CURRENT_Q, ORIGINAL_Q):
        print('\nQ: %s' % q)
        for name, a in rows.items():
            out = a.ask(q)
            print('  %-12s top-1 %-36s answer: %s' % (name[:-3], out['retrieved'][0], out['answer']))
PY
```

Expected:

```
vault: 6 synthetic notes

Q: What is the current deadline for Project Heron?
  bm25         top-1 decision-2025-02-07-heron-deadline   answer: On 7 February 2025, the steering group set the deadline for Project Heron to 7 May 2026.
  sqlite_fts5  top-1 decision-2025-02-07-heron-deadline   answer: On 7 February 2025, the steering group set the deadline for Project Heron to 7 May 2026.
  tangleclaw   top-1 decision-2025-08-16-heron-deadline   answer: On 16 August 2025, the steering group moved the deadline for Project Heron to 4 November 2027, replacing the earlier decision.

Q: What deadline was originally set for Project Heron?
  bm25         top-1 decision-2025-02-07-heron-deadline   answer: On 7 February 2025, the steering group set the deadline for Project Heron to 7 May 2026.
  sqlite_fts5  top-1 decision-2025-02-07-heron-deadline   answer: On 7 February 2025, the steering group set the deadline for Project Heron to 7 May 2026.
  tangleclaw   top-1 decision-2025-02-07-heron-deadline   answer: On 7 February 2025, the steering group set the deadline for Project Heron to 7 May 2026.
```

Say: the outdated decision calls its own deadline "current" (it was, when it was written) and repeats
every content word of the question at least three times as often as the replacement does. BM25 and
SQLite FTS5 rank it first and the extractive answer is the stale date. The third row reads the same
notes with the same lexical scores and gets 4 November 2027 for one reason: two frontmatter lines,
`status: superseded` and `superseded_by: "[[...]]"`. Ask for the *original* deadline and all three
agree, because a past-time cue switches the lineage off. The committed bench cannot show this: its
current notes are the only ones containing the word "current", so plain term matching already scores
1.00 on `temporal`. The trap is the case the bench lacks.

Then the receipt, including what does not work yet:

```bash
python -m pytest -q tests/test_lexical_trap_lineage.py -k "lexical_rankers or promotes or chain or keeps_dense"
```

```
...x...                                                                  [100%]
6 passed, 14 deselected, 1 xfailed in 0.11s
```

Say: the `x` is a strict expected failure. A two-step chain (old, newer, current) is followed one hop, so
the adapter ranks the middle decision first. The quoted answer is still the current deadline, because
superseded notes are dropped from the answer pool; the ranking is what is wrong. The test asserts the
behaviour we want and is marked to turn red the day the code follows the chain, so nobody removes the marker
by accident. Same file: in `brain_ask.py` the replacement enters the top-12 behind the louder note
(Recall@12 1.0, MRR 0.5). `sgm-ask` lifts it to `max(own, 0.5 * seed)`, which moves it up the list but never
past the note that links to it; bi-temporal demotion is a flag in the home pipeline, not in the package.
Honest limits on screen beat a clean demo.

Do not mix up the two 1-hop formulas if asked: `brain_ask.py` takes the larger score,
`max(own, 0.5 * seed)`, so a neighbour never beats its seed. The bench adapter adds,
`own + 0.5 * seed`, so a linked note can. In the adapter the `superseded_by` target is not a hop
neighbour at all: the lineage step puts it directly ahead of the superseded note.

### 11:00 Block F: what TangleClaw #3700 took from it (2 min)

```bash
python bench/validate.py --reproduce tangleclaw-style --tolerance 0
```

```
OVERALL               91  0.804  0.804   0.420    0.420    1.000    0.455   0.043
reproduce tangleclaw-style: worst metric drift 0.0000 (tolerance 0.0000); 0/91 questions changed (max 0)
ok   tangleclaw-style reproduces
```

Say: TangleClaw is a multi-session agent orchestrator; its continuity notes and rulings are markdown with
`superseded_by` lineage, and `#3700` is cross-session history search for them. The design is a clean-room
copy of the pattern this bench measured: keyword ranking over whole notes, one hop of typed links,
`superseded_by` lineage so a replaced ruling is flagged historical instead of returned as truth, an
abstention gate for names the corpus never saw, zero embedding model by default, and a reproduce gate with
tolerance zero so a number on a dashboard is a number someone can recompute. The `tangleclaw-style` row on
this board is that recipe in Python: one Okapi BM25 ranker plus one-hop promotion. You just watched it
reproduce with zero drift. R@5 0.80, 10 of 10 on replaced decisions, 10 of 10 abstaining on absent entities,
and no correct answer on paraphrase (R@5 0.20). The dense baseline wins recall (0.93) and loses abstention
(0.18). Phase 1 of `#3700` is a pull request under review (TangleClaw PR #4136); say "in review", not
"shipped".

If asked about FTS5: SQLite's own FTS5 rank is an optional setting of the adapter (`ranker='fts5'`), used
instead of BM25. The two are never fused.

### 13:00 Block G: optional closer (1 min, only if the T-1 prep passed offline)

```bash
cd "$(mktemp -d)" && cp -R "$OLDPWD/bench/vault" notes && sgm-index ./notes > /dev/null 2>&1 \
  && sgm-ask --ab --rerank 'In which programming language is the tool behind Project Ouzel written?' | sed -n '/ASSOCIATIVE/,$p' | head -6; cd "$OLDPWD"
```

Expected: `tool-lanternfish` in the associative list marked `<== +graph`, found only through the link
from `project-ouzel`. Fallback: open `docs/demo.gif`, the same vault and question recorded by
`docs/demo.sh` (without `--rerank`).

### 14:00 Close (1 min, talk)

Four numbers to leave with: **0.93 vs 0.80** (dense recall beats lexical on this vault), **0.18 vs 0.45**
(and loses on knowing when to stay silent), **0.00** (paraphrase answers, every lexical row), **4 November 2027**
(the answer only the lineage gets right). And one rule the code lives by: measure before adding a stage.
The reranker shipped on day one, measured later, and lost (nDCG@12 0.815 dense vs 0.640 reranked); it has
been off by default since 0.3.7.

---

## 2. Metrics sheet

### Committed bench (`bench/LEADERBOARD.md`, memory-bench v0.1, 202 notes, 91 questions)

| system | R@5 | R@10 | answer | abstains when absent | false abstain | temporal R@5 | paraphrase R@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain-rag (e5-base chunks, reference) | 0.93 | 0.94 | 0.33 | 0.18 | 0.20 | 1.00 | 1.00 |
| sqlite-graph-memory-vector 0.3.0 | 0.88 | 0.92 | 0.33 | 0.45 | 0.26 | 1.00 | 0.80 |
| sqlite-graph-memory 0.3.0 (vector + graph) | 0.85 | 0.91 | 0.33 | 0.45 | 0.26 | 1.00 | 0.50 |
| tangleclaw-style (reference, v2) | 0.804 | 0.804 | 0.42 | 0.45 | 0.04 | 1.00 | 0.20 |
| bm25 (reference) | 0.77 | 0.79 | 0.42 | 0.36 | 0.04 | 1.00 | 0.00 |
| sqlite-fts5 (reference) | 0.76 | 0.76 | 0.42 | 0.00 | 0.04 | 1.00 | 0.00 |

Abstention by class: `absent_entity` bm25 0.80, tangleclaw-style 1.00, sqlite-fts5 0.00;
`absent_attribute` 0.00 for every lexical row (an entity that exists with an attribute never written
down is invisible to a presence check).

### The lexical trap (`tests/test_lexical_trap_lineage.py`, synthetic 6-note vault)

| case | bm25 | sqlite-fts5 | tangleclaw-style |
|---|---|---|---|
| "current deadline" question, trap note shouts 3x | top-1 superseded, answer 7 May 2026 (wrong) | same | top-1 replacement, answer 4 November 2027 (right), citation verbatim |
| "originally set" question (past cue) | right | right | right (lineage deliberately not applied) |
| lineage lines deleted from the trap note | n/a | n/a | falls back to the wrong answer: the frontmatter is the whole difference |
| two-step chain old -> newer -> current | n/a | n/a | ranks the middle decision first (one hop) but answers 4 November 2027 (right); strict xfail pins the wanted ranking |
| `superseded_by` target not in the vault | n/a | n/a | no crash, no promotion, wrong answer |
| `brain_ask.py`, entity-gated query, topk=1 | n/a | n/a | replacement admitted (Recall@12 1.0) behind the louder note (MRR 0.5); general wikilinks stay gated off |

Red-first: `LINEAGE_MUTANT=1 python -m pytest tests/test_lexical_trap_lineage.py` erases the lineage and
turns 9 of the 21 tests red.

### Ablation columns (`eval/run_ablation.py`)

| column | meaning |
|---|---|
| `gate_rate` | share of queries where the entity gate fired (query shape only) |
| `hop_applied_rate` | share of queries where `expand_1hop` admitted at least one new candidate or lifted one already in the pool (lifts are not counted under `--rerank`, which ignores them) |
| `rank_churn` | share of queries whose top-12 differs at all from the 0-hop baseline's |
| `parent_weight` | the run's `BRAIN_PARENT_WEIGHT` (default 0.5; 0 turns the lift off), the same in every row; no effect on 0-hop cells or under `--rerank` |

---

## 3. Q&A prep

- **"Isn't tangleclaw-style just BM25 plus a status flag?"** Plus one wikilink hop, yes. That is the
  finding: with zero models it edges past BM25 on recall (0.804 vs 0.768), takes 10/10 on replaced decisions
  and 10/10 on absent entities, and the dense baseline that beats it on recall (0.93) answers 82% of the
  questions it should have declined.
- **"Why is the reranker off?"** Measured on the 184-question home gold set: body nDCG@12 0.815 dense vs
  0.640 reranked; on DolphinBench's Riley slice R@5 0.61 vs 0.48. It still helps short title-style queries,
  so it stayed as `--rerank` / `SGM_RERANK=1`.
- **"Chains, retractions, same-day corrections?"** The ranking follows one hop today, pinned as a strict xfail. The
  event-log approach in `docs/memory-compare-2026-11.md` passes a retraction because it never stores an
  end date; bi-temporal demotion of superseded notes is behind a flag in the home pipeline, not in the
  package (title nDCG fell 0.012 when it was on).
- **"Lexical rows answer no paraphrase question, so lexical memory is useless?"** For meaning, yes; that is
  why dense retrieval finds the entry points and the hand-written links do the association. The lexical rows
  are the honest floor, not the recommendation.
- **"How do I know these numbers are real?"** Every result file carries per-question outputs, the vault
  and question hashes. The rerun you just watched allows no drift at all (`--tolerance 0`):
  `0/91 questions changed`. The `bench` workflow, enabled on the fork's `main`, recomputes every board number
  from those outputs, reruns `bm25` at tolerance 0, and reruns the other rows in `bench/ci_reproduced.txt`,
  `tangleclaw-style` included, at tolerance 0.02 on the averages. Even there, one changed question out of 91
  fails the run.
- **"Upstream GitHub is 404, is the project dead?"** PyPI 0.3.12 shipped on 2026-12-21. The fork has a
  file-level delta audit and a rebase map (`docs/v0312-upstream-delta-audit.md`); nothing in the
  retrieval pipeline functions changed between the audited fork commit (`b0b17e0`) and 0.3.12. The fork's
  own 1-hop change (PR #11) came after that audit.
- **"What did TangleClaw ship?"** Phase 1 of `#3700` is PR #4136, in review. Describe the design; do not
  claim production numbers for it.
- **"Does any of this use my real notes?"** No. The bench vault is a generated fictional lab with its
  generator in the repo; the trap vault is written into a temp folder by the test file.

## 4. If something breaks

| symptom | fix |
|---|---|
| `ModuleNotFoundError: test_lexical_trap_lineage` | you are not in the repo root; `cd` there, the snippet uses `Path.cwd()` |
| `python bench/run.py` cannot find the system | `python bench/run.py --list` shows adapters and names |
| pytest collects nothing | use `python -m pytest`, not a global `pytest` from another interpreter |
| the closer hangs or downloads | Wi-Fi is on or the cache is missing; skip to `docs/demo.gif` |
| terminal too narrow for the trap table | `export COLUMNS=120`, or read only the `top-1` and `answer:` fields aloud |
