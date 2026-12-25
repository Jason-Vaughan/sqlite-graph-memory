# origin/main @ `b0b17e0` vs PyPI `sqlite-graph-memory 0.3.12`: upstream delta audit

*Written 2026-12-25 by SGM-Lane-C under Charter SGM-02 (Car 3). Every claim below was checked
against bytes on disk; nothing was taken from memory of the upstream repo.*

## Why this file exists

`github.com/tonydzi/sqlite-graph-memory` answers 404 (repository and account unavailable since at
least 2026-12-25). The staging fork `Jason-Vaughan/sqlite-graph-memory` has `main` at
`b0b17e0` (2026-11-07, `pyproject` version `0.3.7` plus an `## Unreleased` changelog section).
PyPI kept publishing: `0.3.8` (2026-11-10), `0.3.9` (2026-11-14), `0.3.10` (2026-12-05),
`0.3.11` (2026-12-12), `0.3.12` (2026-12-21). This audit maps every file-level and
behaviour-level delta between the fork's `main` and the newest public artifact, so the fork can
rebase the moment GitHub unlocks, and so nothing built on the fork in the meantime assumes an
API that upstream has since changed.

## Inputs, and how to reproduce them

| input | identity | how it was obtained |
|---|---|---|
| fork `main` | `b0b17e0` | `git archive b0b17e0` |
| upstream tag `v0.3.8` | `7334927` (tag object present in this clone from a `git fetch upstream` made before the 404) | `git archive v0.3.8`; `git merge-base v0.3.8 origin/main` prints `b0b17e0`, so the tag is a pure fast-forward of `main` |
| PyPI sdist `0.3.12` | `sqlite_graph_memory-0.3.12.tar.gz`, 311 267 bytes, uploaded 2026-12-21T21:38:49Z, sha256 `5943033e4952859916258da6b71f5b56c31b4783790c85827c298cd7d2828365` | `https://files.pythonhosted.org/packages/e3/42/57827b93398c8907e3c99597da0f718a79d4c804e023b92dfdc83ab196dd/sqlite_graph_memory-0.3.12.tar.gz`, checksum verified against the PyPI JSON API before extraction |

```bash
# the whole audit is three trees and diff -rq
git archive --format=tar b0b17e0 | tar -x -C /tmp/main
git archive --format=tar v0.3.8  | tar -x -C /tmp/v038
curl -sL -o /tmp/sdist.tar.gz 'https://files.pythonhosted.org/packages/e3/42/57827b93398c8907e3c99597da0f718a79d4c804e023b92dfdc83ab196dd/sqlite_graph_memory-0.3.12.tar.gz'
shasum -a 256 /tmp/sdist.tar.gz          # 5943033e...8365
tar -xzf /tmp/sdist.tar.gz -C /tmp
diff -rq /tmp/v038 /tmp/sqlite_graph_memory-0.3.12 | grep -v '^Only in /tmp/v038'
```

The delta splits into two legs with very different evidence quality:

| leg | from | to | evidence | commits known |
|---|---|---|---|---|
| 1 | `b0b17e0` | `v0.3.8` | full git history, in this clone | 4, with SHAs |
| 2 | `v0.3.8` | `0.3.12` sdist | file contents only; the sdist ships no `.git` and omits every repo-only file | none; release boundaries come from the sdist's `CHANGELOG.md` |

## Leg 1: `b0b17e0` to `v0.3.8` (fast-forward, available offline today)

```
f05db27 2026-11-08 docs(paper): rewrite paper.md to the current JOSS section order, narrow claims after frontier proofread; JOSS-PREP: 6-month public history gate
b52b636 2026-11-08 feat(eval): add short heading query class to build_gold.py (#96)
2bd31f9 2026-11-09 docs: memory comparison write-up, November 2026 (#101)
7334927 2026-11-10 release: v0.3.8, six Unreleased entries shipped (five by @Jason-Vaughan) (#102)
```

Files touched: `CHANGELOG.md` (+6: the `## v0.3.8 - 2026-11-10` header and the #96 entry),
`docs/memory-compare-2026-11.md` (new, 83 lines), `eval/build_gold.py` (38 changed lines),
`paper/JOSS-PREP.md`, `paper/paper.md`, `pyproject.toml` (version `0.3.8`), `server.json`
(version and `--with 'sqlite-graph-memory[lite]==0.3.8'`), `src/sqlite_graph_memory/__init__.py`
(version), `tests/test_eval.py` (90 changed lines).

Two facts worth having in writing:

- **#96 is this fork's own branch.** `origin/feat/93-build-gold-heading-class` @ `47375d6`
  (SGM-Lane-C, 2026-11-04, rebased 2026-11-07) carries `eval/build_gold.py` and
  `tests/test_eval.py` byte-identical to both `v0.3.8` and the `0.3.12` sdist. Upstream merged it
  as-is on 2026-11-08. The fork never pulled that merge back, which is why the branch still reads
  "2 ahead" of `main`. It is archival, not pending.
- **The fork's test suite already fails on this leg.** `tests/test_changelog_released.py::
  test_released_sections_are_frozen` fails on `b0b17e0` with `v0.3.8: released section was removed`:
  the local tag `v0.3.8` exists, its `CHANGELOG.md` has a `## v0.3.8` section, and `main`'s does
  not. A fresh clone of the fork (no upstream tags) passes; this clone does not. Fast-forwarding
  `main` to `v0.3.8` is the fix, and it is possible offline: `git merge --ff-only v0.3.8`.

## Leg 2: `v0.3.8` to the `0.3.12` sdist (file contents only)

Release dates are PyPI upload times; attributions and issue numbers are quoted from the sdist's
`CHANGELOG.md`, because the issues themselves are offline with the repository.

### Packaging and metadata

| file | change | release |
|---|---|---|
| `pyproject.toml` | version `0.3.12`; description now says *"with a local file index and no database server to run"* (the index is `.npy` + pickle + JSON manifest, not SQLite); `lite` extra pins `tokenizers>=0.15,<1` with a comment that tokenizers 1.0 (2026-12-15) removed `enable_truncation` / `enable_padding`; `embeddings` Intel-Mac pin moves from `transformers<4.50` to `transformers<4.58`. `[project].authors` unchanged: Anton Dziatkovskii, Vardhman Gupta. | 0.3.12 (tokenizers), 0.3.12 (description), 0.3.10 or later (transformers) |
| `CITATION.cff` | adds `version: "0.3.12"`, `date-released: "2026-12-21"`, and two authors: Vardhman Gupta (ORCID 0009-0006-7261-9875, PicadoLabs) and Jason Vaughan (ORCID 0009-0005-0467-6475, Visual Works, LLC (TangleClaw)) | 0.3.10 (#139) |
| `src/sqlite_graph_memory/__init__.py` | `__version__ = "0.3.12"`; docstring says the index is `.npy` + pickle + manifest and that rerank is opt-in | 0.3.12 |
| `.gitignore` | `+ plugin/.venv/` | plugin 0.3.10 |
| `bench/requirements.txt` | `sentence-transformers==3.1.1` to `3.4.1`, `transformers==4.44.2` to `4.57.6` | not named in the changelog |
| `PKG-INFO` | `Metadata-Version: 2.5`, `Author: Anton Dziatkovskii, Vardhman Gupta`, `Requires-Dist` mirrors `pyproject` | build output |

**Co-author parity nit (do not "fix" silently).** `CITATION.cff` names three authors; `pyproject.toml`
and therefore `PKG-INFO` name two. Jason Vaughan is a cited co-author (and in `paper/paper.md`
per the 0.3.10 entry) but not a package author. Whether `[project].authors` should follow
`CITATION.cff` is an upstream decision to raise, not a rebase conflict to resolve.

**Stale URLs.** `FEEDBACK_URL`, `STAR_URL`, `doctor.FEEDBACK` and `[project.urls]` all point at
`github.com/tonydzi/...`, which 404s today. Upstream will presumably restore the account; the fork
should not rewrite these.

### `src/sqlite_graph_memory/` (behaviour)

| module | changed lines (diffstat) | what changed | release |
|---|---|---|---|
| `brain_ask.py` | +36 | `_links_in` split into `links_in_text(text)` and `read_for_links(path)` (reused by `vault_stats`); CLI: `--` ends option parsing and everything after it is literal query text, `-h`/`--help` prints the module docstring and exits, `--version` unchanged, an unknown `--option` prints `sgm-ask: unknown option: ...` and exits 2. **The retrieval pipeline functions (`retrieve_candidates`, `expand_1hop` with `only_superseded`, `rerank_candidates`, `looks_like_entity`, `_superseded_links_in`, `index_by_basename`) are byte-identical to `b0b17e0`.** | 0.3.11 (#141, closes #133) |
| `onnx_backend.py` | +13 | `prefetch(rerank=False)`: fetches the e5 model always, the reranker only when asked | 0.3.12 |
| `index_notes.py` | +120 | `FM_RX` accepts a closing fence as the last line without a trailing newline; `chunks_of` keeps sparse text once via `_windows`; `--version` and a real argparse `--help`; a missing notes directory exits 1 before `BRAIN_INDEX_DIR` is touched; zero chunks keeps an existing non-empty index and exits 1, never writes a `(0, 0)` array, and a legacy `(0, 0)` index is treated as missing; a note that raises `OSError` keeps its previous manifest record so its rows survive until the next run; the unchanged set is computed from paths that actually have rows (older manifests cached short notes without rows); `build_index` returns `skipped` and `kept_existing`; the ONNX prefetch passes `rerank=rerank_enabled(argv=[])`, so the reranker downloads only with `SGM_RERANK=1` | 0.3.10 (#134, closes #130), 0.3.11 (unreadable note; #141), 0.3.12 (prefetch) |
| `doctor.py` | +81 | `brain_ask` imported lazily so a broken NumPy prints `[FAIL]` instead of a traceback; a missing transitive dependency of `sentence-transformers` is `[FAIL]`, not a missing-extra `[warn]`; HF cache resolution `HF_HUB_CACHE` > `HF_HOME/hub` > `XDG_CACHE_HOME/huggingface/hub` > `~/.cache/huggingface/hub`, plus `SENTENCE_TRANSFORMERS_HOME`, without mixing in defaults; `check_index` validates the pickle (list), 0-byte files, `.npy` shape vs chunk count and zero rows; `-h`/`--help` | 0.3.9 (#110), 0.3.10 (#134), 0.3.11 (#141) |
| `ppr.py` | +34 | `_normalize_target` (delegates to `brain_ask`) and `_resolve_target`: `[[folder/note]]` and `[[note.md]]` become edges exactly as in the 1-hop lane | 0.3.9 (#108, picked up #103) |
| `vault_stats.py` | +156 | `scan()` reads each note once and returns pages, edges, resolved link-name count, concepts and unreadable notes; average degree counts resolved link *names* per page, not fan-out (`[[README]]` with 300 `README.md` files is one link); `fm_types()` parses `type:` as scalar, quoted, `[a, b]`, YAML block list, with `#` comments; unreadable notes are counted, named and make the run at least `warn`; a crash or bad flag exits 2, never 1; `OverflowError` guard on the stale cutoff | 0.3.9 to 0.3.11 (several entries) |
| `mcp_server.py`, `turnstate_hook.py`, `turnstate_show.py`, `schema.sql` | 0 | unchanged | |

### `tests/` (24 files at `v0.3.8`, 27 in the sdist)

New files: `test_cli_help.py` (149 lines, #133), `test_prefetch_reranker.py` (49 lines),
`test_joss_ready.py` (265 lines; imports `scripts/joss_ready.py`, which the sdist does **not** ship).

Extended: `test_bench.py` (+45: `test_benchmark_closes_tangleclaw_workspace`, parametrised over
setup/ask failures, #138 closes #125), `test_doctor.py` (+7 tests: zero-row, truncated, shape
mismatch, numpy-less import, transitive dependency, custom HF cache, XDG), `test_incremental_index.py`
(+9 tests for #130, skipped-note reporting, unreadable notes, short-note retry), `test_llms_txt.py`
(+`test_llms_txt_names_every_console_script`), `test_onnx_backend.py`
(+`test_installed_tokenizers_still_has_the_api_we_call`), `test_ppr.py`
(+`test_folder_qualified_and_md_targets_are_edges`), `test_vault_stats.py` (+12 tests).

Unchanged since `v0.3.8`: `test_brain_ask.py`, `test_eval.py`, `test_changelog_released.py`,
`test_feedback_link.py`, `test_index_notes.py`, `test_index_notes_dotfiles.py`,
`test_mcp_script_mode.py`, `test_mcp_server.py`, `test_optional_extra.py`, `test_rerank_default.py`,
`test_rerank_flag_eval.py`, `test_star_prompt.py`, `test_turnstate_hook.py`, `test_turnstate_show.py`,
`test_uvx_python_pin.py`, `test_version_consistent.py`, `test_version_flag.py`.

### Docs, examples, plugin shipped in the sdist

- `README.md` (251 changed lines in the diffstat against `b0b17e0`): a one-sentence first screen, five verbs, `docs/quick.gif`
  (rendered by the new `docs/quick.sh`), a "People who built this with us" list of fourteen
  contributors, the Awesome AI Agents badge (#127), a "For AI agents" install/verify/uninstall section
  with exact `uvx --python 3.12` commands for Claude Code, Codex, Cursor, Gemini CLI and VS Code,
  "SQLite holds the ledger, the index is `.npy`" wording throughout, the "Three commands" example
  now passes `--rerank` (without it both lists are identical for that question since 0.3.7), a
  pointer to the abstention write-up, and the `sqlite-vec` row reworded to *rejected*.
- `CHANGELOG.md`: sections `v0.3.8` to `v0.3.12` plus `Plugin 0.3.10 - 2026-11-16`; two
  `<!-- edited after release: ... -->` markers (the `bfs2021` account no longer exists, so the handle
  is plain text in `v0.3.6` and `v0.3.9`; the `v0.3.9` plugin paragraph was rewritten).
- `docs/quick.sh`, `docs/quick.gif` (0.3.11); `docs/memory-compare-2026-11.md` (already at `v0.3.8`).
- `examples/locked-mcp/{README.md, server.py, server.py.lock}`: the old plugin launcher, moved out of
  the directory package; `server.py` pins `sqlite-graph-memory[lite]==0.3.8` and
  `onnxruntime<=1.23.2` on Intel Macs.
- `plugin/README.md`: the instructions-only directory plugin (no server, no install), installable with
  `/plugin install sqlite-graph-memory --marketplace tonydzi/sqlite-graph-memory`.

## What the sdist cannot show (repo-only files; fetch from GitHub when it unlocks)

The sdist `include` list is `src`, `tests`, `eval`, `examples`, `docs`, `README.md`, `CHANGELOG.md`,
`LICENSE`, `CITATION.cff`, `requirements.txt` (observed extras: `bench/requirements.txt`,
`plugin/README.md`). Everything else on the fork's `main` is invisible here, and the changelog
says some of it changed:

| repo-only path | known or implied change since `v0.3.8` |
|---|---|
| `.github/workflows/*.yml` | 0.3.12: "CI now runs our tokenizer code from the installed wheel against the release pip resolves" |
| `bench/run.py` | 0.3.10 (#138): adapter teardown runs before the temp directory is removed; the sdist's `tests/test_bench.py` exercises it, so the fork's `bench/run.py` is behind |
| `scripts/joss_ready.py` | new (the sdist's `tests/test_joss_ready.py` imports it) |
| `paper/paper.md`, `paper/paper.bib` | 0.3.10 (#139): co-authors added |
| `llms.txt` | must now name every console script (new test) |
| `server.json` | version `0.3.12` and the `--with ... ==0.3.12` pin |
| `gemini-extension.json` | README says it exists and is pinned to `0.3.12` |
| `PRIVACY.md` | linked from `plugin/README.md`; not on the fork |
| `FOR-ROBOTS.md` | 0.3.9 (#112): ledger is telemetry, not a recall input |
| `scripts/credit_gate.py`, `bench/LEADERBOARD.md`, `bench/results/*` | unknown; no new leaderboard rows are named in the changelog after `mempalace` |

Consequence: **the sdist's own test suite does not run standalone.** `test_bench.py` (needs
`bench/`), `test_joss_ready.py` (`scripts/joss_ready.py`), `test_llms_txt.py` (`llms.txt`,
`bench/LEADERBOARD.md`), `test_uvx_python_pin.py` (`llms.txt`, `server.json`) and
`test_version_consistent.py` (`server.json`) import or read files that only a repository checkout has.

## Rebase map (run in this order the moment upstream answers)

1. `git fetch upstream --tags --prune`. Confirm `git rev-parse v0.3.8` is still `7334927` and that
   `v0.3.9` to `v0.3.12` exist. If `v0.3.8` moved, stop: the history was rewritten.
2. Prove the tag is the artifact: `git archive v0.3.12 | tar -x -C /tmp/tag && diff -rq /tmp/tag
   /tmp/sqlite_graph_memory-0.3.12 | grep -v 'Only in /tmp/tag'` should print only `PKG-INFO` and the
   sdist-only extras. Anything else means the release was built from an untagged commit.
3. Fast-forward the fork: `git checkout main && git merge --ff-only upstream/main`. It will succeed:
   the fork has never committed to `main` (`main` == `b0b17e0` == `merge-base`).
4. Rebase the fork's open branches onto the new `main`, least conflict-prone first. Expectations
   from this audit: branches that touch `brain_ask.py`'s pipeline functions should rebase cleanly
   (upstream changed only the module docstring, `_links_in` and `main()`); branches that touch
   `main()`'s flag parsing will conflict with the `--`/`--help`/unknown-option block; branches that
   touch `bench/adapters/*.py` must be re-run through `python bench/validate.py --reproduce <system>
   --tolerance 0` after the `bench/run.py` teardown change lands; `tests/test_eval.py` and
   `eval/build_gold.py` edits must be rebased over the heading-class change (#96), which is already in
   `main` after step 3.
5. `tests/test_changelog_released.py` compares every tagged section with the tag's own copy, so after
   step 1 the fork's `CHANGELOG.md` must carry `v0.3.9` to `v0.3.12` verbatim; step 3 provides that.
   Any fork entry goes under `## Unreleased`, never into a tagged section.
6. Local `[lite]` environments created before 0.3.12: `pip install "tokenizers<1"` (or `--with
   "tokenizers<1"` under `uvx`) until the upgrade.
7. Re-point TangleClaw's base-branch CI probe from `tonydzi/sqlite-graph-memory` to
   `Jason-Vaughan/sqlite-graph-memory` (today it reads "unknown" because the probe 404s).

## What this audit could not establish

- Commit SHAs and authorship for anything after `7334927`: the sdist has no history. Release
  attribution above is the changelog's word.
- Whether upstream `main` has moved past `v0.3.12` (unreleased work is invisible to PyPI).
- The exact contents of the repo-only files in the table above; only their existence or change is
  implied by the sdist's tests, README and changelog.
