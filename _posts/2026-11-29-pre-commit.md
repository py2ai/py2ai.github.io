---
layout: post
title: "How pre-commit Works: A Source Tour of the Hook Store, the Stash, and the Run Loop"
description: "A guided source tour of pre-commit: the sqlite hook store, shallow clones, cfgv config schemas, the staged-files stash, and 21 language adapters."
date: 2026-11-29
header-img: "img/post-bg.jpg"
permalink: /pre-commit/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pre-commit/pre-commit-pre-commit-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Dev Tools]
keywords: pre-commit, git hooks, source code architecture, python tooling, linters, hook store, sqlite, code quality
author: "PyShine"
---

Every Python developer eventually meets the same two villains. First: you clone a repo, run `git commit`, and the terminal freezes for four minutes while it prints "Installing environment for https://github.com/psf/black" — with no idea where those gigabytes went or whether they will be reused. Second: months later your commit fails for a reason unrelated to your change — a hook repo moved its tag, a merge conflict sneaked past the gate, or your half-finished working tree got mangled by a formatter that "fixed" files you never staged.

The tool standing between you and these failures is `pre-commit`, and it is easy to assume it is a small YAML loader. It is not. The package ships dozens of modules under `pre_commit/`, a small operating system for git hooks: a sqlite-backed content store, a config schema engine, a working-tree stash mechanism, a filename classifier, and twenty-one per-language environment adapters. Reading it end to end answers questions the docs never touch: why mutable `rev:` values freeze after first install, and how unstaged changes survive a formatting hook.

This tour walks the real `pre-commit/pre-commit` tree at `main`, anchored by two diagrams: a compact overview of the moving parts, and a detail graph expanding the command layer, meta hooks, and execution engine.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pre-commit/pre-commit-pre-commit-overview-architecture.svg" alt="pre-commit overview architecture: CLI entry, config validation, store, hook assembly, run orchestration, language adapters" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Overview of pre-commit: <code>main.py</code> dispatches to the <code>run</code> command, which validates config through <code>clientlib</code>, assembles hooks via <code>repository</code> and the sqlite <code>Store</code>, then executes them through <code>lang_base</code> and <code>xargs</code>.</em></p>

Reading the overview from left to right: these are the anchors worth memorizing before you open the code.

- [`Store._shallow_clone`, L184](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/store.py#L184) — hook repos are fetched with `--depth=1` and `protocol.version=2`, then `checkout FETCH_HEAD`.
- [`CREATE TABLE repos`, L91](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/store.py#L91) — one sqlite row per `(repo, ref)` pair maps a hook source to its checkout path.
- [`HOOK_TYPES`, L26](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/clientlib.py#L26) — ten installable git hook stages, plus a `manual` stage that no installed hook invokes.
- [`WarnMutableRev`, L294](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/clientlib.py#L294) — a `rev:` that is neither dotted nor hex triggers a "mutable reference" warning at config load time.
- [`Classifier._types_for_file`, L78](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/commands/run.py#L78) — every filename is tagged once via `identify.tags_from_path` and memoized with `functools.cache`.
- [`FIXED_RANDOM_SEED`, L22](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/lang_base.py#L22) — file lists are shuffled with a hardcoded seed so xargs partitions are balanced yet deterministic.
- [`_get_platform_max_length`, L49](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/xargs.py#L49) — command-line budget comes from `SC_ARG_MAX` minus environment size on POSIX, `2**15 - 2048` on Windows.
- [`install_environment`, L224](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/languages/python.py#L224) — Python hooks install via `python -mpip install .` plus extras inside a per-hook virtualenv.
- [`CURRENT_HASH`, L30](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/commands/install_uninstall.py#L30) — installed hook scripts are recognized by an embedded MD5; foreign hooks move to `.legacy` instead of being deleted.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pre-commit/pre-commit-pre-commit-architecture.svg" alt="pre-commit detail architecture: commands, config schema, store plumbing, hook assembly, meta hooks, execution engine, language adapters" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: each command module, the cfgv schema layer, store and git plumbing, the three meta hooks, and how language adapters plug into the shared execution engine.</em></p>

## The Store: sqlite Under `~/.cache/pre-commit`

The heart of state management is a single class, `Store` in `pre_commit/store.py`. Its location is decided by `_get_default_directory` at line 25: `PRE_COMMIT_HOME` wins, otherwise `XDG_CACHE_HOME` or `~/.cache/pre-commit`. Inside sit a README, a `.lock` file, and one sqlite database, `db.db`. Two tables carry everything: `repos(repo, ref, path)` with a composite primary key, and `configs(path)` recording every config file the tool has seen — the latter feeds `pre-commit gc`, which deletes orphaned `repo...` directories no live config references.

Getting a hook repo on disk is `_new_repo` at line 132: check the table first, take an exclusive file lock (re-checking inside the lock for races), create a `tempfile.mkdtemp(prefix='repo')` directory, and hand it to a strategy function. For remote hooks that strategy is `clone` at line 195: `git.init_repo` builds the checkout with `--template=` so the user's own git templates cannot recurse into it, and `no_git_env` at `pre_commit/git.py` line 27 scrubs `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE` and friends — variables git exports while running a hook that would otherwise point the clone at the wrong repository.

The clone itself is deliberately cheap. `_shallow_clone` fetches exactly one ref with `--depth=1`, and only if that raises `CalledProcessError` does it fall back to `_complete_clone` — a full `fetch --tags` — at store.py line 206. The DB row is written only after checkout succeeds; `clean_path_on_failure` deletes half-built directories on crash, so a killed install never poisons the cache.

## clientlib.py: Every Key You Can Put in a Config File

Configuration validation lives in `pre_commit/clientlib.py`, built on `cfgv`, which reports errors with exact line numbers. `MANIFEST_HOOK_DICT` at line 230 defines what a hook author may declare in `.pre-commit-hooks.yaml`; `CONFIG_HOOK_DICT` reuses those keys but makes them optional, because the user's `.pre-commit-config.yaml` is merged *on top of* the manifest during hook assembly. Three special repo values branch in `CONFIG_REPO_DICT` (line 465): git URLs, `repo: local`, and `repo: meta` — which only accepts the three built-in meta hooks and forbids overriding `entry`.

Two details explain behavior developers hit in practice. `HOOK_TYPES` at line 26 enumerates the ten installable stages — `pre-commit`, `pre-push`, `commit-msg`, `post-merge`, and so on — while `STAGES` adds the eleventh pseudo-stage `manual`, declared but never wired to git. `WarnMutableRev` at line 294 inspects each `rev:`: if it has no dot and is not hex, you get a mutable-reference warning, because the store keys environments by `(repo, ref)` — a moving `rev: main` updates only when something rebuilds the cache. Version floors are checked too: `parse_version` at line 50 is a self-described "poor man's version comparison" against the running version.

## The Run Loop: Stash, Classify, Execute

`pre_commit/commands/run.py` is where everything meets, and its first move is defensive. The `run` function at line 338 computes `stash = not args.all_files and not args.files` (line 344) and refuses to proceed on unresolved merge conflicts or an unstaged, modified `.pre-commit-config.yaml` — a check that prevents the classic "old config got committed" trap.

The interesting part is the context manager entered at line 421: `staged_files_only` in `pre_commit/staged_files_only.py`. Its core (line 52) runs `git write-tree`, then `git diff-index --binary` against that tree; any unstaged diff is saved to a patch file literally named `patch{int(time.time())}-{os.getpid()}`, and the working tree is checked back to the index with `submodule.recurse=0` forced. Your half-edited files are now invisible — hooks run against exactly what will be committed — then the patch is reapplied in a `finally` block, with a rollback path if hook fixes conflict with the stash. A separate retry re-runs `git apply` with `core.autocrlf=false` for the Windows CRLF case.

Filename routing happens in `_all_filenames` (line 253): staged files for a normal commit, `git.get_changed_files(old, new)` for `pre-push` with refs, files parsed back out of `MERGE_MSG` plus a `write-tree` diff when you are mid-merge-conflict, and everything from `git ls-files --deduplicate` for `--all-files`. The `Classifier` class then filters that list per hook: regex `files:`/`exclude:` matching plus set algebra over `identify` tags for `types:`, `types_or:`, and `exclude_types:`. Each hook executes inside its environment context, and the diff is compared before and after: if a hook rewrote files, the run fails rather than silently committing the reformat. `SKIP=hook1,hook2` is honored via `_get_skips` at line 129, and the dotted progress columns are computed CJK-aware in `_len_cjk`.

## From `git fetch --depth=1` to a Healthy `py_env`: Build Facts

Environment construction is the part users actually wait on. For the default Python language, `ENVIRONMENT_DIR = 'py_env'` (languages/python.py line 23) and the concrete directory is `{prefix}/py_env-{version}` — one virtualenv per Python version per hook repo. Installation runs `sys.executable -mvirtualenv` (line 220), picks the interpreter with `norm_version` — match the running interpreter's `sys.version_info`, probe the Windows `py` launcher, or treat the value as a path — then installs the repo plus extras with `python -mpip install . *additional_dependencies` at line 224. The env patch applied for the duration of a run (line 55) sets `VIRTUAL_ENV`, unsets `PYTHONHOME`, prepends the venv's `bin`/`Scripts` directory to `PATH`, and pins `PIP_DISABLE_PIP_VERSION_CHECK=1`.

Once built, an environment is trusted but verified. `repository.py` writes an `.install_state_v1` JSON file recording the `additional_dependencies` set (atomically, via `os.replace`, at line 104) plus an empty `.install_state_v2` marker; `_hook_installed` at line 46 treats either marker plus a passing `health_check` as proof the env is good. That health check (python.py line 175) is a real integrity probe, not a stub: it reads `pyvenv.cfg`, confirms the virtualenv's interpreter still reports the version recorded at creation time, and cross-checks the `base-executable` entry — catching a system Python upgrade that silently broke every cached env. Rebuilds are skipped because `Hook.install_key` (hook.py line 40) — a `(prefix, language, language_version, additional_dependencies)` tuple — is deduplicated before install.

Two more build facts round out the picture. Cross-language fairness in `xargs.py`: `partition` at line 76 splits filenames into batches no larger than the platform command-length budget — `SC_ARG_MAX` minus 2048 and the measured environment size, clamped between `2**12` and `2**17` on POSIX, `2**15 - 2048` on Windows — with at least `max(4, ceil(n/target_concurrency))` arguments per batch and one `concurrent.futures` worker per batch. And the deterministic shuffle in `lang_base.run_xargs` (seeded with `1542676187`, lang_base.py line 22) exists so that parallel batches fill evenly across cores while reruns stay reproducible — a hook that crashes on file ordering fails the same way every time.

## One Protocol, Twenty-One Languages

`pre_commit/all_languages.py` line 27 registers the adapters: conda, coursier, dart, docker, docker_image, dotnet, fail, golang, haskell, julia, lua, node, perl, pygrep, python, r, ruby, rust, swift, unsupported, and unsupported_script. Every one implements the `Language` protocol defined at lang_base.py line 27 — `ENVIRONMENT_DIR`, `get_default_version`, `health_check`, `install_environment`, `in_env`, `run_hook` — and most alias shared behavior like `run_hook = lang_base.basic_run_hook`.

Adapters that install nothing are equally deliberate. `docker_image` and `pygrep` set `ENVIRONMENT_DIR = None`, and `repository._hook` rejects `language_version` or `additional_dependencies` for such languages outright, since there is no environment to configure. The node adapter reuses the system toolchain when possible: `get_default_version` (node.py line 27) returns `system` if both `node` and `npm` are found outside a shim directory and outside your home directory — lang_base's `exe_exists` deliberately distrusts anything under `shims/` so version managers do not leak into hook envs. Per-language environment variables are composed through the tiny `envcontext` DSL — `Var`, `UNSET`, patch tuples — seen in `get_env_patch` for node setting `NODE_VIRTUAL_ENV`, `NPM_CONFIG_PREFIX`, and `NODE_PATH`. The conda adapter builds environments like a [conda](/conda/) user from an `environment.yml` template, the golang adapter runs `go install` per dependency, and the [pip](/pip/) machinery above is simply the Python instance of this shared contract. Even interpreter resolution is protocol-driven: `norm_version` matching `python3.11` against the running [CPython](/cpython/) build keeps hooks pinned without requiring pyenv.

## Honest Limits

The design has real constraints worth knowing before you fight them. The store is keyed by `(repo, ref)`, so a mutable `rev` genuinely freezes at first install — `pre-commit autoupdate` is the supported fix. Shallow clones mean hooks that read git history at runtime can misbehave. The stash protects *unstaged* work but cannot stop hooks that mutate files outside the repository. Windows remains the most patched surface — launcher probing, `Scripts` vs `bin`, CRLF retry, cygwin detection — and the first virtualenv build still dominates cold-start latency. Each workaround traces to a specific issue number in the source, which is why this codebase repays reading.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "How pre-commit Works: A Source Tour of the Hook Store, the Stash, and the Run Loop",
  "description": "A guided source tour of pre-commit: the sqlite hook store, shallow clones, cfgv config schemas, the staged-files stash, and 21 language adapters.",
  "datePublished": "2026-11-29",
  "dateModified": "2026-11-29",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine"},
  "keywords": "pre-commit, git hooks, python, source code architecture, hook store, xargs",
  "mainEntityOfPage": "https://pyshine.com/pre-commit/"
}
</script>
