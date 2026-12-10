---
layout: post
title: "pydantic-settings Internals: How BaseSettings Merges env, .env and Secret Files Into Typed Config"
description: "A line-level tour of pydantic-settings 2.16.2: source precedence, env_prefix, the nested delimiter, dotenv filtering, secret files, and pydantic validation."
date: 2026-12-11
header-img: "img/post-bg.jpg"
permalink: /pydantic-settings/
featured-img: "ai-coding-frameworks/ai-coding-frameworks"
image: https://pyshine.com/assets/img/diagrams/pydantic-settings/pydantic-pydantic-settings-overview-architecture.svg
tags: [LLM, Python, Open Source]
categories: [Python Configuration]
keywords: pydantic-settings, BaseSettings, env_nested_delimiter, env_prefix, env_file, secrets_dir, settings_customise_sources, python configuration, pydantic validation
author: "PyShine"
---

Every Python service grows the same file. It starts as `DEBUG = os.environ["DEBUG"]`, then somebody notices that `DEBUG=False` is truthy, so the line grows a lower-casing trick. A port needs an integer, a host list needs splitting, a credential needs reading from a mounted file, and within a release the settings module is sixty lines of parsing nobody wants to review. The bug that follows is rarely the parsing. It is precedence: which value wins when the constructor, `export PORT=`, a `.env` file and a secret volume all disagree, and why the one in `.env` is silently ignored.

`pydantic-settings` answers that by making precedence explicit instead of emergent. The settings class is a real pydantic model, so fields keep validators, aliases and JSON schema, and the library's only job is to fill the model's input dictionary from an ordered list of sources before validation runs. Version 2.16.2 requires Python 3.11 or newer, depends on `pydantic>=2.7.0`, `python-dotenv>=1.2.2`, `typing-extensions` and `typing-inspection`, and ships as 22 modules totalling 7,248 lines under `pydantic_settings/`.

The layout is worth knowing before reading the picture. The command-line source is the giant — `sources/providers/cli.py` at 1,949 lines — while the pieces every instantiation touches are `main.py` at 1,151 lines, `sources/base.py` at 768, `sources/utils.py` at 575 and `sources/providers/env.py` at 548. This tour walks the resolution path those five files implement on `main`.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pydantic-settings/pydantic-pydantic-settings-overview-architecture.svg" alt="Architecture overview of pydantic-settings showing BaseSettings.__init__, _settings_init_sources, settings_customise_sources, the init env dotenv and secrets sources, env naming helpers and the merge step" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>pydantic-settings in one picture: the constructor builds a tuple of sources, each source returns a dict, and the merge step decides who wins before pydantic validates.</em></p>

Reading the overview from left to right: instantiation enters `BaseSettings.__init__`, which hands the underscore overrides to `_settings_init_sources`; that method constructs the four built-in sources, lets `settings_customise_sources` reorder them, appends the defaults source, and returns a tuple; `_settings_build_values` then calls each source in order and folds the results together. The anchors:

- [BaseSettings, L159](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/main.py#L159) — the public class, a `BaseModel` subclass whose `__init__` resolves every field before pydantic sees the values.
- [settings_customise_sources, L337](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/main.py#L337) — the documented hook; the shipped order, init kwargs then env vars then dotenv then secret files, is the one-line return at L358.
- [InitSettingsSource, L433](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/sources/base.py#L433) — highest priority; it normalizes constructor kwargs onto each field's preferred alias at L494 so later sources cannot see the raw spelling.
- [EnvSettingsSource, L55](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/sources/providers/env.py#L55) — snapshots `os.environ` once at L88 and answers each field from that snapshot through `_extract_field_info`.
- [_extract_field_info, L542](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/sources/base.py#L542) — turns one field into a list of `(field_key, env_name, is_complex)` triples, applying `env_prefix` to the variable, the alias, or both.
- [explode_env_vars, L414](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/sources/providers/env.py#L414) — the nested-key helper that turns `DB__HOST` style variables into `{"db": {"host": ...}}`.
- [DotEnvSettingsSource, L34](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/sources/providers/dotenv.py#L34) — subclasses the env source and swaps only file loading, so naming and nesting behave identically.
- [SecretsSettingsSource, L27](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/sources/providers/secrets.py#L27) — reads one file per setting, using the same resolved env name as the file name.
- [_settings_build_values, L527](https://github.com/pydantic/pydantic-settings/blob/main/pydantic_settings/main.py#L527) — the merge loop; each source's dict is folded beneath the accumulated state, so tuple order alone decides precedence.

<div style="overflow-x:auto;"><img src="/assets/img/diagrams/pydantic-settings/pydantic-pydantic-settings-architecture.svg" alt="Detailed architecture of pydantic-settings showing the constructor, source registry, built-in sources, JSON TOML YAML config file sources, secret stores, the CLI source, naming and decoding helpers and the merge utilities" style="min-width:900px;width:100%;max-width:1100px;" loading="lazy"></div>

<p><em>Detail view: one abstract source contract feeds env, dotenv, secret, file and cloud sources, all of them sharing the naming helpers and the same merge step.</em></p>

## One constructor, five sources

`BaseSettings.__init__` at L222 is mostly bookkeeping: 30 keyword-only arguments, every one prefixed with an underscore so it cannot collide with a user field, all funnelled into a single `_settings_init_sources` call at L259. Values inside that method are resolved by `_resolve_setting` in `sources/utils.py` at L63, which is three tokens of logic — the explicit argument wins, otherwise `model_config[key]`, otherwise a default. That one function is the reason `_env_prefix="APP_"` on the call beats `env_prefix` in `model_config`, and why passing `_env_file=None` differs from passing nothing at all: `ENV_FILE_SENTINEL` in `sources/types.py` at L45 is a sentinel `Path()`, so "not supplied" and "explicitly no file" stay distinguishable.

Two structural details matter more than they look. First, `config_keys |= set(SettingsConfigDict.__annotations__.keys())` at L156 injects the 50 settings keys into pydantic's own config-key set, which is what lets `class Settings(BaseSettings, env_prefix="APP_")` work as a class keyword rather than a field. Second, the same `InitState` dict is threaded through every built-in source, so a field with an unresolved forward reference warns once per resolution rather than once per source.

The ordering is a tuple, not a score. `settings_customise_sources` receives four ready-made sources and returns them in whatever order you like; `_settings_init_sources` then appends `DefaultSettingsSource` at L490 and prepends a `CliSettingsSource` at L517 when `cli_parse_args` is set, unless you already injected one. `_settings_build_values` does the rest: for each source it calls `_set_current_state` so the source can inspect what has already been collected, calls the source, stores its dict under the source class name for debug output, and merges with `deep_update(source_state, state)` at L548. Because the new source's state is the *first* argument, earlier sources win — no numeric weights anywhere in the code.

## Prefixes, aliases and the nested delimiter

Env naming is decided per field by `_extract_field_info`. With a validation alias it emits the alias path head; without one, or when `validate_by_name` is on, it emits the field name. `env_prefix_target` — a `Literal['variable', 'alias', 'all']` at `sources/types.py` L31 — decides which of those gets the prefix at L578 and L603, which is the difference between `APP_DB__HOST` (variable) and a prefixed alias that has to match a third-party library's variable name.

Nested keys are a second pass, not a separate source. `explode_env_vars` builds a list of candidate prefixes (`env_name + delimiter`), skips any variable that does not start with one, strips the prefix, and then splits the remainder with `self.maxsplit`, which is `(env_nested_max_split or 0) - 1` from L85. Each intermediate segment is resolved by `next_field` at L347: it walks unions, containers and model annotations until it finds the `FieldInfo` on the other side, and it carries a `_seen` tuple of annotations so a recursive alias stops the walk instead of looping. When the leaf field is complex, the value goes through `decode_complex_value`; when it is not, it is stored as a string and pydantic coerces it.

The two paths compose. `prepare_field_value` in the env source at L127 first decodes a JSON value found under the field's own name, then calls `deep_update(value, self.explode_env_vars(...))` at L170, so `DB='{"host": "a"}'` and `DB__PORT=5432` land in the same dict, with the exploded key winning. Case folding is handled separately: when `case_sensitive` is false, nested dict keys are matched against sub-model aliases by `_replace_field_names_case_insensitively` at L611, which recurses into sub-models so `SUB_sub_sUb` still finds `SUB_sub_SuB`.

## From an env string to a validated field

The string never reaches pydantic unexamined. `parse_env_vars` at `sources/utils.py` L81 lowercases keys unless case sensitivity is on, drops empty values when `env_ignore_empty` is set, and replaces the configured none-string with an `EnvNoneType` marker so `PORT=` and `PORT=null` can mean different things. Then `decode_complex_value` at L200 runs `json.loads`, but only when the field is complex and not marked `NoDecode`; a `Decimal` annotation switches the JSON parser to `_parse_json_float` at L220 so `1.10` keeps its trailing zero instead of becoming a float.

Strict mode gets its own repair pass. `_coerce_env_val_strict` at L496 validates the string against the annotation and falls back to JSON decoding, which is how `true` becomes a `StrictBool` without the caller writing a validator. Enum values are handled by `env_parse_enums`, which walks containers in `_convert_json_strings` at L214 and converts member names into members, refusing to half-convert a union branch.

Once every source has contributed, the merged dict is still not the final answer. `_settings_restore_init_kwarg_names` at L585 renames alias keys back to the names the caller actually used, matching each field against its alias list and the field name; `_strip_unset_defaults` at L725 then recursively removes nested values that merely reproduce a class default, using `_is_unchanged` at L754 where identity is tested before equality so that numpy arrays and other exotic `__eq__` implementations do not derail the comparison. Only then does `super().__init__` run, and validation errors carry the field path pydantic would have produced for a plain model.

## Config files that behave like constructor kwargs

JSON, TOML and YAML sources do not implement field lookup at all. Each one subclasses `InitSettingsSource` — `json.py` at L23, `toml.py` at L32, `yaml.py` at L36 — reads a file into a dict through `ConfigFileSourceMixin._read_files` at L245, and then inherits the alias-normalizing behaviour of the init source. That single design choice explains a lot of surprising behaviour: a JSON file and constructor kwargs occupy the same priority slot unless you reorder them yourself, and a config file can supply any value pydantic accepts, including nested objects, rather than only strings.

File discovery is shared. `_resolve_config_file` at `sources/utils.py` L94 expands `~`, accepts a FIFO when asked, and walks up to `env_file_depth` parent directories of the working directory. Empty files are tolerated: an empty JSON document reads as `{}` at `json.py` L51, matching what `tomllib` returns for an empty TOML file. `toml_table_header` and `yaml_config_section` walk into a subtree, and `pyproject.py` at L17 is just the TOML source with the header pinned to `pyproject_toml_table_header`.

Dotenv is the same story with a different reader. `DotEnvSettingsSource` overrides `_load_env_vars` and nothing else, so prefix, nesting and decoding are inherited; `__call__` at L120 adds file-only keys when `extra` allows them, and `dotenv_filtering` at `sources/types.py` L39 offers `only_existing` or `match_prefix` for services that want the file treated as a plain key-value store. Secret files go further: `SecretsSettingsSource.get_field_value` at L113 looks for a file named after the resolved env name in each directory in reverse order, resolves it strictly, refuses anything that escapes the secrets directory, and opens it component by component with `O_NOFOLLOW` at L193 so a swapped symlink cannot read outside the mount. `NestedSecretsSettingsSource` at L23 adds prefixes and nesting on top, with a 16 MiB and 10,000-entry budget defined at L19 and L20.

## Honest Limits

The environment is read once. `EnvSettingsSource` snapshots `os.environ` at construction, so a test that patches the environment after the settings class was instantiated sees stale values; build a new instance, or use `settings_clear_cache`, which exists because `settings_cached` memoizes an instance per class in a `WeakKeyDictionary`.

Merging is dict-merge, not provenance tracking. `deep_update` combines nested dicts, so a later source can add or overwrite a subkey but cannot delete one contributed by an earlier source; there is no "unset" marker, and an empty dict from an env variable does not clear a default object.

Equality decides what counts as set. Because `_strip_unset_defaults` drops values equal to the class default, a field explicitly set to its default value is indistinguishable from one never set in `model_fields_set`; partial-update defaults behave accordingly, and that is deliberate rather than accidental.

Case sensitivity is not portable. On Windows, `os.environ` is case-insensitive, so `_environ_is_case_insensitive` at `env.py` L46 forces the env source into case-insensitive matching instead of raising spurious "field required" errors — a `case_sensitive=True` setting simply cannot be honoured there, though `.env` files still can.

Finally, the ecosystem assumption is worth stating. This library fills a model; it does not own your configuration object graph. The agent stack in [pydantic-ai-source](/pydantic-ai-source/), the settings guide that ships with [FastAPI](/fastapi-source/), and the classic module-level settings of [Django](/django/) all sit one layer above it, each imposing its own conventions on top of the same field-level precedence rules described here.

<script type="application/ld+json">
{
  "@context": "https://schema.org",
  "@type": "TechArticle",
  "headline": "pydantic-settings Internals: How BaseSettings Merges env, .env and Secret Files Into Typed Config",
  "description": "A line-level tour of pydantic-settings 2.16.2: source precedence, env_prefix, the nested delimiter, dotenv filtering, secret files, and pydantic validation.",
  "image": "https://pyshine.com/assets/img/diagrams/pydantic-settings/pydantic-pydantic-settings-overview-architecture.svg",
  "datePublished": "2026-12-11",
  "dateModified": "2026-12-11",
  "author": {"@type": "Person", "name": "PyShine"},
  "publisher": {"@type": "Organization", "name": "PyShine", "logo": {"@type": "ImageObject", "url": "https://pyshine.com/assets/img/logo.png"}},
  "mainEntityOfPage": {"@type": "WebPage", "@id": "https://pyshine.com/pydantic-settings/"},
  "about": {"@type": "SoftwareSourceCode", "name": "pydantic-settings", "codeRepository": "https://github.com/pydantic/pydantic-settings", "programmingLanguage": "Python"}
}
</script>
