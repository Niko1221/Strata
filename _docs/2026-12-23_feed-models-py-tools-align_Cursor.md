# Feed model table tests aligned with Hakua catalog

## Summary
`tools/test_setup_feed_models.py` expectations updated so `py-tools` shard failures from Hakua catalog extensions clear.

## Changes
- `test_without_a_list_the_table_is_the_same`: family order from `tables()`; `available` only from catalog metadata (Muse-Glimmer / NemoChonk), not feed.
- `OwnPathModel`: `OWN_PATH_FAMILIES` includes `ornith`.
- `MacTables`: restore global Metal `FAMILIES` without `deepcopy` on non-copyable Qwen entries.
- `TerminalRow`: `catalog.unavailable()` also lists Muse-Glimmer (always `available: false` until serving ships).

## Verification
```text
python -m pytest tools/test_setup_feed_models.py -q
37 passed in ~10s
```

## Commit
`d8f6d461f` on `main`