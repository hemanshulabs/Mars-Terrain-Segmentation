# Local data

Keep downloaded source files under `raw/`, any validated intermediate representation under `interim/`, and derived training-ready files under `processed/`. These directories are ignored by Git. Do not commit dataset archives, images, masks, or generated caches.

Before ingesting data, complete [the data card](../docs/data_card.md) from the official release and verify its license, labels, masks, and split semantics. Keep raw source data unchanged; make preprocessing repeatable from code/configuration.
