# Enrichment file build scripts

CTID's node scripts that generate `data/enrichment/attack_enrichment.json` by fetching ATT&CK
STIX bundles and flattening them into per-technique metadata (name, description, platforms,
tactics, campaigns, groups).

Rescued from `src/tie-web-interface/build_tools/` when the Vue app was removed. Kept because
**this is the regeneration path when we move to ATT&CK 19.1** — the checked-in enrichment file
is version 14.1.

| Script | Role |
|---|---|
| `update_enrichment_file.cjs` | Entry point — fetches, filters deprecated objects, writes the JSON |
| `download_attack.cjs` | Fetches and parses ATT&CK STIX bundles |
| `download_sources.cjs` | The STIX source URLs |

## Before running

Paths are still relative to the deleted Vue app root — `ENRICHMENT_FILE` points at
`./public/app.enrichment.json`. Repoint it at `data/enrichment/attack_enrichment.json` before
use, and check `download_sources.cjs` for the current ATT&CK version URLs.

Requires node. Not part of the Python package or test suite.
