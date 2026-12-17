# AISHELL-4 layout experiment archive

Copied from `<REMOTE_PATH>` on the supplied GPU server.

- `aishell4/`: pooled and per-meeting summary, plus 20 meetings × 4 layouts × 3 run JSON/RTTM outputs (240 run pairs).
- `inputs/`: 20 reference RTTM files, 20 UEM files, and the frozen manifest with source paths and hashes. Original WAV files were not copied; they total about 1.4 GB and are not needed to inspect the saved scores, timings, RTTMs, or window-start metadata.
- `protocol/`: inference, aggregation, preparation scripts, results note, and run log.
- `meeting_metrics.csv`: tidy per-meeting DER/JER/MAE, median and per-run times, plus RTTM SHA-256 and bitwise consistency.

The copied manifest SHA-256 matches the run configuration (`cc2a90551964d7babe122ac1b4e370cc6461cbaefccf734ddb4456affed9d74a`). All expected 240 JSON/RTTM run pairs are present. The three RTTMs are byte-identical for all 80 meeting/layout combinations. Per-meeting three-run time ranges are 0.0162–1.0539 seconds.

This is a local verification archive, not an anonymous public repository. Check dataset redistribution terms before publishing any component.
