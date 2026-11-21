# Results

| path | written by | contents |
|---|---|---|
| `reproduce/<sink>.jsonl`, `reproduce/<sink>/*.jsonl` | `reproduction/exhibits/<exhibit>.py` | one record set per exhibit, one JSON object per line, listed in [`reproduction/README.md`](../reproduction/README.md) |
| `reproduce/flows/`, `reproduce/flows.manifest.json` | the certificate sweeps and the scale exhibits | the certified flows the records name, and their digests |
| `reproduce/ue/`, `reproduce/paths/` | the consistency comparison | the deterministic equilibrium of each network and the path sets of path-based logit |
| `tables/generated_tables.tex` | `reproduction/tools/build_tables.py` | the table bodies and the numerical macros of the paper |
| `figures/` | `reproduction/tools/build_figures.py` | the seven figures of the paper |

Every record carries the gate revision, the resolved solver settings, the package version, the code it was
produced from and the platform. [`docs/result_schema.md`](../docs/result_schema.md) defines the fields.
`python reproduction/tools/validate_results.py --strict` checks the records before anything is read off
them.
