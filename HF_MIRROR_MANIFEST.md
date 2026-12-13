# Hugging Face Space mirror

- Source: `EgeEken/PBC`, branch `main`
- Source commit: `a2e4b17cc627c9826242651363204b7cc9ffabfa`
- Destination: `EgeEken/PBC`, branch `hf-space`
- This branch is an orphan snapshot. The source commit and its previous Git history are not parents of this branch.
- `.gitattributes` and its Git LFS patterns are retained. The model weights and benchmark image assets remain in the source tree and use the same LFS pointers.
- Database schema and initialization code remain in the application modules.

## Exclusions

| Path | Reason |
| --- | --- |
| `pbc3_benchmark.db` | Live benchmark records are runtime data and are not source. |
| `pbc3_sweep.db` | Live tuning/registry records are runtime data and are not source. |
| Prior Hugging Face Git history (`.git`) | Omitted so the destination branch has independent orphan history. |

No other tracked source paths are excluded. No untracked HF runtime files are copied.
