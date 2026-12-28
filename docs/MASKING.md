# Masking and hashes

Before release, three strings were replaced in the recorded files:

| Original | Placeholder |
|---|---|
| Windows user name | `USER` |
| Linux user name | `user` |
| Local network address of the Ollama server | `OLLAMA_HOST` |

No numbers, model outputs, settings or results were changed.

- `results/MASKED_FILES.csv` lists every masked file with its current path, original path, and SHA-256 before and after masking.
- `SHA256SUMS.txt` lists the SHA-256 of the released files. Check with `sha256sum -c SHA256SUMS.txt`.
- **Older hash records describe the original, unmasked files under their original names** and were left as they were:
  `PLAN_TIMESTAMP.txt`, `pools/SHA256SUMS`, `code_at_launch/SHA256SUMS`, `config_sha256` in the manifests, and hashes in
  logs and reports. For a masked file, compare such a record with `sha256_original` in `MASKED_FILES.csv`.
- The code in this repository was renamed and given relative paths, so its hashes differ from those in
  `PLAN_TIMESTAMP.txt`. The copies saved at launch are in the data archive, in `results/*/code_at_launch/`
  (Experiment 3, templates and sensitivity, second family and gate, clean reference), and the version committed before
  Experiment 2 is in `code_versions/`.
- `analysis/analyze_experiment1.py` checks each run's `config.yaml` against the hash in the manifest. For masked files it
  looks up the original hash in `MASKED_FILES.csv`, and only if the masked file itself is unchanged.
- `patches/memrl_local_changes.patch`: the local ALFWorld data path is shown as `/path/to/alfworld_data`.
