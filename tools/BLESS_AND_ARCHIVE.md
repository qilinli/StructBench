# Bless and archive

*The steps that follow the maintainer's blessing of a run. Moved on
2026-12-27 from `tools/hpc/dug/README.md` §5, which the older decision
records cite; the cluster scripts beside it were removed with the cluster
account and remain in git history.*

When the maintainer blesses a run, the full mechanical checklist is this one
(ADR-0033 defines what blessing *is*; ADR-0037 adds the archive steps):

1. **Rewrite the grouped config** `configs/<benchmark>/<family>.toml` to
   match the blessed run's `config.toml` — seed included. The committed
   config at HEAD *is* the blessed recipe; the landing page's "Reproducing
   the baseline" section sends users to it, so any drift (a fleet-override
   winner, a different seed) breaks reproduction silently.
2. **Transcribe** the run's `metrics-*.json` split means into a
   `BaselineResult` in the benchmark's `RESULTS` registry (ADR-0033), with
   the run commit and date from its `config.json` / fleet `MANIFEST.tsv`.
3. **Regenerate the views**: `python tools/gen_benchmark_docs.py`.
4. **Assemble the bundle** in a `scratch/` staging folder (ADR-0037): the
   blessed run directory verbatim minus editor droppings (hidden dirs such
   as `.ipynb_checkpoints/`), plus `provenance/` holding the fleet ledger
   and selection record (MANIFEST/SUMMARY/REPORT, disambiguated names when
   several MANIFESTs apply):

   ```bash
   B=scratch/models-staging/<benchmark>/<family>-<run_commit>
   rsync -a --exclude='.*' runs/<blessed-run>/ "$B/"
   mkdir "$B/provenance"   # then cp the fleet MANIFEST/SUMMARY/REPORT in
   ```

5. **Checksum** from the bundle root:

   ```bash
   (cd "$B" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
      | xargs -0 sha256sum > SHA256SUMS)
   ```

6. **Sync to the OneDrive private master** — the `models/` mirror beside
   `canonical/` and `raw/` (adjust remote name/path to your rclone config):

   ```bash
   rclone copy scratch/models-staging/<benchmark> \
     onedrive:"<path-to>/data/StructBench/models/<benchmark>" --progress
   ```

7. **Point the registry at it**: set `checkpoint=` (archive-relative path,
   `models/<benchmark>/<family>-<commit>/<file>.pt`) and
   `checkpoint_sha256=` on the blessed entry, then regenerate the views
   again (the pointer renders with a private-archive marker until it is a
   public URL).

8. **At the next code release, publish** (ADR-0074 clause 8): stage the
   benchmark's blessed rows from the mirror (the registered checkpoint, its
   config, normalisation statistics and scored metrics, without logs,
   provenance or local paths; `--run-dir <bundle>=<dir>` when the private
   bundle is not assembled), run the generated script, then rewrite each `checkpoint=` to the URL in `pointers.json` and
   regenerate the views (the marker disappears):

   ```bash
   python tools/publish_checkpoints.py --benchmark <benchmark>      --models-root <path-to>/data/StructBench/models      --out scratch/hf-models --tag v0.4.0
   bash scratch/hf-models/<benchmark>/publish.sh   # the human's hf session
   ```
