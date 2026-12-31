"""Shared repo modules — the contract, records, and config used across every stage.

Gathered here from things scattered at the top level. Only the entry
points remain at the top level (main.py orchestrator, run.py generation wrapper).

  provenance  artifact provenance recording/verification (stamp / stamp_child / check)
  timegrid    per-dataset time-grid detection and unit conversion
  hparams     fixed table of per-model hyperparameters

Import as before: put the repo root on sys.path, then use
`from core.provenance import stamp`.
"""
