Hard-tier online predictions — file note
========================================

The canonical full-run artefact is:

  online_predictions_full.csv
  (also: online_predictions_20260722T104701.csv)

`online_predictions.csv` in this folder may be a stale smoke-test file
(2,000 rows) left locked by another Windows process during finalisation.
Do not use it for analysis if its row count is not ~78,598.

Partial stream buffer (safe to delete after confirming full CSV):

  online_predictions.partial.csv
