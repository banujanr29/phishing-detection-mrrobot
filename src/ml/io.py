"""Persist ML experiment artefacts without training or evaluation.

Purpose
    Save metrics tables, JSON summaries, classification reports, and
    Matplotlib figures produced by Notebooks 06–09. This module never
    trains models, never computes metrics, and never builds plots.

Default layout (``reports/baselines/``)::

    metrics.csv
    metrics.json
    classification_reports/
    confusion_matrices/
    roc/
    pr/

All paths use ``pathlib.Path``. Missing directories are created automatically.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler

from src.ml.constants import (
    BASELINES_MODEL_DIR,
    BASELINES_REPORT_DIR,
    CATALOG_VERSION,
    DEVELOPMENT_MODE,
    DEVELOPMENT_SAMPLE_SIZE,
    EVALUATION_REPORT_DIR,
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    ML_PACKAGE_VERSION,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    TUNED_MODEL_DIR,
    TUNING_REPORT_DIR,
)
from src.ml.metrics import EvaluationResult
from src.ml.train_eval import ModelRunResult

logger = logging.getLogger(__name__)

_DEFAULT_FIGURE_DPI = 160
_DEFAULT_FIGURE_FORMAT = "png"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BUNDLE_FILENAME = "model_bundle.joblib"


class MlIOError(OSError):
    """Raised when an ML artefact cannot be written or read."""


@dataclass
class ModelBundle:
    """Complete inference artefact for FastAPI and Notebook 08+.

    Attributes:
        model_name: Human-readable model identifier.
        model: Fitted estimator (unscaled input expected when ``scaler``
            is ``None``; otherwise pass scaler-transformed features or use
            ``predict`` / ``predict_proba`` helpers).
        scaler: Fitted ``StandardScaler`` or ``None``.
        feature_columns: Ordered feature names required at inference.
        metadata: Provenance dictionary (timestamp, versions, seeds, …).
    """

    model_name: str
    model: BaseEstimator
    scaler: StandardScaler | None
    feature_columns: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def uses_scaling(self) -> bool:
        """Return ``True`` when a fitted scaler is present."""
        return self.scaler is not None

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Apply the fitted scaler when present; otherwise copy features."""
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.feature_columns if c not in X.columns]
            if missing:
                raise MlIOError(
                    f"Inference features missing required columns: {missing}"
                )
            values = X.loc[:, list(self.feature_columns)].to_numpy(
                dtype=float, copy=True
            )
        else:
            values = np.asarray(X, dtype=float)
            if values.ndim != 2 or values.shape[1] != len(self.feature_columns):
                raise MlIOError(
                    f"Expected feature width {len(self.feature_columns)}; "
                    f"got shape {values.shape}."
                )
            values = values.copy()

        if self.scaler is None:
            return values
        try:
            return self.scaler.transform(values)
        except Exception as exc:  # noqa: BLE001
            raise MlIOError(f"Scaler transform failed: {exc}") from exc

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Transform (if needed) and predict class labels."""
        return np.asarray(self.model.predict(self.transform(X))).ravel()

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Transform (if needed) and return class probabilities."""
        if not hasattr(self.model, "predict_proba"):
            raise MlIOError(
                f"Model '{self.model_name}' does not support predict_proba."
            )
        return np.asarray(self.model.predict_proba(self.transform(X)))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly metadata view (excludes the fitted estimator)."""
        return {
            "model_name": self.model_name,
            "uses_scaling": self.uses_scaling,
            "feature_columns": list(self.feature_columns),
            "metadata": dict(self.metadata),
        }


def ensure_directory(path: Path) -> Path:
    """Create a directory (and parents) if it does not exist.

    Args:
        path: Directory path.

    Returns:
        The same path for chaining.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def slugify_model_name(model_name: str) -> str:
    """Convert a model display name into a filesystem-safe token.

    Args:
        model_name: Human-readable model name.

    Returns:
        Sanitised name suitable for filenames.

    Raises:
        MlIOError: If ``model_name`` is empty after sanitisation.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise MlIOError("model_name must be a non-empty string.")
    slug = _SAFE_NAME_RE.sub("_", model_name.strip()).strip("._-")
    if not slug:
        raise MlIOError(f"model_name '{model_name}' is not a valid filename token.")
    return slug


def ensure_baselines_report_dirs(
    root: Path | None = None,
) -> dict[str, Path]:
    """Create the default baselines report directory tree.

    Args:
        root: Report root (defaults to ``reports/baselines``).

    Returns:
        Mapping of logical names to created directories/files parents::

            {
                "root": ...,
                "classification_reports": ...,
                "confusion_matrices": ...,
                "roc": ...,
                "pr": ...,
            }
    """
    base = Path(root) if root is not None else BASELINES_REPORT_DIR
    dirs = {
        "root": base,
        "classification_reports": base / "classification_reports",
        "confusion_matrices": base / "confusion_matrices",
        "roc": base / "roc",
        "pr": base / "pr",
    }
    for directory in dirs.values():
        ensure_directory(directory)
    return dirs


def _write_text(path: Path, text: str) -> Path:
    """Write UTF-8 text to ``path``, creating parents as needed."""
    ensure_directory(path.parent)
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise MlIOError(f"Failed to write text file: {path}") from exc
    return path


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    """Serialize ``payload`` as pretty-printed JSON."""
    try:
        text = json.dumps(payload, indent=indent, default=_json_default)
    except TypeError as exc:
        raise MlIOError(f"Payload is not JSON-serialisable for {path}: {exc}") from exc
    _write_text(path, text)
    logger.info("Wrote JSON → %s", path)
    return path


def _json_default(obj: Any) -> Any:
    """Best-effort JSON conversion for NumPy / Path objects."""
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def _rows_from_evaluation_results(
    results: Sequence[EvaluationResult],
    *,
    model_name: str = "model",
    split_name: str = "evaluation",
) -> list[dict[str, Any]]:
    """Flatten a list of ``EvaluationResult`` into CSV rows."""
    return [
        result.to_flat_dict(model_name=model_name, split_name=split_name)
        for result in results
    ]


def _rows_from_model_run_results(
    results: Sequence[ModelRunResult],
) -> list[dict[str, Any]]:
    """Flatten ``ModelRunResult`` objects into CSV rows."""
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.extend(result.metrics_rows())
    return rows


def results_to_dataframe(
    results: Sequence[EvaluationResult]
    | Sequence[ModelRunResult]
    | Sequence[Mapping[str, Any]]
    | pd.DataFrame,
    *,
    model_name: str = "model",
    split_name: str = "evaluation",
) -> pd.DataFrame:
    """Convert supported result containers into a flat metrics DataFrame.

    Args:
        results: ``EvaluationResult`` list, ``ModelRunResult`` list,
            mapping rows, or an existing ``DataFrame``.
        model_name: Default model label when flattening bare
            ``EvaluationResult`` objects.
        split_name: Default split label when flattening bare
            ``EvaluationResult`` objects.

    Returns:
        Flat metrics ``DataFrame``.

    Raises:
        MlIOError: If ``results`` is empty or has an unsupported type.
    """
    if isinstance(results, pd.DataFrame):
        if results.empty:
            raise MlIOError("Cannot save an empty metrics DataFrame.")
        return results.copy()

    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        raise MlIOError(
            "results must be a sequence of EvaluationResult, ModelRunResult, "
            "or dict rows (or a pandas DataFrame)."
        )
    if len(results) == 0:
        raise MlIOError("results sequence is empty.")

    first = results[0]
    if isinstance(first, EvaluationResult):
        if not all(isinstance(item, EvaluationResult) for item in results):
            raise MlIOError("Mixed types in EvaluationResult sequence.")
        rows = _rows_from_evaluation_results(
            results,  # type: ignore[arg-type]
            model_name=model_name,
            split_name=split_name,
        )
    elif isinstance(first, ModelRunResult):
        if not all(isinstance(item, ModelRunResult) for item in results):
            raise MlIOError("Mixed types in ModelRunResult sequence.")
        rows = _rows_from_model_run_results(results)  # type: ignore[arg-type]
    elif isinstance(first, Mapping):
        if not all(isinstance(item, Mapping) for item in results):
            raise MlIOError("Mixed types in dict-row sequence.")
        rows = [dict(item) for item in results]
    else:
        raise MlIOError(
            f"Unsupported results element type: {type(first).__name__}"
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise MlIOError("Flattened metrics DataFrame is empty.")
    return frame


def save_metrics_csv(
    results: Sequence[EvaluationResult]
    | Sequence[ModelRunResult]
    | Sequence[Mapping[str, Any]]
    | pd.DataFrame,
    path: Path | None = None,
    *,
    model_name: str = "model",
    split_name: str = "evaluation",
    index: bool = False,
) -> Path:
    """Save a flat metrics summary as ``metrics.csv``.

    Args:
        results: Evaluation / model-run results or a ready DataFrame.
        path: Destination CSV path (default ``reports/baselines/metrics.csv``).
        model_name: Fallback model label for bare ``EvaluationResult`` lists.
        split_name: Fallback split label for bare ``EvaluationResult`` lists.
        index: Whether to persist the DataFrame index.

    Returns:
        Written CSV path.
    """
    frame = results_to_dataframe(
        results, model_name=model_name, split_name=split_name
    )
    destination = Path(path) if path is not None else (BASELINES_REPORT_DIR / "metrics.csv")
    ensure_directory(destination.parent)
    try:
        frame.to_csv(destination, index=index)
    except OSError as exc:
        raise MlIOError(f"Failed to write metrics CSV: {destination}") from exc
    logger.info("Wrote metrics CSV → %s (%d rows)", destination, len(frame))
    return destination


def _serialize_metrics_payload(
    results: Sequence[EvaluationResult]
    | Sequence[ModelRunResult]
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]],
) -> Any:
    """Build a JSON-serialisable payload from supported result containers."""
    if isinstance(results, Mapping):
        return dict(results)

    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        raise MlIOError("Unsupported metrics JSON payload type.")

    if len(results) == 0:
        raise MlIOError("Cannot serialise an empty results sequence.")

    first = results[0]
    if isinstance(first, EvaluationResult):
        if not all(isinstance(item, EvaluationResult) for item in results):
            raise MlIOError("Mixed types in EvaluationResult sequence.")
        return [item.to_dict() for item in results]  # type: ignore[union-attr]

    if isinstance(first, ModelRunResult):
        if not all(isinstance(item, ModelRunResult) for item in results):
            raise MlIOError("Mixed types in ModelRunResult sequence.")
        return [item.to_summary_dict() for item in results]  # type: ignore[union-attr]

    if isinstance(first, Mapping):
        return [dict(item) for item in results]

    raise MlIOError(f"Unsupported metrics JSON element type: {type(first).__name__}")


def _framework_versions() -> dict[str, str]:
    """Collect easily available framework version strings."""
    versions: dict[str, str] = {"ml_package_version": ML_PACKAGE_VERSION}
    try:
        import sklearn

        versions["scikit_learn"] = sklearn.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import pandas as pd_mod

        versions["pandas"] = pd_mod.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        versions["numpy"] = np.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import xgboost

        versions["xgboost"] = xgboost.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import lightgbm

        versions["lightgbm"] = lightgbm.__version__
    except Exception:  # noqa: BLE001
        pass
    return versions


def build_experiment_provenance(
    results: Sequence[ModelRunResult] | None = None,
    *,
    development_mode: bool | None = None,
    training_sample_size: int | None = None,
    evaluate_splits: Sequence[str] | None = None,
    random_state: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build reproducible experiment provenance for metrics.json.

    When ``results`` contains ``ModelRunResult`` objects, provenance fields
    are inferred from the first run (and validated for consistency).
    """
    inferred_dev = development_mode
    inferred_n_train = training_sample_size
    inferred_splits = list(evaluate_splits) if evaluate_splits is not None else None
    inferred_seed = random_state

    if results:
        first = results[0]
        if not isinstance(first, ModelRunResult):
            raise MlIOError(
                "build_experiment_provenance expects ModelRunResult objects "
                "when results are provided."
            )
        if inferred_dev is None:
            inferred_dev = first.development_mode
        if inferred_n_train is None:
            inferred_n_train = first.n_train_samples
        if inferred_splits is None:
            inferred_splits = list(first.evaluate_splits)
        if inferred_seed is None:
            inferred_seed = first.random_state

        for run in results[1:]:
            if run.development_mode != first.development_mode:
                logger.warning(
                    "Inconsistent development_mode across runs (%s vs %s).",
                    first.development_mode,
                    run.development_mode,
                )
            if run.n_train_samples != first.n_train_samples:
                logger.warning(
                    "Inconsistent n_train_samples across runs (%s vs %s).",
                    first.n_train_samples,
                    run.n_train_samples,
                )

    provenance: dict[str, Any] = {
        "development_mode": (
            DEVELOPMENT_MODE if inferred_dev is None else bool(inferred_dev)
        ),
        "training_sample_size": inferred_n_train,
        "evaluate_splits": inferred_splits or ["validation"],
        "random_state": RANDOM_STATE if inferred_seed is None else inferred_seed,
        "development_sample_size_constant": DEVELOPMENT_SAMPLE_SIZE,
        "framework_versions": _framework_versions(),
    }
    if extra:
        provenance.update(dict(extra))
    return provenance


def save_metrics_json(
    results: Sequence[EvaluationResult]
    | Sequence[ModelRunResult]
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]],
    path: Path | None = None,
    *,
    indent: int = 2,
    include_timestamp: bool = True,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Save evaluation summaries as pretty-printed ``metrics.json``.

    ``EvaluationResult`` objects are serialised via ``to_dict()``.
    ``ModelRunResult`` objects use ``to_summary_dict()``.

    When saving ``ModelRunResult`` sequences, experiment provenance
    (``development_mode``, ``training_sample_size``, ``evaluate_splits``)
    is included automatically unless ``provenance`` is provided.

    Args:
        results: Results container or a ready mapping/list payload.
        path: Destination JSON path (default ``reports/baselines/metrics.json``).
        indent: JSON indentation level.
        include_timestamp: Wrap payload with ``created_at_utc`` metadata.
        provenance: Optional explicit provenance mapping.

    Returns:
        Written JSON path.
    """
    payload = _serialize_metrics_payload(results)

    resolved_provenance: dict[str, Any] | None
    if provenance is not None:
        resolved_provenance = dict(provenance)
    elif (
        isinstance(results, Sequence)
        and not isinstance(results, (str, bytes))
        and len(results) > 0
        and isinstance(results[0], ModelRunResult)
    ):
        resolved_provenance = build_experiment_provenance(
            results  # type: ignore[arg-type]
        )
    else:
        resolved_provenance = None

    if include_timestamp or resolved_provenance is not None:
        wrapped: dict[str, Any] = {"results": payload}
        if include_timestamp:
            wrapped["created_at_utc"] = utc_timestamp()
        if resolved_provenance is not None:
            wrapped["experiment"] = resolved_provenance
        payload = wrapped

    destination = (
        Path(path) if path is not None else (BASELINES_REPORT_DIR / "metrics.json")
    )
    return _write_json(destination, payload, indent=indent)


def save_classification_report(
    report: Mapping[str, Any] | str,
    path: Path,
    *,
    as_json: bool = True,
    indent: int = 2,
) -> Path:
    """Persist a single classification report dictionary or text block.

    Args:
        report: Nested sklearn report dict or pre-formatted text.
        path: Destination path.
        as_json: Write JSON when ``report`` is a mapping.
        indent: JSON indentation.

    Returns:
        Written path.
    """
    if as_json and isinstance(report, Mapping):
        return _write_json(Path(path), dict(report), indent=indent)
    if not isinstance(report, (Mapping, str)):
        raise MlIOError("classification report must be a mapping or string.")
    written = _write_text(Path(path), str(report))
    logger.info("Wrote classification report → %s", written)
    return written


def save_classification_reports(
    results: Sequence[ModelRunResult]
    | Mapping[str, Mapping[str, Any] | EvaluationResult],
    directory: Path | None = None,
    *,
    split_name: str = "validation",
    indent: int = 2,
) -> list[Path]:
    """Save one classification-report JSON file per model.

    Filenames follow ``<ModelName>_classification_report.json``.

    Args:
        results: ``ModelRunResult`` list, or mapping of
            ``model_name → report/EvaluationResult``.
        directory: Output directory (default
            ``reports/baselines/classification_reports``).
        split_name: Which split's report to export from ``ModelRunResult``.
        indent: JSON indentation.

    Returns:
        List of written file paths.

    Raises:
        MlIOError: If inputs are empty or a required report is missing.
    """
    if directory is not None:
        out_dir = ensure_directory(Path(directory))
    else:
        out_dir = ensure_baselines_report_dirs()["classification_reports"]

    reports: dict[str, Mapping[str, Any]] = {}
    if isinstance(results, Mapping):
        if not results:
            raise MlIOError("classification report mapping is empty.")
        for name, value in results.items():
            if isinstance(value, EvaluationResult):
                reports[name] = value.classification_report
            elif isinstance(value, Mapping):
                reports[name] = value
            else:
                raise MlIOError(
                    f"Unsupported report type for '{name}': {type(value).__name__}"
                )
    else:
        if not results:
            raise MlIOError("ModelRunResult sequence is empty.")
        for run in results:
            if not isinstance(run, ModelRunResult):
                raise MlIOError("Expected a sequence of ModelRunResult.")
            if split_name not in run.metrics:
                raise MlIOError(
                    f"Model '{run.model_name}' has no metrics for split "
                    f"'{split_name}'."
                )
            reports[run.model_name] = run.metrics[split_name].classification_report

    written_paths: list[Path] = []
    for model_name, report in reports.items():
        filename = f"{slugify_model_name(model_name)}_classification_report.json"
        path = out_dir / filename
        written_paths.append(
            save_classification_report(report, path, as_json=True, indent=indent)
        )
    return written_paths


def save_figure(
    fig: Figure,
    path: Path,
    *,
    dpi: int = _DEFAULT_FIGURE_DPI,
    image_format: str | None = None,
    bbox_inches: str = "tight",
    close: bool = True,
) -> Path:
    """Save a Matplotlib figure and optionally close it.

    Args:
        fig: Matplotlib figure object.
        path: Destination image path. Extension may define the format.
        dpi: Output resolution.
        image_format: Explicit format (default derived from suffix or PNG).
        bbox_inches: Bounding-box mode for ``savefig``.
        close: Close the figure after saving to free memory.

    Returns:
        Written path.

    Raises:
        MlIOError: If ``fig`` is invalid or writing fails.
    """
    if not isinstance(fig, Figure):
        raise MlIOError(f"fig must be a matplotlib Figure, got {type(fig).__name__}")
    if dpi <= 0:
        raise MlIOError(f"dpi must be positive; got {dpi}")

    destination = Path(path)
    fmt = image_format or destination.suffix.lstrip(".") or _DEFAULT_FIGURE_FORMAT
    if not destination.suffix:
        destination = destination.with_suffix(f".{fmt}")

    ensure_directory(destination.parent)
    try:
        fig.savefig(destination, dpi=dpi, format=fmt, bbox_inches=bbox_inches)
    except OSError as exc:
        raise MlIOError(f"Failed to write figure: {destination}") from exc
    finally:
        if close:
            plt.close(fig)

    logger.info("Wrote figure → %s", destination)
    return destination


def save_figures(
    figures: Mapping[str, Figure] | Sequence[tuple[str, Figure]],
    directory: Path,
    *,
    dpi: int = _DEFAULT_FIGURE_DPI,
    image_format: str = _DEFAULT_FIGURE_FORMAT,
    prefix: str = "",
) -> list[Path]:
    """Save multiple figures into a directory.

    Args:
        figures: Mapping of ``stem → Figure`` or sequence of
            ``(stem, Figure)`` pairs.
        directory: Output directory.
        dpi: Output resolution.
        image_format: Image format (default PNG).
        prefix: Optional filename prefix.

    Returns:
        List of written paths.
    """
    if isinstance(figures, Mapping):
        items: list[tuple[str, Figure]] = list(figures.items())
    else:
        items = list(figures)

    if not items:
        raise MlIOError("figures collection is empty.")

    out_dir = ensure_directory(Path(directory))
    written: list[Path] = []
    for stem, fig in items:
        if not stem or not isinstance(stem, str):
            raise MlIOError("Each figure requires a non-empty string stem.")
        filename = f"{prefix}{slugify_model_name(stem)}.{image_format}"
        written.append(
            save_figure(
                fig,
                out_dir / filename,
                dpi=dpi,
                image_format=image_format,
            )
        )
    return written


def save_baseline_figures(
    *,
    roc_figures: Mapping[str, Figure] | None = None,
    pr_figures: Mapping[str, Figure] | None = None,
    confusion_figures: Mapping[str, Figure] | None = None,
    root: Path | None = None,
    dpi: int = _DEFAULT_FIGURE_DPI,
    image_format: str = _DEFAULT_FIGURE_FORMAT,
) -> dict[str, list[Path]]:
    """Save ROC / PR / confusion figures into the default baselines layout.

    Args:
        roc_figures: ``model_name → ROC Figure``.
        pr_figures: ``model_name → PR Figure``.
        confusion_figures: ``model_name → confusion-matrix Figure``.
        root: Report root (default ``reports/baselines``).
        dpi: Output resolution.
        image_format: Image format.

    Returns:
        Mapping of category → written paths.
    """
    dirs = ensure_baselines_report_dirs(root)
    written: dict[str, list[Path]] = {
        "roc": [],
        "pr": [],
        "confusion_matrices": [],
    }
    if roc_figures:
        written["roc"] = save_figures(
            roc_figures, dirs["roc"], dpi=dpi, image_format=image_format
        )
    if pr_figures:
        written["pr"] = save_figures(
            pr_figures, dirs["pr"], dpi=dpi, image_format=image_format
        )
    if confusion_figures:
        written["confusion_matrices"] = save_figures(
            confusion_figures,
            dirs["confusion_matrices"],
            dpi=dpi,
            image_format=image_format,
        )
    return written


def save_baseline_experiment(
    results: Sequence[ModelRunResult],
    *,
    root: Path | None = None,
    split_name: str = "validation",
    roc_figures: Mapping[str, Figure] | None = None,
    pr_figures: Mapping[str, Figure] | None = None,
    confusion_figures: Mapping[str, Figure] | None = None,
    dpi: int = _DEFAULT_FIGURE_DPI,
) -> dict[str, Any]:
    """Compose all baseline artefact writers for Notebook 06.

    Saves ``metrics.csv``, ``metrics.json``, classification reports, and
    any provided figures under the standard baselines directory tree.

    Args:
        results: Completed ``ModelRunResult`` list.
        root: Report root (default ``reports/baselines``).
        split_name: Split used for per-model classification reports.
        roc_figures: Optional ROC figures keyed by model name.
        pr_figures: Optional PR figures keyed by model name.
        confusion_figures: Optional confusion-matrix figures.
        dpi: Figure DPI.

    Returns:
        Dictionary of written artefact paths.
    """
    if not results:
        raise MlIOError("Cannot save baseline experiment with empty results.")

    dirs = ensure_baselines_report_dirs(root)
    base = dirs["root"]

    metrics_csv = save_metrics_csv(results, path=base / "metrics.csv")
    metrics_json = save_metrics_json(results, path=base / "metrics.json")
    report_paths = save_classification_reports(
        results,
        directory=dirs["classification_reports"],
        split_name=split_name,
    )
    figure_paths = save_baseline_figures(
        roc_figures=roc_figures,
        pr_figures=pr_figures,
        confusion_figures=confusion_figures,
        root=base,
        dpi=dpi,
    )

    manifest = {
        "metrics_csv": metrics_csv,
        "metrics_json": metrics_json,
        "classification_reports": report_paths,
        "figures": figure_paths,
        "root": base,
    }
    logger.info("Saved baseline experiment artefacts under %s", base)
    return manifest


def ensure_tuning_report_dirs(root: Path | None = None) -> dict[str, Path]:
    """Create the standard Notebook 07 tuning report directory tree."""
    base = Path(root) if root is not None else TUNING_REPORT_DIR
    dirs = {
        "root": base,
        "classification_reports": base / "classification_reports",
    }
    for path in dirs.values():
        ensure_directory(path)
    return dirs


def save_tuning_experiment(
    results: Sequence[Any],
    *,
    comparison_table: pd.DataFrame | None = None,
    champion_name: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Persist Notebook 07 tuning artefacts under ``reports/tuning/``.

    Args:
        results: Sequence of ``TuningResult`` objects.
        comparison_table: Optional baseline-vs-tuned DataFrame.
        champion_name: Selected model display name.
        root: Report root (default ``reports/tuning``).

    Returns:
        Manifest of written paths.
    """
    # Local import avoids a hard cycle at module import time.
    from src.ml.tuning import TuningResult, tuning_results_to_frame

    if not results:
        raise MlIOError("Cannot save tuning experiment with empty results.")
    for result in results:
        if not isinstance(result, TuningResult):
            raise MlIOError("save_tuning_experiment expects TuningResult objects.")

    dirs = ensure_tuning_report_dirs(root)
    base = dirs["root"]

    metrics_frame = tuning_results_to_frame(results)
    # Drop nested dict column from CSV; keep params in JSON instead.
    csv_frame = metrics_frame.drop(columns=["best_params"], errors="ignore")
    metrics_csv = base / "metrics.csv"
    try:
        csv_frame.to_csv(metrics_csv, index=False)
    except OSError as exc:
        raise MlIOError(f"Failed to write tuning metrics CSV: {metrics_csv}") from exc

    payload = {
        "experiment": {
            "created_at_utc": utc_timestamp(),
            "notebook": "07_hyperparameter_tuning",
            "champion": champion_name,
            "random_state": RANDOM_STATE,
            "ml_package_version": ML_PACKAGE_VERSION,
            "framework_versions": _framework_versions(),
            "evaluate_splits": ["validation"],
            "test_used": False,
        },
        "results": [result.to_summary_dict() for result in results],
    }
    metrics_json = _write_json(base / "metrics.json", payload)

    best_params_payload = {
        result.model_name: result.best_params for result in results
    }
    best_params_json = _write_json(base / "best_params.json", best_params_payload)

    comparison_path = None
    if comparison_table is not None:
        comparison_path = base / "baseline_vs_tuned.csv"
        try:
            comparison_table.to_csv(comparison_path, index=False)
        except OSError as exc:
            raise MlIOError(
                f"Failed to write baseline-vs-tuned CSV: {comparison_path}"
            ) from exc

    report_paths: list[Path] = []
    for result in results:
        val = result.run_result.metrics.get("validation")
        if val is None:
            continue
        report_path = (
            dirs["classification_reports"]
            / f"{slugify_model_name(result.model_name)}_classification_report.json"
        )
        _write_json(
            report_path,
            {
                "model": result.model_name,
                "split": "validation",
                "classification_report": val.classification_report,
                "confusion_matrix": val.confusion_matrix.tolist()
                if hasattr(val.confusion_matrix, "tolist")
                else val.confusion_matrix,
            },
        )
        report_paths.append(report_path)

    manifest = {
        "metrics_csv": metrics_csv,
        "metrics_json": metrics_json,
        "best_params_json": best_params_json,
        "baseline_vs_tuned_csv": comparison_path,
        "classification_reports": report_paths,
        "root": base,
        "champion": champion_name,
    }
    logger.info("Saved tuning experiment artefacts under %s", base)
    return manifest


def ensure_evaluation_report_dirs(root: Path | None = None) -> dict[str, Path]:
    """Create the standard Notebook 08 evaluation report directory tree."""
    base = Path(root) if root is not None else EVALUATION_REPORT_DIR
    dirs = {
        "root": base,
        "figures": base / "figures",
    }
    for path in dirs.values():
        ensure_directory(path)
    return dirs


def save_evaluation_experiment(
    *,
    metrics_row: Mapping[str, Any],
    metrics_payload: Mapping[str, Any],
    prediction_table: pd.DataFrame,
    error_table: pd.DataFrame,
    figures: Mapping[str, Figure] | None = None,
    shap_importance: pd.DataFrame | None = None,
    evaluation_report_md: str | None = None,
    root: Path | None = None,
    dpi: int = _DEFAULT_FIGURE_DPI,
) -> dict[str, Any]:
    """Persist Notebook 08 evaluation artefacts under ``reports/evaluation/``.

    Expected figure keys include ``confusion_matrix``, ``roc_curve``,
    ``pr_curve``, ``shap_summary``, ``shap_bar``, and optional waterfalls.
    """
    dirs = ensure_evaluation_report_dirs(root)
    base = dirs["root"]
    figures_dir = dirs["figures"]

    metrics_csv = base / "evaluation_metrics.csv"
    try:
        pd.DataFrame([dict(metrics_row)]).to_csv(metrics_csv, index=False)
    except OSError as exc:
        raise MlIOError(f"Failed to write evaluation metrics CSV: {metrics_csv}") from exc

    metrics_json = _write_json(base / "evaluation_metrics.json", dict(metrics_payload))

    sample_predictions = base / "sample_predictions.csv"
    try:
        prediction_table.to_csv(sample_predictions, index=False)
    except OSError as exc:
        raise MlIOError(f"Failed to write sample predictions: {sample_predictions}") from exc

    error_analysis = base / "error_analysis.csv"
    try:
        error_table.to_csv(error_analysis, index=False)
    except OSError as exc:
        raise MlIOError(f"Failed to write error analysis: {error_analysis}") from exc

    shap_importance_path = None
    if shap_importance is not None:
        shap_importance_path = base / "shap_feature_importance.csv"
        try:
            shap_importance.to_csv(shap_importance_path, index=False)
        except OSError as exc:
            raise MlIOError(
                f"Failed to write SHAP importance: {shap_importance_path}"
            ) from exc

    figure_paths: dict[str, Path] = {}
    if figures:
        # Canonical filenames requested by Notebook 08.
        name_map = {
            "confusion_matrix": "confusion_matrix.png",
            "roc_curve": "roc_curve.png",
            "pr_curve": "pr_curve.png",
            "shap_summary": "shap_summary.png",
            "shap_bar": "shap_bar.png",
            "shap_waterfall_phishing": "shap_waterfall_phishing.png",
            "shap_waterfall_legitimate": "shap_waterfall_legitimate.png",
        }
        for key, fig in figures.items():
            filename = name_map.get(key, f"{slugify_model_name(key)}.png")
            # Keep dependence plots under figures/ as well.
            if key.startswith("shap_dependence_"):
                filename = f"{slugify_model_name(key)}.png"
            # Preferred layout: top-level for primary plots, figures/ for extras.
            if key in {
                "confusion_matrix",
                "roc_curve",
                "pr_curve",
                "shap_summary",
                "shap_bar",
            }:
                dest = base / filename
            else:
                dest = figures_dir / filename
            figure_paths[key] = save_figure(fig, dest, dpi=dpi, close=True)

    report_path = None
    if evaluation_report_md is not None:
        report_path = base / "evaluation_report.md"
        _write_text(report_path, evaluation_report_md)

    manifest = {
        "root": base,
        "evaluation_metrics_csv": metrics_csv,
        "evaluation_metrics_json": metrics_json,
        "sample_predictions_csv": sample_predictions,
        "error_analysis_csv": error_analysis,
        "shap_feature_importance_csv": shap_importance_path,
        "evaluation_report_md": report_path,
        "figures": figure_paths,
    }
    logger.info("Saved evaluation experiment artefacts under %s", base)
    return manifest


def save_model(
    estimator: BaseEstimator,
    path: Path | None = None,
    *,
    model_name: str = "model",
    compress: int = 3,
) -> Path:
    """Serialise a fitted estimator with joblib (legacy single-object API).

    Prefer ``save_model_bundle`` for FastAPI inference so the scaler and
    feature schema are persisted with the estimator.

    Args:
        estimator: Fitted model.
        path: Destination path (default under ``models/baselines/``).
        model_name: Used when ``path`` is omitted.
        compress: joblib compression level.

    Returns:
        Written path.
    """
    if not isinstance(estimator, BaseEstimator):
        raise MlIOError(
            f"estimator must be a scikit-learn estimator, got {type(estimator).__name__}"
        )
    destination = (
        Path(path)
        if path is not None
        else (BASELINES_MODEL_DIR / f"{slugify_model_name(model_name)}.joblib")
    )
    ensure_directory(destination.parent)
    try:
        joblib.dump(estimator, destination, compress=compress)
    except OSError as exc:
        raise MlIOError(f"Failed to write model: {destination}") from exc
    logger.info("Wrote model → %s", destination)
    return destination


def save_model_bundle(
    result: ModelRunResult | ModelBundle,
    path: Path | None = None,
    *,
    compress: int = 3,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a complete inference bundle (model + scaler + schema).

    Args:
        result: ``ModelRunResult`` from ``run_model`` or an existing bundle.
        path: Destination ``.joblib`` path. Defaults to
            ``models/baselines/<ModelName>/model_bundle.joblib``.
        compress: joblib compression level.
        extra_metadata: Optional metadata merged into the bundle.

    Returns:
        Written bundle path.
    """
    if isinstance(result, ModelRunResult):
        metadata = {
            "created_at_utc": utc_timestamp(),
            "random_state": result.random_state,
            "development_mode": result.development_mode,
            "training_sample_size": result.n_train_samples,
            "evaluate_splits": list(result.evaluate_splits),
            "uses_scaling": result.uses_scaling,
            "training_time": result.training_time,
            "framework_versions": _framework_versions(),
            "ml_package_version": ML_PACKAGE_VERSION,
            "catalog_version": CATALOG_VERSION,
            "feature_matrix_version": FEATURE_MATRIX_VERSION,
            "feature_engineering_contract": FEATURE_ENGINEERING_CONTRACT,
        }
        if extra_metadata:
            metadata.update(dict(extra_metadata))
        bundle = ModelBundle(
            model_name=result.model_name,
            model=result.trained_model,
            scaler=result.scaler,
            feature_columns=tuple(result.feature_columns)
            if result.feature_columns
            else tuple(MODEL_FEATURE_COLUMNS),
            metadata=metadata,
        )
    elif isinstance(result, ModelBundle):
        bundle = result
        if extra_metadata:
            bundle.metadata.update(dict(extra_metadata))
    else:
        raise MlIOError(
            "save_model_bundle expects ModelRunResult or ModelBundle."
        )

    destination = (
        Path(path)
        if path is not None
        else (
            BASELINES_MODEL_DIR
            / slugify_model_name(bundle.model_name)
            / _BUNDLE_FILENAME
        )
    )
    ensure_directory(destination.parent)

    payload = {
        "format_version": 1,
        "model_name": bundle.model_name,
        "model": bundle.model,
        "scaler": bundle.scaler,
        "feature_columns": list(bundle.feature_columns),
        "metadata": dict(bundle.metadata),
    }
    try:
        joblib.dump(payload, destination, compress=compress)
    except OSError as exc:
        raise MlIOError(f"Failed to write model bundle: {destination}") from exc

    # Sidecar JSON for humans / FastAPI discovery (no estimator bytes).
    sidecar = destination.with_suffix(".json")
    _write_json(sidecar, bundle.to_dict())
    logger.info("Wrote model bundle → %s", destination)
    return destination


def load_model_bundle(path: Path) -> ModelBundle:
    """Load a complete inference bundle saved by ``save_model_bundle``.

    Args:
        path: Path to the ``.joblib`` bundle file.

    Returns:
        ``ModelBundle`` ready for FastAPI ``predict`` / ``predict_proba``.

    Raises:
        FileNotFoundError: If the path does not exist.
        MlIOError: If the payload is malformed.
    """
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
    try:
        payload = joblib.load(bundle_path)
    except Exception as exc:  # noqa: BLE001
        raise MlIOError(f"Failed to load model bundle: {bundle_path}") from exc

    if not isinstance(payload, Mapping):
        raise MlIOError("Model bundle payload must be a mapping.")

    required = ("model_name", "model", "feature_columns")
    missing = [key for key in required if key not in payload]
    if missing:
        raise MlIOError(f"Model bundle missing keys: {missing}")

    feature_columns = tuple(payload["feature_columns"])
    if not feature_columns:
        raise MlIOError("Model bundle feature_columns must be non-empty.")

    bundle = ModelBundle(
        model_name=str(payload["model_name"]),
        model=payload["model"],
        scaler=payload.get("scaler"),
        feature_columns=feature_columns,
        metadata=dict(payload.get("metadata") or {}),
    )
    logger.info(
        "Loaded model bundle ← %s (model=%s, scaling=%s)",
        bundle_path,
        bundle.model_name,
        bundle.uses_scaling,
    )
    return bundle


def load_model(path: Path) -> BaseEstimator:
    """Load a joblib-serialised estimator.

    Args:
        path: Model path.

    Returns:
        Deserialised estimator.
    """
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    try:
        model = joblib.load(model_path)
    except Exception as exc:  # noqa: BLE001
        raise MlIOError(f"Failed to load model: {model_path}") from exc
    logger.info("Loaded model ← %s", model_path)
    return model


def save_experiment_manifest(
    manifest: Mapping[str, Any],
    path: Path,
) -> Path:
    """Write an experiment provenance manifest with a UTC timestamp."""
    if not isinstance(manifest, Mapping):
        raise MlIOError("manifest must be a mapping.")
    payload = {"created_at_utc": utc_timestamp(), **dict(manifest)}
    return _write_json(Path(path), payload)


__all__ = [
    "MlIOError",
    "ModelBundle",
    "build_experiment_provenance",
    "ensure_baselines_report_dirs",
    "ensure_directory",
    "load_model",
    "load_model_bundle",
    "results_to_dataframe",
    "save_baseline_experiment",
    "save_baseline_figures",
    "save_classification_report",
    "save_classification_reports",
    "save_experiment_manifest",
    "save_figure",
    "save_figures",
    "save_metrics_csv",
    "save_metrics_json",
    "save_model",
    "save_model_bundle",
    "save_tuning_experiment",
    "ensure_tuning_report_dirs",
    "ensure_evaluation_report_dirs",
    "save_evaluation_experiment",
    "slugify_model_name",
    "utc_timestamp",
]
