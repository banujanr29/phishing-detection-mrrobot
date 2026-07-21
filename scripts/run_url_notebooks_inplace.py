"""Execute URL notebooks in-process (no Jupyter kernel).

Used when nbclient/ipykernel fails on Windows (Winsock / asyncio).
Runs code cells sequentially with shared globals, then writes outputs
back into the ``.ipynb`` files.
"""

from __future__ import annotations

import io
import os
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import nbformat
from nbformat.v4 import new_output

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks" / "urls"
LOG_DIR = ROOT / "reports" / "notebook_runs"

DEFAULT_NOTEBOOKS = (
    "04_feature_engineering.ipynb",
    "05_dataset_preparation.ipynb",
    "06_baseline_model_comparison.ipynb",
    "07_hyperparameter_tuning.ipynb",
    "08_final_evaluation_explainability.ipynb",
)


def _run_notebook(path: Path) -> float:
    nb = nbformat.read(path, as_version=4)
    # Shared namespace across cells (notebook semantics).
    g: dict = {"__name__": "__main__"}
    try:
        from IPython.display import display, Markdown, HTML, Image

        g["display"] = display
        g["Markdown"] = Markdown
        g["HTML"] = HTML
        g["Image"] = Image
    except Exception:
        g["display"] = print
    import matplotlib

    matplotlib.use("Agg")
    # Match typical notebook cwd = notebooks/urls
    old_cwd = Path.cwd()
    sys.path.insert(0, str(ROOT))
    started = time.perf_counter()
    try:
        os.chdir(path.parent)
        exec_count = 0
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            source = cell.source if isinstance(cell.source, str) else "".join(cell.source)
            if not source.strip():
                cell.outputs = []
                cell.execution_count = None
                continue
            exec_count += 1
            cell.execution_count = exec_count
            cell.outputs = []
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            try:
                with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                    compiled = compile(source, str(path), "exec")
                    exec(compiled, g, g)
            except Exception:
                err = traceback.format_exc()
                stderr_buf.write(err)
                out_text = stdout_buf.getvalue()
                err_text = stderr_buf.getvalue()
                if out_text:
                    cell.outputs.append(
                        new_output(output_type="stream", name="stdout", text=out_text)
                    )
                cell.outputs.append(
                    new_output(output_type="stream", name="stderr", text=err_text)
                )
                cell.outputs.append(
                    new_output(
                        output_type="error",
                        ename=type(sys.exc_info()[1]).__name__,
                        evalue=str(sys.exc_info()[1]),
                        traceback=err.splitlines(),
                    )
                )
                nbformat.write(nb, path)
                raise
            out_text = stdout_buf.getvalue()
            err_text = stderr_buf.getvalue()
            if out_text:
                cell.outputs.append(
                    new_output(output_type="stream", name="stdout", text=out_text)
                )
            if err_text:
                cell.outputs.append(
                    new_output(output_type="stream", name="stderr", text=err_text)
                )
        nbformat.write(nb, path)
    finally:
        os.chdir(old_cwd)
    return time.perf_counter() - started


def main(argv: list[str] | None = None) -> int:
    names = list(argv[1:] if argv and len(argv) > 1 else DEFAULT_NOTEBOOKS)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    summary = LOG_DIR / "nb04_08_execute_summary.txt"
    lines = [f"FE v2 in-process notebook run @ {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"]
    print("PYTHONPATH root =", ROOT, flush=True)
    for name in names:
        path = NOTEBOOK_DIR / name
        if not path.exists():
            print(f"MISSING {path}", flush=True)
            lines.append(f"MISSING {name}")
            summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return 1
        print(f"==== START {name} ====", flush=True)
        try:
            elapsed = _run_notebook(path)
            msg = f"OK {name} in {elapsed:.1f}s"
            print(f"==== END {msg} ====", flush=True)
            lines.append(msg)
            summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as exc:
            print(f"FAILED {name}: {exc}", flush=True)
            lines.append(f"FAILED {name}: {exc}")
            summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return 1
    print("ALL NOTEBOOKS COMPLETE", flush=True)
    lines.append("ALL NOTEBOOKS COMPLETE")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
