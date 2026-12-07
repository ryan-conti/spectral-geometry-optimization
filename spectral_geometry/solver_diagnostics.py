import re
import sys
import warnings
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_solver_warning_counts = ContextVar[Counter[str] | None]("solver_warning_counts", default=None)
_GAP = r"primal/dual gap \S+ exceeds \S+"
_RETRY_LABELS = tuple((re.compile(pattern), label) for pattern, label in (
    (
        rf"Spectral subproblem CLARABEL: {_GAP}; retrying with parameter-wise step scaling\.",
        "CLARABEL primal/dual gap exceeded tolerance; retried with parameter-wise step scaling.",
    ),
    (
        rf"Spectral subproblem CLARABEL: {_GAP}; using a narrowly uncertified progress step without an SCS retry\.",
        "CLARABEL narrowly missed certification; skipped the SCS retry for a progress step.",
    ),
    (
        rf"Spectral subproblem CLARABEL: {_GAP}; retrying with SCS\.",
        "CLARABEL primal/dual gap exceeded tolerance; retried with SCS.",
    ),
    (
        r"Spectral subproblem CLARABEL: Solver 'CLARABEL' failed\..*; retrying with SCS\.",
        "CLARABEL solver failed; retried with SCS.",
    ),
    (
        r"Spectral subproblem CLARABEL: (unbounded(?:_inaccurate)?); retrying with SCS\.",
        r"CLARABEL reported \1; retried with SCS.",
    ),
    (
        r"Cluster curvature acceleration unavailable: .*; continuing safeguarded spectral ascent\.",
        "Cluster curvature acceleration unavailable; continued safeguarded spectral ascent.",
    ),
))


@contextmanager
def _collect_solver_warnings(counts):
    showwarning = warnings.showwarning

    def collect(message, category, filename, lineno, file=None, line=None):
        source = Path(filename).name
        text = str(message)
        if (
            category is UserWarning
            and source == "multiplicity_aware_optimization.py"
            and text.startswith("Solution may be inaccurate. Try another solver,")
        ):
            counts["CVXPY warned that the solution may be inaccurate."] += 1
            return
        if category is RuntimeWarning and source in (
            "multiplicity_aware_optimization.py", "eigenvalue_optimization.py",
        ):
            for pattern, label in _RETRY_LABELS:
                if match := pattern.fullmatch(text):
                    counts[match.expand(label)] += 1
                    return
        showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = collect
    try:
        yield
    finally:
        warnings.showwarning = showwarning


def _run_with_solver_warning_counts(function, worker):
    counts = Counter()
    with _collect_solver_warnings(counts):
        result = function(worker)
    return result, counts


@contextmanager
def summarize_solver_warnings():
    """Group known solver warnings for one notebook run without changing warning filters."""
    counts = Counter()
    token = _solver_warning_counts.set(counts)
    try:
        with _collect_solver_warnings(counts):
            yield
    finally:
        _solver_warning_counts.reset(token)
        if counts:
            total = sum(counts.values())
            noun = "warning" if total == 1 else "warnings"
            lines = [f"Solver diagnostics ({total} {noun}, grouped):"]
            lines.extend(f"  {count}x {label}" for label, count in counts.most_common())
            print("\n".join(lines), file=sys.stderr)
