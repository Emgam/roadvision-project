"""``roadvision-train accept``: may a candidate model replace the champion?

It reads what the other commands wrote and decides nothing on its own: it never trains,
never evaluates, never registers and never moves the ``champion`` alias. It compares a
candidate (e.g. colab_E4) with the champion (``--baseline``, e.g. colab_E2) and, for the
single-factor comparison, a reference (e.g. colab_E1), all scored by the SAME code on the
SAME validation images: the ``coco_val_<label>`` results of ``roadvision-train evaluate
--label <label>``.

Promotion conditions (every one must hold; a missing input leaves it *pending*):

* the same evaluation for every model: split, number of images, dataset hashes;
* the candidate's recipe is the reference's except the fields it was meant to change, its
  config file is unchanged since training, its run finished and trained on the data the
  config names;
* lineage: ``best.pt`` = ``models/checkpoints/<candidate>/best.pt`` = the SHA-256 in
  ``model.json`` = the ONNX card's source, one MLflow run id everywhere, DVC pointers present;
* whole-image mAP50-95 above the baseline's, with the paired-bootstrap 95% interval of the
  difference above 0 (:mod:`.bootstrap`, from the saved predictions);
* recall not below the baseline's; no class losing more than 0.5 point of AP50-95; no
  country losing more than 1 point of mAP50-95;
* the ONNX export within 0.2 point of the PyTorch weights (mAP50 and mAP50-95), with the
  baseline export's input, output and classes, and an ONNX Runtime median latency at most
  10% above the baseline's, both measured on the same machine.

Training curves (overfitting, unstable validation), AP50 and reference regressions are
reported as warnings: they inform the decision, they do not make it.

Outputs: ``acceptance.json`` and ``acceptance.md`` (and ``curves.png`` when matplotlib is
installed) in ``reports/acceptance/<candidate>[_<label>]``, never over an earlier report
unless ``overwrite``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from roadvision.training.bootstrap import MatchTable, paired_bootstrap, read_predictions
from roadvision.training.config import TrainConfig, config_sha256, load_train_config
from roadvision.training.final_eval import (
    EvaluationError,
    SplitTruth,
    check_label,
    load_split_truth,
    result_folder,
)
from roadvision.utils.log import get_logger
from roadvision.utils.paths import resolve_path, write_text_lf
from roadvision.utils.settings import Settings

logger = get_logger(__name__)

MAX_CLASS_DROP = 0.005  # AP50-95 of any class may fall by at most 0.5 point
MAX_COUNTRY_DROP = 0.010  # mAP50-95 of any country may fall by at most 1 point
ONNX_TOLERANCE = 0.002  # |ONNX - PyTorch| at most 0.2 point, mAP50 and mAP50-95
MAX_SLOWDOWN = 0.10  # ONNX Runtime median latency at most 10% above the baseline's
TARGET_GAIN = 0.010  # the gain an experiment aims for (reported, not a condition)
MIN_AGREEMENT = 0.99  # ONNX boxes matching PyTorch in the benchmark (warning below)
UNSTABLE_DROP = 0.010  # an epoch-to-epoch fall of validation mAP50-95 above 1 point
OVERFIT_RISE = 0.05  # a validation loss ending 5% above its minimum
DEFAULT_RECIPE_CHANGES = ("data.train_subset",)
IDENTITY_FIELDS = ("experiment.id", "experiment.name", "experiment.description")
CHECKPOINTS = Path("models") / "checkpoints"
ONNX_MODELS = Path("models") / "onnx"

TruthLoader = Callable[[TrainConfig, Settings, str], SplitTruth]


class AcceptanceError(RuntimeError):
    """The comparison cannot be set up (missing config, report already there, ...)."""


@dataclass
class Check:
    name: str
    status: str  # pass | fail | pending | warn | info
    detail: str
    gate: bool = True  # a promotion condition (warnings and information are not)


@dataclass
class Model:
    role: str  # candidate | baseline | reference
    config_path: Path
    config: TrainConfig
    run_dir: Path
    state: dict[str, Any] | None
    report: dict[str, Any] | None  # coco_val[_label]/metrics.json
    report_path: Path

    @property
    def name(self) -> str:
        return self.config.experiment.name


@dataclass
class AcceptanceOutcome:
    verdict: str  # accepted | rejected | incomplete
    checks: list[Check]
    summary: dict[str, Any] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pt(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}"


def _delta(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:+.2f}"


def _load(role: str, path: Path, settings: Settings, folder: str) -> Model:
    path = resolve_path(path, settings.project_root)
    if not path.is_file():
        raise AcceptanceError(f"{role} config {path} not found")
    config = load_train_config(path, settings.project_root)
    run_dir = settings.runs_path / config.experiment.name
    report_path = run_dir / folder / "metrics.json"
    return Model(
        role,
        path,
        config,
        run_dir,
        _read(run_dir / "roadvision_run.json"),
        _read(report_path),
        report_path,
    )


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def recipe_differences(
    candidate: TrainConfig, reference: TrainConfig
) -> dict[str, tuple[Any, Any]]:
    """Every config value that differs, by dotted name, identity fields excluded."""
    a = _flatten(candidate.model_dump(mode="json"))
    b = _flatten(reference.model_dump(mode="json"))
    return {
        k: (a.get(k), b.get(k))
        for k in sorted(set(a) | set(b))
        if k not in IDENTITY_FIELDS and a.get(k) != b.get(k)
    }


# ------------------------------------------------------------------------- training curves
def read_results(path: Path) -> list[dict[str, float]]:
    """Ultralytics' ``results.csv``, one row per epoch (the last row of a repeated epoch)."""
    if not path.is_file():
        return []
    rows: dict[int, dict[str, float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                try:
                    row[key.strip()] = float(value)
                except (TypeError, ValueError):
                    continue
            if "epoch" in row:
                rows[int(row["epoch"])] = row
    return [rows[k] for k in sorted(rows)]


def curve_diagnostics(rows: Sequence[dict[str, float]]) -> dict[str, Any]:
    """Best epoch, late gain, largest epoch-to-epoch fall, validation-loss trend."""
    key = "metrics/mAP50-95(B)"
    values = [r[key] for r in rows if key in r]
    if not values:
        return {"epochs": len(rows)}
    epochs = [int(r["epoch"]) for r in rows if key in r]
    best = max(range(len(values)), key=lambda i: values[i])
    falls = [values[i - 1] - values[i] for i in range(4, len(values))]  # after warm-up
    out: dict[str, Any] = {
        "epochs": len(values),
        "best_epoch": epochs[best],
        "best_mAP50-95": values[best],
        "last_mAP50-95": values[-1],
        "gain_last_5_epochs": values[-1] - values[-6] if len(values) >= 6 else None,
        "largest_fall": max(falls) if falls else 0.0,
    }
    rising = []
    for name in ("box", "cls", "dfl"):
        val = [r.get(f"val/{name}_loss") for r in rows]
        train = [r.get(f"train/{name}_loss") for r in rows]
        if any(v is None for v in val) or not val:
            continue
        low = min(range(len(val)), key=lambda i: val[i])
        rise = val[-1] / val[low] - 1 if val[low] else 0.0
        train_falling = (
            all(t is not None for t in train) and len(train) > low and train[-1] < train[low]
        )
        out[f"val_{name}_loss"] = {
            "min_epoch": epochs[low] if low < len(epochs) else None,
            "rise_after_min": rise,
            "train_still_falling": train_falling,
        }
        if rise > OVERFIT_RISE and low <= len(val) - 5 and train_falling:
            rising.append(name)
    out["overfitting_signal"] = len(rising) >= 2
    out["rising_val_losses"] = rising
    out["unstable"] = bool(falls) and max(falls) > UNSTABLE_DROP
    return out


def _plot(models: Sequence[Model], out: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    drawn = False
    for model in models:
        rows = read_results(model.run_dir / "results.csv")
        if not rows:
            continue
        x = [r["epoch"] for r in rows]
        axes[0].plot(x, [r.get("metrics/mAP50-95(B)") for r in rows], label=model.name)
        axes[1].plot(x, [r.get("val/cls_loss") for r in rows], label=f"{model.name} val")
        axes[1].plot(
            x, [r.get("train/cls_loss") for r in rows], linestyle="--", label=f"{model.name} train"
        )
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    axes[0].set(title="Validation mAP50-95 per epoch (Ultralytics)", xlabel="epoch of its own run")
    axes[1].set(title="Classification loss", xlabel="epoch of its own run")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = out / "curves.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------- checks
def _evaluation_checks(models: Sequence[Model], truth: SplitTruth | None) -> list[Check]:
    present = [m for m in models if m.report is not None]
    missing = [m for m in models if m.report is None]
    checks = []
    if missing:
        checks.append(
            Check(
                "whole-image results",
                "pending",
                "missing: "
                + ", ".join(f"{m.report_path} ({m.role})" for m in missing)
                + " - run `roadvision-train evaluate --label ...`",
            )
        )
    if len(present) < 2:
        return checks
    problems = []
    for key in ("split", "images"):
        values = {m.name: m.report.get(key) for m in present}  # type: ignore[union-attr]
        if len(set(values.values())) > 1:
            problems.append(f"{key} differs: {values}")
    for key in ("manifest_md5", "dvc_md5"):
        values = {m.name: (m.report.get("dataset") or {}).get(key) for m in present}  # type: ignore[union-attr]
        if len(set(values.values())) > 1:
            problems.append(f"dataset {key} differs: {values}")
    split = {m.report.get("split") for m in present}  # type: ignore[union-attr]
    if split != {"val"}:
        problems.append(f"split {split}: models are compared on validation only, never on test")
    for m in present:
        if m.report.get("variant"):  # type: ignore[union-attr]
            problems.append(f"{m.name}: {m.report_path} scores a {m.report['variant']} export, not best.pt")  # type: ignore[index]
    images = present[0].report.get("images")  # type: ignore[union-attr]
    if truth is not None and images != len(truth.stems):
        problems.append(
            f"{images} images scored, the dataset's validation split has {len(truth.stems)}"
        )
    hashes = present[0].report.get("dataset") or {}  # type: ignore[union-attr]
    detail = (
        f"{images} validation images, dataset {hashes.get('dvc_md5')} (manifest {hashes.get('manifest_md5')}), "
        + ", ".join(f"{m.name}: {m.report.get('sliced_images', 0)} sliced" for m in present)  # type: ignore[union-attr]
    )
    checks.append(
        Check(
            "same evaluation for every model",
            "fail" if problems else "pass",
            "; ".join(problems) or detail,
        )
    )
    return checks


def _recipe_checks(
    candidate: Model, reference: Model | None, allowed: Sequence[str]
) -> list[Check]:
    checks = []
    if reference is not None:
        diffs = recipe_differences(candidate.config, reference.config)
        unexpected = {k: v for k, v in diffs.items() if k not in allowed}
        detail = (
            "; ".join(f"{k}: {a!r} (reference {b!r})" for k, (a, b) in diffs.items()) or "identical"
        )
        checks.append(
            Check(
                f"recipe = {reference.name} except {', '.join(allowed)}",
                "fail" if unexpected else "pass",
                detail,
            )
        )
    for model in filter(None, (candidate, reference)):
        recorded = (model.state or {}).get("config_sha256")
        current = config_sha256(model.config_path)
        same = recorded == current
        gate = model.role == "candidate"
        status = (
            "pass" if same else ("pending" if recorded is None else ("fail" if gate else "warn"))
        )
        detail = f"sha256 {current[:12]}" + (
            "" if same else f", the run recorded {str(recorded)[:12]}"
        )
        checks.append(
            Check(f"{model.name}: config unchanged since training", status, detail, gate=gate)
        )
    state = candidate.state or {}
    if state.get("status") != "finished":
        checks.append(
            Check(
                "candidate run finished", "pending", f"status {state.get('status', 'not started')}"
            )
        )
    else:
        reason = state.get("stopping_reason")
        checks.append(
            Check(
                "candidate run finished",
                "pass",
                f"{state.get('epochs_done')} epochs, best {state.get('best_epoch')}, stopped by {reason}",
            )
        )
        if reason not in ("max_epochs", "early_stopping"):
            checks.append(
                Check(
                    "planned schedule",
                    "warn",
                    f"stopped by {reason}: not the planned schedule, so not a single-factor comparison with the reference",
                    gate=False,
                )
            )
    run_metrics = _read(candidate.run_dir / "metrics.json") or {}
    data = run_metrics.get("dataset") or {}
    sampling = _read(candidate.run_dir / "subset" / "sampling.json") or {}
    described = _read(candidate.run_dir / "dataset.json") or {}
    expected_mode = candidate.config.data.mode
    if not run_metrics:
        checks.append(
            Check(
                "training data", "pending", f"{candidate.run_dir / 'metrics.json'} not written yet"
            )
        )
    else:
        problems = []
        if data.get("mode") != expected_mode:
            problems.append(f"trained in mode {data.get('mode')}, the config says {expected_mode}")
        train_images = (described.get("images") or {}).get("train")
        if (
            expected_mode == "full"
            and sampling
            and train_images
            and sampling.get("images") != train_images
        ):
            problems.append(
                f"{sampling.get('images')} training images sampled, the training split has {train_images}"
            )
        detail = (
            f"mode {data.get('mode')}, {sampling.get('images', '?')} training images, "
            f"{data.get('train_list_images', '?')} listed per epoch ({data.get('balancing')})"
        )
        checks.append(
            Check("training data", "fail" if problems else "pass", "; ".join(problems) or detail)
        )
    return checks


def _lineage_checks(candidate: Model, settings: Settings) -> list[Check]:
    root = settings.project_root
    checks = []
    folder = root / CHECKPOINTS / candidate.name
    meta = _read(folder / "model.json")
    run_id = (candidate.state or {}).get("mlflow_run_id")
    if meta is None or not (folder / "best.pt").is_file():
        checks.append(
            Check(
                "checkpoint integrity",
                "pending",
                f"{folder} not published: run `roadvision-train checkpoint`",
            )
        )
        weights_sha = None
    else:
        weights_sha = meta.get("weights_sha256")
        problems = []
        if _sha256(folder / "best.pt") != weights_sha:
            problems.append("models/checkpoints best.pt does not match model.json")
        run_best = candidate.run_dir / "weights" / "best.pt"
        if run_best.is_file() and _sha256(run_best) != weights_sha:
            problems.append("the run's best.pt is not the published one")
        if meta.get("config_sha256") != (candidate.state or {}).get("config_sha256"):
            problems.append("model.json names another config")
        if not (root / CHECKPOINTS / f"{candidate.name}.dvc").is_file():
            problems.append(
                f"no DVC pointer {CHECKPOINTS / candidate.name}.dvc (dvc add, dvc push)"
            )
        checks.append(
            Check(
                "checkpoint integrity",
                "fail" if problems else "pass",
                "; ".join(problems)
                or f"best.pt sha256 {str(weights_sha)[:12]}, DVC pointer present",
            )
        )

    card_path = root / ONNX_MODELS / candidate.name / "model_card.json"
    card = _read(card_path)
    ids = {
        "run state": run_id,
        "run metrics.json": (_read(candidate.run_dir / "metrics.json") or {}).get("mlflow_run_id"),
        "model.json": (meta or {}).get("mlflow_run_id"),
        "ONNX card": ((card or {}).get("source") or {}).get("mlflow_run_id"),
    }
    known = {k: v for k, v in ids.items() if v}
    if len(set(known.values())) > 1:
        checks.append(Check("one MLflow run everywhere", "fail", str(known)))
    elif len(known) < len(ids):
        checks.append(
            Check(
                "one MLflow run everywhere",
                "pending",
                f"{run_id}; not yet in: " + ", ".join(k for k in ids if k not in known),
            )
        )
    else:
        checks.append(Check("one MLflow run everywhere", "pass", str(run_id)))
    if card is not None:
        problems = []
        onnx_file = card_path.parent / str(card.get("file", "model.onnx"))
        if not onnx_file.is_file() or _sha256(onnx_file) != card.get("sha256"):
            problems.append(f"{onnx_file.name} does not match its card's sha256")
        if weights_sha and (card.get("source") or {}).get("weights_sha256") != weights_sha:
            problems.append("the ONNX card was exported from another best.pt")
        if not (root / ONNX_MODELS / f"{candidate.name}.dvc").is_file():
            problems.append(f"no DVC pointer {ONNX_MODELS / candidate.name}.dvc")
        checks.append(
            Check(
                "ONNX lineage",
                "fail" if problems else "pass",
                "; ".join(problems)
                or f"model.onnx sha256 {str(card.get('sha256'))[:12]}, exported from best.pt {str(weights_sha)[:12]}",
            )
        )
    else:
        checks.append(
            Check(
                "ONNX lineage", "pending", f"{card_path} not found: run `roadvision-model export`"
            )
        )
    return checks


def _comparison(candidate: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": {}, "per_class": {}, "countries": {}}
    for key in ("mAP50", "mAP50-95", "precision", "recall"):
        a, b = candidate.get(key), other.get(key)
        out["overall"][key] = None if a is None or b is None else a - b
    for name, values in (candidate.get("per_class") or {}).items():
        theirs = (other.get("per_class") or {}).get(name) or {}
        out["per_class"][name] = {
            k: values[k] - theirs[k] for k in ("AP50", "AP50-95") if k in values and k in theirs
        }
    for name, values in (candidate.get("countries") or {}).items():
        theirs = (other.get("countries") or {}).get(name) or {}
        out["countries"][name] = {
            k: values[k] - theirs[k]
            for k in ("mAP50", "mAP50-95")
            if values.get(k) is not None and theirs.get(k) is not None
        }
    return out


def _metric_checks(
    candidate: Model,
    baseline: Model,
    reference: Model | None,
    bootstrap: dict[str, Any] | None,
    bootstrap_note: str,
) -> tuple[list[Check], dict[str, Any]]:
    checks: list[Check] = []
    comparisons: dict[str, Any] = {}
    if candidate.report is None or baseline.report is None:
        for name in (
            "mAP50-95 above the baseline",
            "recall not below the baseline",
            "no class regression",
            "no country regression",
        ):
            checks.append(Check(name, "pending", "whole-image results missing"))
        return checks, comparisons
    vs_base = _comparison(candidate.report, baseline.report)
    comparisons[baseline.name] = vs_base
    gain = vs_base["overall"]["mAP50-95"]
    pair = (bootstrap or {}).get("differences", {}).get(f"{candidate.name} - {baseline.name}")
    if gain is None or gain <= 0:
        checks.append(Check("mAP50-95 above the baseline", "fail", f"{_delta(gain)} points"))
    elif pair is None:
        checks.append(
            Check(
                "mAP50-95 above the baseline",
                "pending",
                f"{_delta(gain)} points; bootstrap interval missing: {bootstrap_note}",
            )
        )
    else:
        low, high = pair["mAP50-95"]["low"], pair["mAP50-95"]["high"]
        status = "pass" if low > 0 else "fail"
        checks.append(
            Check(
                "mAP50-95 above the baseline",
                status,
                f"{_delta(gain)} points, 95% interval [{_delta(low)}, {_delta(high)}]",
            )
        )
    checks.append(
        Check(
            f"target gain {_delta(TARGET_GAIN)} points",
            "info",
            f"{'met' if gain is not None and gain >= TARGET_GAIN else 'not met'} ({_delta(gain)})",
            gate=False,
        )
    )

    recall_a, recall_b = candidate.report.get("recall"), baseline.report.get("recall")
    if recall_a is None or recall_b is None:
        checks.append(Check("recall not below the baseline", "pending", "recall missing"))
    else:
        checks.append(
            Check(
                "recall not below the baseline",
                "pass" if recall_a >= recall_b else "fail",
                f"{_pt(recall_a)} vs {_pt(recall_b)} ({_delta(recall_a - recall_b)})",
            )
        )

    classes = vs_base["per_class"]
    drops = {k: v["AP50-95"] for k, v in classes.items() if v.get("AP50-95", 0) < -MAX_CLASS_DROP}
    detail = ", ".join(f"{k} {_delta(v.get('AP50-95'))}" for k, v in classes.items())
    checks.append(
        Check(
            f"no class AP50-95 below the baseline by more than {_pt(MAX_CLASS_DROP)} point",
            "fail" if drops else "pass",
            detail,
        )
    )
    countries = vs_base["countries"]
    drops = {
        k: v["mAP50-95"] for k, v in countries.items() if v.get("mAP50-95", 0) < -MAX_COUNTRY_DROP
    }
    detail = ", ".join(f"{k} {_delta(v.get('mAP50-95'))}" for k, v in countries.items())
    checks.append(
        Check(
            f"no country mAP50-95 below the baseline by more than {_pt(MAX_COUNTRY_DROP)} point",
            "fail" if drops else "pass",
            detail,
        )
    )

    ap50 = {k: v["AP50"] for k, v in classes.items() if v.get("AP50", 0) < -MAX_CLASS_DROP}
    if ap50:
        checks.append(
            Check(
                "class AP50 regressions",
                "warn",
                ", ".join(f"{k} {_delta(v)}" for k, v in ap50.items()),
                gate=False,
            )
        )
    m50 = {k: v["mAP50"] for k, v in countries.items() if v.get("mAP50", 0) < -MAX_COUNTRY_DROP}
    if m50:
        checks.append(
            Check(
                "country mAP50 regressions",
                "warn",
                ", ".join(f"{k} {_delta(v)}" for k, v in m50.items()),
                gate=False,
            )
        )

    if reference is not None and reference.report is not None:
        vs_ref = _comparison(candidate.report, reference.report)
        comparisons[reference.name] = vs_ref
        pair = (bootstrap or {}).get("differences", {}).get(f"{candidate.name} - {reference.name}")
        interval = (
            f", 95% interval [{_delta(pair['mAP50-95']['low'])}, {_delta(pair['mAP50-95']['high'])}]"
            if pair
            else ""
        )
        checks.append(
            Check(
                f"single-factor effect vs {reference.name}",
                "info",
                f"mAP50-95 {_delta(vs_ref['overall']['mAP50-95'])} points{interval}",
                gate=False,
            )
        )
        worse = [k for k, v in vs_ref["per_class"].items() if v.get("AP50-95", 0) < -MAX_CLASS_DROP]
        worse += [
            k for k, v in vs_ref["countries"].items() if v.get("mAP50-95", 0) < -MAX_COUNTRY_DROP
        ]
        if worse:
            checks.append(
                Check(f"regressions vs {reference.name}", "warn", ", ".join(worse), gate=False)
            )
    return checks, comparisons


def _onnx_checks(
    candidate: Model,
    baseline: Model,
    label: str | None,
    benchmarks: Path | None,
    settings: Settings,
) -> tuple[list[Check], dict[str, Any]]:
    root = settings.project_root
    checks: list[Check] = []
    info: dict[str, Any] = {}
    onnx_path = candidate.run_dir / result_folder("val", "onnx", label) / "metrics.json"
    onnx = _read(onnx_path)
    if onnx is None or candidate.report is None:
        checks.append(
            Check(
                f"ONNX within {_pt(ONNX_TOLERANCE)} point of PyTorch",
                "pending",
                f"{onnx_path} not found: run `roadvision-train evaluate --onnx ... --label {label or 'NAME'}`",
            )
        )
    else:
        gaps = {k: onnx[k] - candidate.report[k] for k in ("mAP50", "mAP50-95")}
        same = (onnx.get("dataset") == candidate.report.get("dataset")) and onnx.get(
            "images"
        ) == candidate.report.get("images")
        ok = same and all(abs(v) <= ONNX_TOLERANCE + 1e-12 for v in gaps.values())
        info["onnx_minus_pytorch"] = gaps
        checks.append(
            Check(
                f"ONNX within {_pt(ONNX_TOLERANCE)} point of PyTorch",
                "pass" if ok else "fail",
                ", ".join(f"{k} {_delta(v)}" for k, v in gaps.items())
                + ("" if same else "; not scored on the same images or dataset"),
            )
        )

    cards = {
        m.name: _read(root / ONNX_MODELS / m.name / "model_card.json")
        for m in (candidate, baseline)
    }
    if any(card is None for card in cards.values()):
        checks.append(
            Check(
                "ONNX input/output/classes = the baseline's (API compatible)",
                "pending",
                "model card missing: " + ", ".join(n for n, c in cards.items() if c is None),
            )
        )
    else:
        a, b = cards[candidate.name], cards[baseline.name]
        keys = {
            "imgsz": lambda c: c.get("imgsz"),
            "classes": lambda c: c.get("classes"),
            "input name": lambda c: (c.get("input") or {}).get("name"),
            "input shape": lambda c: (c.get("input") or {}).get("shape"),
            "input dtype": lambda c: (c.get("input") or {}).get("dtype"),
            "output shape": lambda c: (c.get("output") or {}).get("shape"),
        }
        diffs = [f"{k}: {f(a)} vs {f(b)}" for k, f in keys.items() if f(a) != f(b)]
        missing = [k for k, f in keys.items() if f(a) is None]
        if missing:
            diffs.append(f"not in the cards: {', '.join(missing)}")
        detail = "; ".join(diffs) or (
            f"input {keys['input shape'](a)}, output {keys['output shape'](a)}, "
            f"classes {list((a.get('classes') or {}).values())}"
        )
        checks.append(
            Check(
                "ONNX input/output/classes = the baseline's (API compatible)",
                "fail" if diffs else "pass",
                detail,
            )
        )

    if benchmarks is None:
        checks.append(
            Check(
                f"ONNX latency at most {int(100 * MAX_SLOWDOWN)}% above the baseline's",
                "pending",
                "no --benchmarks folder given",
            )
        )
        return checks, info
    folder = resolve_path(benchmarks, root)
    reports = {m.name: _read(folder / f"{m.name}.json") for m in (candidate, baseline)}
    if any(r is None for r in reports.values()):
        checks.append(
            Check(
                f"ONNX latency at most {int(100 * MAX_SLOWDOWN)}% above the baseline's",
                "pending",
                f"benchmark missing in {folder}: "
                + ", ".join(n for n, r in reports.items() if r is None),
            )
        )
        return checks, info
    a, b = reports[candidate.name], reports[baseline.name]
    ra, rb = a["backends"]["onnxruntime"], b["backends"]["onnxruntime"]
    ratio = ra["median_ms"] / rb["median_ms"] - 1
    info["latency"] = {
        "candidate_ms": ra["median_ms"],
        "baseline_ms": rb["median_ms"],
        "change": ratio,
    }
    if a.get("machine") != b.get("machine") or a.get("images") != b.get("images"):
        status, detail = (
            "fail",
            "not comparable: benchmark both models on one machine with the same --images",
        )
    else:
        status = "pass" if ratio <= MAX_SLOWDOWN else "fail"
        detail = f"median {ra['median_ms']:.1f} ms vs {rb['median_ms']:.1f} ms ({100 * ratio:+.1f}%), p90 {ra['p90_ms']:.1f} vs {rb['p90_ms']:.1f} ms"
    checks.append(
        Check(
            f"ONNX latency at most {int(100 * MAX_SLOWDOWN)}% above the baseline's", status, detail
        )
    )
    agreement = (ra.get("agreement_with_pytorch") or {}).get("share")
    if agreement is not None and agreement < MIN_AGREEMENT:
        checks.append(
            Check(
                "ONNX boxes = PyTorch boxes",
                "warn",
                f"{100 * agreement:.1f}% match (benchmark, IoU 0.9)",
                gate=False,
            )
        )
    return checks, info


def _bootstrap(
    models: Sequence[Model], label: str | None, truth: SplitTruth | None, resamples: int, seed: int
) -> tuple[dict[str, Any] | None, str]:
    if resamples <= 0:
        return None, "disabled (--resamples 0)"
    if truth is None:
        return None, "the dataset is not available here"
    folder = result_folder("val", None, label)
    files = {m.name: m.run_dir / folder / "predictions.csv.gz" for m in models}
    have = {n: p for n, p in files.items() if p.is_file()}
    candidate = models[0].name
    if candidate not in have or len(have) < 2:
        return (
            None,
            "predictions missing: "
            + ", ".join(str(p) for n, p in files.items() if n not in have)
            + " (evaluate with --save-predictions)",
        )
    names = {int(k): v for k, v in truth.dataset.names.items()}
    tables = {}
    for name, path in have.items():
        logger.info(f"matching the predictions of {name} ({path})")
        tables[name] = MatchTable.build(read_predictions(path), truth.truth, truth.infos, names)
    keys = tables[candidate].images
    strata = [truth.infos[k].country for k in keys]
    pairs = [(candidate, n) for n in have if n != candidate]
    logger.info(f"paired bootstrap: {resamples} resamples of {len(keys)} images")
    result = paired_bootstrap(tables, strata, pairs, resamples=resamples, seed=seed)
    return result, "ok"


def run_acceptance(
    candidate: Path,
    baseline: Path,
    settings: Settings,
    *,
    reference: Path | None = None,
    label: str | None = None,
    benchmarks: Path | None = None,
    resamples: int = 1000,
    seed: int = 0,
    recipe_changes: Sequence[str] = DEFAULT_RECIPE_CHANGES,
    out: Path | None = None,
    overwrite: bool = False,
    truth_loader: TruthLoader = load_split_truth,
) -> AcceptanceOutcome:
    """Check every promotion condition; write the report. Changes nothing else."""
    try:
        check_label(label)
    except EvaluationError as exc:
        raise AcceptanceError(str(exc)) from exc
    folder = result_folder("val", None, label)
    cand = _load("candidate", candidate, settings, folder)
    base = _load("baseline", baseline, settings, folder)
    ref = _load("reference", reference, settings, folder) if reference else None
    models = [m for m in (cand, base, ref) if m is not None]
    if len({m.name for m in models}) < len(models):
        raise AcceptanceError("candidate, baseline and reference must be different experiments")
    out_dir = (
        resolve_path(out, settings.project_root)
        if out
        else settings.project_root
        / "reports"
        / "acceptance"
        / (cand.name + (f"_{label}" if label else ""))
    )
    if (out_dir / "acceptance.json").is_file() and not overwrite:
        raise AcceptanceError(
            f"{out_dir / 'acceptance.json'} already exists and is kept: use --out DIR or --overwrite"
        )

    try:
        truth: SplitTruth | None = truth_loader(cand.config, settings, "val")
    except (EvaluationError, FileNotFoundError, OSError) as exc:
        logger.warning(f"validation labels not available ({exc}): no bootstrap interval")
        truth = None

    checks: list[Check] = []
    checks += _evaluation_checks(models, truth)
    checks += _recipe_checks(cand, ref, recipe_changes)
    checks += _lineage_checks(cand, settings)
    bootstrap, note = _bootstrap(models, label, truth, resamples, seed)
    metric_checks, comparisons = _metric_checks(cand, base, ref, bootstrap, note)
    checks += metric_checks
    onnx_checks, onnx_info = _onnx_checks(cand, base, label, benchmarks, settings)
    checks += onnx_checks

    diagnostics = {
        m.name: curve_diagnostics(read_results(m.run_dir / "results.csv")) for m in models
    }
    diag = diagnostics[cand.name]
    if diag.get("overfitting_signal"):
        checks.append(
            Check(
                "overfitting",
                "warn",
                f"validation losses {diag['rising_val_losses']} end > {int(100 * OVERFIT_RISE)}% above their minimum while training losses fall",
                gate=False,
            )
        )
    if diag.get("unstable"):
        checks.append(
            Check(
                "stable validation",
                "warn",
                f"validation mAP50-95 fell by {_pt(diag['largest_fall'])} points between two epochs",
                gate=False,
            )
        )
    # Ultralytics writes the curves into the run folder; the final validation (best.pt on
    # the whole validation split) writes its confusion matrices into eval_val/.
    artifacts = {
        name: any((cand.run_dir / sub / name).is_file() for sub in ("", "eval_val"))
        for name in (
            "results.csv",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
        )
    }
    absent = [k for k, v in artifacts.items() if not v]
    checks.append(
        Check(
            "training curves and confusion matrix recorded",
            "warn" if absent else "pass",
            ("missing: " + ", ".join(absent)) if absent else ", ".join(artifacts),
            gate=False,
        )
    )

    gates = [c for c in checks if c.gate]
    if any(c.status == "fail" for c in gates):
        verdict = "rejected"
    elif any(c.status == "pending" for c in gates):
        verdict = "incomplete"
    else:
        verdict = "accepted"

    summary = {
        "verdict": verdict,
        "candidate": cand.name,
        "baseline": base.name,
        "reference": ref.name if ref else None,
        "label": label,
        "results": {
            m.name: {
                k: (m.report or {}).get(k)
                for k in ("mAP50", "mAP50-95", "precision", "recall", "images")
            }
            for m in models
        },
        "per_class": {
            m.name: {
                k: {x: v.get(x) for x in ("AP50", "AP50-95", "objects")}
                for k, v in ((m.report or {}).get("per_class") or {}).items()
            }
            for m in models
        },
        "countries": {
            m.name: {
                k: {x: v.get(x) for x in ("mAP50", "mAP50-95", "images")}
                for k, v in ((m.report or {}).get("countries") or {}).items()
            }
            for m in models
        },
        "differences": comparisons,
        "bootstrap": bootstrap,
        "onnx": onnx_info,
        "training_curves": diagnostics,
        "thresholds": {
            "max_class_drop_AP50-95": MAX_CLASS_DROP,
            "max_country_drop_mAP50-95": MAX_COUNTRY_DROP,
            "onnx_tolerance": ONNX_TOLERANCE,
            "max_latency_increase": MAX_SLOWDOWN,
            "target_gain_mAP50-95": TARGET_GAIN,
        },
        "checks": [asdict(c) for c in checks],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [out_dir / "acceptance.json", out_dir / "acceptance.md"]
    write_text_lf(files[0], json.dumps(summary, indent=2) + "\n")
    write_text_lf(files[1], render_markdown(summary, models))
    plot = _plot(models, out_dir)
    if plot:
        files.append(plot)
    return AcceptanceOutcome(verdict, checks, summary, files)


def render_markdown(summary: dict[str, Any], models: Sequence[Model]) -> str:
    names = [m.name for m in models]
    cand, base = summary["candidate"], summary["baseline"]
    mark = {"pass": "PASS", "fail": "FAIL", "pending": "PENDING", "warn": "WARN", "info": "info"}
    verdicts = {
        "accepted": "every promotion condition holds. Promotion still needs your explicit approval (`roadvision-model register`); nothing was registered.",
        "rejected": "at least one promotion condition fails: the champion stays.",
        "incomplete": "no condition fails, but some are still pending: the champion stays until they are checked.",
    }
    lines = [
        f"# Acceptance: {cand} against {base}",
        "",
        f"Generated by `roadvision-train accept`. Whole-image validation results from `{result_folder('val', None, summary['label'])}` (the same evaluation code for every model). Do not edit: run the command again.",
        "",
        f"**Verdict: {summary['verdict']}** - {verdicts[summary['verdict']]}",
        "",
        "## Promotion conditions",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for c in summary["checks"]:
        if c["gate"]:
            lines.append(f"| {c['name']} | {mark[c['status']]} | {c['detail']} |")
    lines += ["", "## Warnings and information", "", "| Check | Result | Detail |", "|---|---|---|"]
    for c in summary["checks"]:
        if not c["gate"]:
            lines.append(f"| {c['name']} | {mark[c['status']]} | {c['detail']} |")

    lines += [
        "",
        "## Whole-image validation (percent)",
        "",
        "| Metric | "
        + " | ".join(names)
        + f" | {cand} - {base} |"
        + (f" {cand} - {summary['reference']} |" if summary["reference"] else ""),
        "|---|" + "---:|" * (len(names) + 1 + (1 if summary["reference"] else 0)),
    ]
    for key in ("mAP50", "mAP50-95", "precision", "recall"):
        row = [_pt(summary["results"][n].get(key)) for n in names]
        row.append(_delta((summary["differences"].get(base) or {}).get("overall", {}).get(key)))
        if summary["reference"]:
            row.append(
                _delta(
                    (summary["differences"].get(summary["reference"]) or {})
                    .get("overall", {})
                    .get(key)
                )
            )
        lines.append(f"| {key} | " + " | ".join(row) + " |")
    boot = summary.get("bootstrap")
    if boot:
        lines += [
            "",
            f"Paired bootstrap ({boot['resamples']} resamples of {boot['images']} images, drawn country by country):",
            "",
        ]
        for pair, values in boot["differences"].items():
            m = values["mAP50-95"]
            lines.append(
                f"- {pair}: mAP50-95 {_delta(m['point'])} points, 95% interval [{_delta(m['low'])}, {_delta(m['high'])}], not better in {100 * m['share_not_better']:.1f}% of resamples"
            )

    for title, key, metrics in (
        ("Per class (AP, percent)", "per_class", ("AP50", "AP50-95")),
        ("Per country (mAP, percent)", "countries", ("mAP50", "mAP50-95")),
    ):
        groups = sorted({g for n in names for g in summary[key].get(n, {})})
        if not groups:
            continue
        lines += [
            "",
            f"## {title}",
            "",
            "| | "
            + " | ".join(f"{n} {m}" for m in metrics for n in names)
            + f" | {metrics[-1]} vs {base} |",
            "|---|" + "---:|" * (len(metrics) * len(names) + 1),
        ]
        for g in groups:
            row = [
                _pt((summary[key].get(n, {}).get(g) or {}).get(m)) for m in metrics for n in names
            ]
            row.append(
                _delta(
                    ((summary["differences"].get(base) or {}).get(key, {}).get(g) or {}).get(
                        metrics[-1]
                    )
                )
            )
            lines.append(f"| {g} | " + " | ".join(row) + " |")

    lines += [
        "",
        "## Training curves (Ultralytics validation per epoch)",
        "",
        "| | epochs | best epoch | best mAP50-95 | gain over the last 5 | largest fall | overfitting signal |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for n in names:
        d = summary["training_curves"].get(n) or {}
        lines.append(
            f"| {n} | {d.get('epochs', 'n/a')} | {d.get('best_epoch', 'n/a')} | {_pt(d.get('best_mAP50-95'))} | {_delta(d.get('gain_last_5_epochs'))} | {_pt(d.get('largest_fall'))} | {d.get('overfitting_signal', 'n/a')} |"
        )
    t = summary["thresholds"]
    lines += [
        "",
        f"Thresholds: class AP50-95 -{_pt(t['max_class_drop_AP50-95'])}, country mAP50-95 -{_pt(t['max_country_drop_mAP50-95'])}, ONNX +/-{_pt(t['onnx_tolerance'])} point, ONNX latency +{int(100 * t['max_latency_increase'])}%; target gain {_delta(t['target_gain_mAP50-95'])} points (reported only).",
        "",
    ]
    return "\n".join(lines)
