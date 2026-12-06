"""Train a landmark baseline with human-held-out evaluation or an external-only prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

EXTERNAL_SIGNER = "external-unattributed"
FRAME_COUNT = 30
FEATURES_PER_FRAME = 63
FEATURE_SIZE = FRAME_COUNT * FEATURES_PER_FRAME


def labels_for_mode(vocabulary: dict, mode: str) -> list[str]:
    """Build the fixed label order from the shared contract."""
    if mode == "words":
        return [*vocabulary["labels"], vocabulary["reject_class"]]
    if mode == "fingerspelling":
        alphabet = vocabulary["input_modes"]["FINGERSPELLING"]["alphabet"]
        return [*alphabet, "SPACE", vocabulary["reject_class"]]
    raise ValueError(f"unsupported mode: {mode}")


def validate_rows(
    rows: list[dict], mode: str, expected_labels: list[str], feature_size: int = FEATURE_SIZE
) -> list[dict]:
    """Reject malformed examples before they reach NumPy or the classifier."""
    selected: list[dict] = []
    allowed = set(expected_labels)
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"row {row_number} must be a JSON object")
        if row.get("mode", "words") != mode:
            continue

        label = row.get("label")
        if not isinstance(label, str) or label not in allowed:
            raise ValueError(f"row {row_number} has unsupported {mode} label {label!r}")
        signer = row.get("signer")
        if not isinstance(signer, str) or not signer.strip():
            raise ValueError(f"row {row_number} must have a non-empty signer code")
        features = row.get("features")
        if not isinstance(features, list) or len(features) != feature_size:
            actual = len(features) if isinstance(features, list) else "non-list"
            raise ValueError(
                f"row {row_number} has {actual} features; expected exactly {feature_size}"
            )
        try:
            vector = np.asarray(features, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError(f"row {row_number} contains a non-numeric feature") from error
        if vector.shape != (feature_size,):
            raise ValueError(f"row {row_number} features must be a flat vector of length {feature_size}")
        if not np.isfinite(vector).all():
            raise ValueError(f"row {row_number} contains NaN or infinite features")
        selected.append({**row, "signer": signer.strip(), "features": vector})
    return selected


def balanced_training_indices(
    labels: np.ndarray, groups: np.ndarray, random_state: int = 42
) -> np.ndarray:
    """Balance classes and data-source groups without leaking test signer rows.

    The GitHub images have no signer metadata, so the importer assigns them one
    external group. Within each class, samples are capped and drawn evenly from
    available groups. This prevents hundreds of augmented archive images from
    overwhelming the smaller, consented SPACE/UNKNOWN and human-signer samples.
    """
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if labels.ndim != 1 or groups.ndim != 1 or len(labels) != len(groups) or not len(labels):
        raise ValueError("labels and groups must be non-empty one-dimensional arrays of equal length")

    class_counts = [int(np.count_nonzero(labels == label)) for label in np.unique(labels)]
    target_per_class = min(class_counts)
    rng = np.random.default_rng(random_state)
    selected: list[int] = []

    for label in np.unique(labels):
        label_indices = np.flatnonzero(labels == label)
        group_names = sorted(np.unique(groups[label_indices]).tolist())
        if target_per_class < len(group_names):
            raise ValueError(
                f"class {label!r} has too few examples to retain every signer/source group"
            )

        base, remainder = divmod(target_per_class, len(group_names))
        quotas = {name: base + (index < remainder) for index, name in enumerate(group_names)}
        capacities = {
            name: int(np.count_nonzero(groups[label_indices] == name)) for name in group_names
        }
        for name in group_names:
            quotas[name] = min(quotas[name], capacities[name])

        missing = target_per_class - sum(quotas.values())
        while missing:
            available = [name for name in group_names if quotas[name] < capacities[name]]
            if not available:
                raise ValueError(f"could not balance class {label!r} across its groups")
            for name in available:
                quotas[name] += 1
                missing -= 1
                if not missing:
                    break

        for name in group_names:
            candidates = label_indices[groups[label_indices] == name]
            selected.extend(rng.choice(candidates, size=quotas[name], replace=False).tolist())

    return np.asarray(selected, dtype=np.int64)


def evaluation_masks(groups: np.ndarray, test_signer: str) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a real signer and keep unidentified archive examples out of evaluation training."""
    groups = np.asarray(groups)
    test_mask = groups == test_signer
    train_mask = (groups != test_signer) & (groups != EXTERNAL_SIGNER)
    if not np.any(test_mask):
        raise ValueError(f"held-out signer {test_signer!r} has no samples")
    if not np.any(train_mask):
        raise ValueError("no identified human signer samples remain for evaluation training")
    return train_mask, test_mask


def missing_labels_by_signer(rows: list[dict], signers: set[str], labels: list[str]) -> dict[str, list[str]]:
    """Require each identified signer to contribute every class used by the model."""
    missing: dict[str, list[str]] = {}
    for signer in sorted(signers):
        observed = {row["label"] for row in rows if row["signer"] == signer}
        absent = sorted(set(labels) - observed)
        if absent:
            missing[signer] = absent
    return missing


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {line_number}: {error.msg}") from error
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/landmarks.jsonl"))
    parser.add_argument(
        "--supplemental-data",
        type=Path,
        action="append",
        default=[],
        help="Additional JSONL source to include in training; may be supplied more than once",
    )
    parser.add_argument("--mode", choices=("words", "fingerspelling"), default="words")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--test-signer", help="Real signer code excluded from training (required outside prototype mode)"
    )
    parser.add_argument(
        "--prototype-external-only",
        action="store_true",
        help=(
            "Train an A-Z fingerspelling prototype from external sources only; "
            "no held-out-user accuracy is reported, and SPACE/UNKNOWN are not model classes"
        ),
    )
    args = parser.parse_args()

    if args.prototype_external_only:
        if args.mode != "fingerspelling":
            parser.error("--prototype-external-only is only available for fingerspelling")
        if args.test_signer:
            parser.error("--test-signer cannot be used with --prototype-external-only")
    elif not args.test_signer:
        parser.error("--test-signer is required unless --prototype-external-only is selected")

    vocabulary_file = Path(__file__).resolve().parents[2] / "contracts/sign-vocabulary.v1.json"
    try:
        vocabulary = json.loads(vocabulary_file.read_text(encoding="utf-8"))
        if args.prototype_external_only:
            expected_labels = list(vocabulary["input_modes"]["FINGERSPELLING"]["alphabet"])
        else:
            expected_labels = labels_for_mode(vocabulary, args.mode)
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as error:
        parser.error(f"could not load vocabulary: {error}")

    rows = []
    for source_index, data_path in enumerate([args.data, *args.supplemental_data]):
        if not data_path.is_file():
            parser.error(f"training data file not found: {data_path}")
        try:
            source_rows = validate_rows(
                read_jsonl(data_path), args.mode, expected_labels
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            parser.error(f"invalid training data in {data_path}: {error}")
        if source_index > 0:
            non_external = sorted({
                row["signer"] for row in source_rows if row["signer"] != EXTERNAL_SIGNER
            })
            if non_external:
                parser.error(
                    f"supplemental source {data_path} must use signer "
                    f"{EXTERNAL_SIGNER!r}; found {non_external}"
                )
            if not source_rows:
                parser.error(f"supplemental source has no {args.mode} rows: {data_path}")
        rows.extend(source_rows)
    if not rows:
        parser.error(f"no valid {args.mode} samples found in the selected data sources")

    observed_labels = {row["label"] for row in rows}
    if observed_labels != set(expected_labels):
        parser.error(
            "training labels do not match the contract; "
            f"missing={sorted(set(expected_labels) - observed_labels)}, "
            f"extra={sorted(observed_labels - set(expected_labels))}"
        )

    if args.prototype_external_only:
        non_external = sorted({row["signer"] for row in rows if row["signer"] != EXTERNAL_SIGNER})
        if non_external:
            parser.error(
                "external-only prototype data must use signer "
                f"{EXTERNAL_SIGNER!r}; found {non_external}"
            )

    human_signers = {row["signer"] for row in rows if row["signer"] != EXTERNAL_SIGNER}
    if not args.prototype_external_only:
        if len(human_signers) < 3:
            parser.error("collect every label from at least 3 identified signers; archive data does not count")
        if args.test_signer not in human_signers:
            parser.error("--test-signer must identify a real signer, not the external archive group")
        incomplete_signers = missing_labels_by_signer(rows, human_signers, expected_labels)
        if incomplete_signers:
            parser.error(
                "each identified signer must contribute every label; "
                f"missing by signer={incomplete_signers}"
            )

    encoder = LabelEncoder().fit(expected_labels)
    x = np.stack([row["features"] for row in rows]).astype(np.float32, copy=False)
    y = encoder.transform([row["label"] for row in rows])
    groups = np.asarray([row["signer"] for row in rows])
    if args.prototype_external_only:
        print("EXTERNAL-ONLY PROTOTYPE: no independent user evaluation was performed.")
        print("SPACE and UNKNOWN are not model classes; this model only predicts A-Z.")
    else:
        train_mask, test_mask = evaluation_masks(groups, args.test_signer)

        for label in expected_labels:
            encoded = int(encoder.transform([label])[0])
            if not np.any(y[train_mask] == encoded) or not np.any(y[test_mask] == encoded):
                parser.error(f"label {label} needs samples in both training signers and held-out signer")

        train_indices = np.flatnonzero(train_mask)
        try:
            evaluation_offsets = balanced_training_indices(y[train_mask], groups[train_mask])
        except ValueError as error:
            parser.error(str(error))
        evaluation_indices = train_indices[evaluation_offsets]

        # Unknown-source archive images stay out of evaluation because they might
        # contain the held-out signer. The reported score is from human-only training.
        evaluation_model = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=42)
        evaluation_model.fit(x[evaluation_indices], y[evaluation_indices])
        predicted = evaluation_model.predict(x[test_mask])
        truth = y[test_mask]
        print(f"Held-out signer {args.test_signer}: samples={int(test_mask.sum())}")
        print(f"Accuracy: {accuracy_score(truth, predicted):.3f}")
        print(f"Balanced accuracy: {balanced_accuracy_score(truth, predicted):.3f}")
        print(f"Macro F1: {f1_score(truth, predicted, average='macro', zero_division=0):.3f}")
        print(classification_report(
            truth,
            predicted,
            labels=range(len(expected_labels)),
            target_names=encoder.classes_.tolist(),
            zero_division=0,
        ))
        print("Human-only evaluation training examples:", int(len(evaluation_indices)))

    # The external-only prototype has only six J and six Z clips. Downsampling
    # every static class to six examples made the model memorize a tiny sample.
    # Keep all examples and give each class equal total loss weight instead.
    sample_weights = None
    if args.prototype_external_only:
        final_indices = np.arange(len(y), dtype=np.int64)
        class_counts = np.bincount(y, minlength=len(expected_labels))
        sample_weights = len(y) / (len(expected_labels) * class_counts[y])
        print(
            "Prototype training uses all",
            int(len(final_indices)),
            "examples with equal total weight per class; per-class counts range",
            f"{int(class_counts.min())}–{int(class_counts.max())}.",
        )
    else:
        try:
            final_indices = balanced_training_indices(y, groups)
        except ValueError as error:
            parser.error(str(error))
    classifier = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=42)
    classifier.fit(
        x[final_indices],
        y[final_indices],
        **({"sample_weight": sample_weights} if sample_weights is not None else {}),
    )
    if not args.prototype_external_only:
        print(
            "Final model examples after class/source balancing:",
            int(len(final_indices)),
            "from",
            len(np.unique(groups[final_indices])),
            "groups",
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_stem = "word-signs" if args.mode == "words" else "fingerspelling"
    joblib_path = args.output_dir / f"{model_stem}.joblib"
    joblib.dump({
        "classifier": classifier,
        "labels": encoder.classes_.tolist(),
        "feature_size": FEATURE_SIZE,
    }, joblib_path)

    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        parser.error("install ONNX export extras with `python -m pip install -e '.[train]'`")
    onnx_model = convert_sklearn(
        classifier,
        initial_types=[("landmarks", FloatTensorType([None, FEATURE_SIZE]))],
        options={id(classifier): {"zipmap": False}},
    )
    onnx_path = args.output_dir / f"{model_stem}.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())
    manifest = {
        "mode": args.mode,
        "labels": encoder.classes_.tolist(),
        "inputName": onnx_model.graph.input[0].name,
        "probabilityOutputName": onnx_model.graph.output[-1].name,
        "frames": FRAME_COUNT,
        "featuresPerFrame": FEATURES_PER_FRAME,
        "prototypeOnly": args.prototype_external_only,
        "validationNote": (
            "External-data prototype; no independent human-signer evaluation."
            if args.prototype_external_only
            else "Evaluated on a held-out human signer."
        ),
    }
    manifest_path = args.output_dir / f"{model_stem}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved browser model to {onnx_path} and label manifest to {manifest_path}")


if __name__ == "__main__":
    main()
