"""Check the public package layout and its saved numerical inputs."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_PATH = re.compile(r"/(?:Users|home)/[^\s\"'<>;,)]+")


def registry_file(root):
    candidates = []
    for path in (root / "data").rglob("*.csv"):
        if "registry" not in path.name.lower() and "entries" not in path.name.lower():
            continue
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        names = {name.lower(): name for name in rows[0]}
        if {"dataset", "model", "seed"}.issubset(names):
            candidates.append((path, rows, names))
    if not candidates:
        raise AssertionError("No dataset/model/seed registry was found under data/.")
    exact = [candidate for candidate in candidates if len(candidate[1]) == 48]
    if len(exact) != 1:
        raise AssertionError(f"Expected one 48-entry registry; found {[str(c[0]) for c in exact]}.")
    return exact[0]


class PackagePortability(unittest.TestCase):
    def test_no_symlinks(self):
        links = []
        for folder, directories, files in os.walk(PACKAGE_ROOT):
            directories[:] = [name for name in directories if name not in {'.venv', '.git', 'results', 'checkpoints', '__pycache__'}]
            for name in directories + files:
                path = Path(folder) / name
                if path.is_symlink():
                    links.append(str(path.relative_to(PACKAGE_ROOT)))
        self.assertEqual(links, [], "External filesystem links are not portable package inputs.")

    def test_active_files_have_no_private_home_paths(self):
        problems = []
        folders = [PACKAGE_ROOT / name for name in ("python", "matlab", "config")]
        candidates = [path for folder in folders if folder.exists() for path in folder.rglob("*")]
        candidates += list(PACKAGE_ROOT.glob("*.py"))
        for path in candidates:
            if path == PACKAGE_ROOT / 'config' / 'study_paths.json':
                continue
            if path.suffix.lower() not in {".py", ".m", ".json", ".toml", ".yaml", ".yml"}:
                continue
            if "__pycache__" in path.parts:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if PRIVATE_PATH.search(line):
                    problems.append(f"{path.relative_to(PACKAGE_ROOT)}:{number}")
        self.assertEqual(problems, [], "Private home paths remain in runtime code/configuration.")

    def test_fixed_fit_and_task_registry(self):
        _, rows, names = registry_file(PACKAGE_ROOT)
        fits = {(row[names["dataset"]], row[names["model"]], row[names["seed"]]) for row in rows}
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(fits), 24)
        by_dataset = {}
        for row in rows:
            by_dataset.setdefault(row[names["dataset"]], set()).add((row[names["model"]], row[names["seed"]]))
        self.assertEqual(sorted(len(value) for value in by_dataset.values()), [6, 9, 9])

    def test_locked_partitions_are_disjoint(self):
        expected = {
            "octdl": {"train": (1451, 573, 555), "val": (289, 120, 119), "test": (324, 127, 119)},
            "kermany": {"train": (2766, 549, 549), "val": (659, 126, 126), "test": (861, 167, 167)},
            "olives": {"train": (6464, 61, 61), "val": (1323, 13, 13), "test": (1372, 13, 13)},
        }
        for cohort, splits in expected.items():
            with (PACKAGE_ROOT / "data" / "partitions" / f"{cohort}.csv").open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len({row["ImageID"] for row in rows}), len(rows))
            self.assertEqual({row["Split"] for row in rows}, set(splits))
            for split, counts in splits.items():
                subset = [row for row in rows if row["Split"] == split]
                actual = (len(subset), len({row["PatientID"] for row in subset}), len({row["GroupID"] for row in subset}))
                self.assertEqual(actual, counts, f"{cohort}: {split}")
            for field in ("PatientID", "GroupID", "PixelHash"):
                assignments = {}
                for row in rows:
                    key = row[field].lower() if field == "PixelHash" else row[field]
                    self.assertTrue(key, f"Missing {cohort} {field}")
                    assignments.setdefault(key, set()).add(row["Split"])
                self.assertTrue(all(len(roles) == 1 for roles in assignments.values()), f"Cross-partition {field} overlap in {cohort}")
            for row in rows:
                relative = Path(row["RelativePath"])
                self.assertFalse(relative.is_absolute())
                self.assertNotIn("..", relative.parts)

    def test_array_inputs_load_without_pickle(self):
        files = list((PACKAGE_ROOT / "data").rglob("*.npz"))
        self.assertTrue(files, "No portable saved-score/draw NPZ inputs were found.")
        for path in files:
            with np.load(path, allow_pickle=False) as arrays:
                self.assertTrue(arrays.files, str(path))
                for name in arrays.files:
                    array = arrays[name]
                    self.assertNotEqual(array.dtype.kind, "O", f"Object array {path.name}:{name}")

    def test_primary_and_additional_bootstrap_streams(self):
        receipt = json.loads((PACKAGE_ROOT / "validation" / "audit_bootstrap_streams.json").read_text())
        with np.load(PACKAGE_ROOT / "data" / "bootstrap_draws.npz", allow_pickle=False) as primary:
            with np.load(PACKAGE_ROOT / "data" / "codec_bootstrap_draws.npz", allow_pickle=False) as additional:
                for comparison in receipt["comparisons"]:
                    dataset = comparison["dataset"]
                    counts = primary[dataset + "_Counts"]
                    codec_counts = additional[dataset + "_Counts"]
                    groups = primary[dataset + "_GroupIDs"]
                    self.assertEqual(counts.shape, (2000, len(groups)))
                    self.assertEqual(len(np.unique(groups)), len(groups))
                    np.testing.assert_array_equal(counts.sum(axis=1), len(groups))
                    np.testing.assert_array_equal(additional[dataset + "_GroupIDs"], groups)
                    self.assertFalse(np.array_equal(counts, codec_counts))
                    self.assertEqual(hashlib.sha256(np.ascontiguousarray(counts).tobytes()).hexdigest(), comparison["master_count_array_sha256"])
                    self.assertEqual(hashlib.sha256(np.ascontiguousarray(codec_counts).tobytes()).hexdigest(), comparison["package_count_array_sha256"])

    def test_q20_switching_and_accuracy_intervals_from_scores(self):
        """Rebuild the forest-plot endpoints without using the analysis module."""
        _, entries, fields = registry_file(PACKAGE_ROOT)
        target_file = PACKAGE_ROOT / "data" / "figure_inputs" / "figure6_q20.csv"
        with target_file.open(newline="", encoding="utf-8-sig") as stream:
            targets = list(csv.DictReader(stream))
        self.assertEqual(len(targets), 16)
        observed = {}
        with np.load(PACKAGE_ROOT / "data" / "bootstrap_draws.npz", allow_pickle=False) as saved_draws:
            for entry in entries:
                dataset = entry[fields["dataset"]]
                task = entry[fields["task"]]
                model = entry[fields["model"]]
                with np.load(PACKAGE_ROOT / entry[fields["numpyfile"]], allow_pickle=False) as arrays:
                    scores = arrays["Scores"]
                    truth = arrays["TruthIndex"]
                    levels = np.flatnonzero((arrays["LevelsCodec"] == "jpeg") & (arrays["LevelsSetting"] == 20))
                    self.assertEqual(len(levels), 1)
                    level = levels[0]
                    if entry[fields["tasktype"]] == "biomarker":
                        predictions = (scores[:, 1, :] >= float(arrays["Threshold"])).astype(int)
                    else:
                        predictions = scores.argmax(axis=1)
                    reference = predictions[:, 0]
                    original_correct = reference == truth
                    compressed_correct = predictions[:, level] == truth
                    values = np.column_stack([
                        predictions[:, level] != reference,
                        compressed_correct.astype(int) - original_correct.astype(int),
                        original_correct,
                    ]).astype(float)
                    group_order = saved_draws[f"{dataset}_GroupIDs"].astype(str)
                    lookup = {group: index for index, group in enumerate(group_order)}
                    indices = np.asarray([lookup[group] for group in arrays["GroupID"]], dtype=int)
                    counts = saved_draws[f"{dataset}_Counts"].astype(float)
                    sizes = np.bincount(indices, minlength=len(group_order)).astype(float)
                    sums = np.vstack([
                        np.bincount(indices, weights=values[:, column], minlength=len(group_order))
                        for column in range(3)
                    ]).T
                    denominator = counts @ sizes
                    self.assertTrue(np.all(denominator > 0))
                    replicates = (counts @ sums) / denominator[:, None]
                    result = np.vstack([values.mean(axis=0), replicates])
                    observed.setdefault((dataset, task, model), []).append(result)
        for target in targets:
            key = tuple(target[name] for name in ("Dataset", "Task", "Model"))
            self.assertEqual(len(observed[key]), 3)
            mean = np.mean(np.stack(observed[key]), axis=0)
            limits = np.quantile(mean[1:], [.025, .975], axis=0, method="linear")
            for index, metric in enumerate(("SwitchRate", "AccuracyChange")):
                actual = np.asarray([mean[0, index], limits[0, index], limits[1, index]]) * 100
                expected = np.asarray([float(target[metric + component]) for component in ("Estimate", "Lower", "Upper")])
                np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, err_msg=f"{key}: {metric}")
        published = PACKAGE_ROOT / "reference" / "tables" / "table2_jpeg_q20.csv"
        with published.open(newline="", encoding="utf-8-sig") as stream:
            table = list(csv.DictReader(stream))
        tasks = {
            "OCTDL / seven classes": ("OCTDL", "seven_class"),
            "Kermany / four classes": ("Kermany_native4", "native_four_class"),
            "OLIVES / DRT/ME": ("OLIVES_replication", "drt_me"),
            "OLIVES / IRF": ("OLIVES_replication", "fluid_irf"),
            "OLIVES / FAVF": ("OLIVES_replication", "fully_attached_vitreous_face"),
            "OLIVES / IRHRF": ("OLIVES_replication", "ir_hrf"),
            "OLIVES / PAVF": ("OLIVES_replication", "partially_attached_vitreous_face"),
        }
        models = {"ResNet-18": "resnet18", "ResNet-50": "resnet50", "MobileNetV2": "mobilenetv2"}
        self.assertEqual(len(table), 16)
        for row in table:
            dataset, task = tasks[row["Cohort / task"]]
            key = (dataset, task, models[row["Model"]])
            mean = np.mean(np.stack(observed[key]), axis=0)
            limits = np.quantile(mean[1:], [.025, .975], axis=0, method="linear")
            for column, index in (("Reference accuracy (%)", 2), ("Q20 switched (%)", 0), ("Accuracy change (pp)", 1)):
                actual = np.asarray([mean[0, index], limits[0, index], limits[1, index]]) * 100
                expected = np.asarray([float(number) for number in re.findall(r"[+-]?\d+(?:\.\d+)?", row[column].replace("\u2212", "-"))])
                self.assertEqual(len(expected), 3)
                np.testing.assert_allclose(actual, expected, atol=.005000001, rtol=0, err_msg=f"{key}: {column}")

    def test_python_help_after_relocation(self):
        entries = [PACKAGE_ROOT / "reproduce.py", PACKAGE_ROOT / "python" / "reproduce.py"]
        entry = next((path for path in entries if path.exists()), None)
        self.assertIsNotNone(entry, "A reproduce.py command-line entrypoint is required.")
        with tempfile.TemporaryDirectory(prefix="oct-reproduction-") as folder:
            relocated = Path(folder) / "package with spaces"
            shutil.copytree(PACKAGE_ROOT, relocated, ignore=shutil.ignore_patterns("__pycache__", ".git", ".venv", "results", "_results", "checkpoints", "study_paths.json"))
            working = Path(folder) / "unrelated working directory"
            working.mkdir()
            command = [sys.executable, str(relocated / entry.relative_to(PACKAGE_ROOT)), "--help"]
            result = subprocess.run(command, cwd=working, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("usage", result.stdout.lower())
            self.assertEqual(list(working.iterdir()), [], "The help command wrote to its unrelated working directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    args, test_arguments = parser.parse_known_args()
    PACKAGE_ROOT = args.package_root.resolve()
    unittest.main(argv=[sys.argv[0], *test_arguments])
