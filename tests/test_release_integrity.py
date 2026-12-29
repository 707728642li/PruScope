from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_audit_module():
    path = ROOT / "tools/audit_metrics.py"
    spec = importlib.util.spec_from_file_location("audit_metrics", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MetricAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = load_audit_module()

    def test_valid_fixture_matches_expected(self):
        rows = self.audit.load_rows(ROOT / "examples/synthetic_metric_audit/predictions.csv")
        actual = self.audit.summarize(rows)
        expected = json.loads(
            (ROOT / "examples/synthetic_metric_audit/expected_summary.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual([], self.audit._compare(expected, actual))

    def test_invalid_fixture_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "must equal reference_count"):
            self.audit.load_rows(ROOT / "examples/synthetic_metric_audit/invalid_predictions.csv")

    def test_cli_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "summary.json"
            output.write_text("existing\n", encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/audit_metrics.py"),
                    "--input",
                    str(ROOT / "examples/synthetic_metric_audit/predictions.csv"),
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(2, completed.returncode)
            self.assertIn("refusing to overwrite", completed.stderr)


class MetadataTests(unittest.TestCase):
    def test_project_only_attribution(self):
        self.assertFalse((ROOT / "AUTHORS.md").exists())
        metadata = (ROOT / "release/project_metadata.yml").read_text(encoding="utf-8")
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertNotRegex(metadata, r"(?im)^\s*(?:maintainers|authors|contacts?)\s*:")
        self.assertNotRegex(
            metadata + "\n" + citation,
            r"(?im)^[ \t-]*(?:given-names|family-names|affiliation|email|orcid|corresponding|preferred-citation)\s*:",
        )
        # Keep the software citation usable without a list of individuals.
        self.assertEqual(
            re.findall(r"(?m)^authors:\n((?:[ \t]+[^\n]+\n?)+)", citation),
            ["  - name: PruScope\n"],
        )

    def test_public_repository_description(self):
        # Catch old visibility labels in prose as well as machine-readable status fields.
        outdated = re.compile(
            r"private[\s_-]+(?:github[\s_-]+)?review(?:er)?(?=[\s_-]|$)"
            r"|reviewer[\s_-]+candidate\b|private[\s_-]+lightweight[\s_-]+repository",
            re.IGNORECASE,
        )
        for name in ("LICENSE", "CITATION.cff", "release/project_metadata.yml", "**/*.md"):
            for path in ROOT.glob(name):
                with self.subTest(file=path.relative_to(ROOT)):
                    self.assertNotRegex(path.read_text(encoding="utf-8"), outdated)

    def test_metadata_and_citation_version_align(self):
        metadata = (ROOT / "release/project_metadata.yml").read_text(encoding="utf-8")
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("public_version: 1.0.0-rc.1", metadata)
        self.assertIn("version: 1.0.0-rc.1", citation)
        repository = 'https://github.com/707728642li/PruScope'
        self.assertIn(repository, metadata)
        self.assertIn(repository, citation)
        self.assertIn("release_tag: null", metadata)
        self.assertIn("code_spdx: null", metadata)

    def test_homepage_artwork_and_publication_asset_boundary(self):
        artwork = ROOT / "docs/assets/pruscope_model_workflow.png"
        self.assertTrue(artwork.is_file())
        self.assertFalse((ROOT / "paper").exists())

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        image_reference = 'src="docs/assets/pruscope_model_workflow.png"'
        self.assertIn(image_reference, readme)
        self.assertLess(readme.index(image_reference), readme.index("## Why PruScope"))


if __name__ == "__main__":
    unittest.main()
