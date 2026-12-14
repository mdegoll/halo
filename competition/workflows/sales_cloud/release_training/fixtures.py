"""Salesforce release treatment sources and their independent training and development families."""

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = ("asset_inspection", "event_briefing", "case_dispatch", "product_listing", "account_service", "task_followup")
DEVELOPMENT = ("dispatch_address", "catalog_note")
VERSIONS = ("current", "alternate")


class Fixture:
    def __init__(self, family):
        if family not in (*TRAIN, *DEVELOPMENT):
            raise ValueError(f"Unknown release workflow: {family}")
        folder = HERE / "cases" / family
        self.spec = json.loads((folder / "spec.json").read_text())
        self.family = family
        self.seed = (folder / "seed.apex").read_text()
        self.preview = (folder / "preview.apex").read_text()
        (writer,) = sorted(set(folder.glob("*.apex")) - {folder / "seed.apex", folder / "preview.apex"})
        self.name = writer.name
        current = writer.read_text()
        self.lines = {}
        for key in ("entry", "binding", "writer", "rule"):
            matches = [i for i, line in enumerate(current.splitlines(), 1) if self.spec[key] in line]
            if len(matches) != 1:
                raise ValueError(f"{family}: {key} must cite exactly one source line")
            self.lines[key] = matches[0]
        old, new = (self.spec["edit"][k] for k in ("old", "new"))
        if current.count(old) != 1 or old not in current.splitlines()[self.lines["rule"] - 1] or old == new:
            raise ValueError(f"{family}: the treatment change must edit the cited rule")
        self.sources = {"current": current, "alternate": current.replace(old, new)}
        s = self.spec
        if len({s[k] for k in ("initial", *VERSIONS)}) != 3 or not all(
            isinstance(s[k], str) for k in ("initial", *VERSIONS)
        ):
            raise ValueError(f"{family}: require three distinct observable string values")
        if (
            not s["inputs"]
            or s["field"] in s["inputs"]
            or not all(
                re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", component)
                for path in (s["object"], s["field"], *s["inputs"])
                for component in path.split(".")
            )
        ):
            raise ValueError(f"{family}: invalid observation fields")

    def provenance(self):
        files = {"seed.apex": self.seed, "preview.apex": self.preview, **self.sources}
        return {key: hashlib.sha256(value.encode()).hexdigest() for key, value in files.items()}
