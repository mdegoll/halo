"""Run two-record Apex assertions in an authenticated scratch org."""

import json
import os
import subprocess


def run_apex(lab, script):
    file = lab.work / "check.apex"
    file.write_text(script)
    run = subprocess.run(
        ["sf", "apex", "run", "--target-org", lab.alias, "--file", str(file), "--json"],
        cwd=lab.work,
        env={**os.environ, "SF_DISABLE_LOG_FILE": "true"},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    reply = json.loads(run.stdout)
    if (
        run.returncode == 0
        and reply["status"] == 0
        and reply["result"]["compiled"] is True
        and reply["result"]["success"] is True
    ):
        return "passed"
    if run.returncode == 1 and reply.get("name") == "executeRuntimeFailure":
        for label in ("Subsidiary value", "Parent value"):
            if "System.AssertException: Assertion Failed: " + label + ":" in reply.get("message", ""):
                return label + " mismatch"
    raise RuntimeError("Apex execution failed outside the two value assertions")
