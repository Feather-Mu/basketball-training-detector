"""Prepare the pinned, optional CoMotion source checkout without downloading models."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def main() -> None:
    """Clone a pinned upstream and apply the documented integration patch safely."""
    root = Path(__file__).resolve().parents[1]
    metadata_root = root / "third_party" / "comotion"
    metadata = json.loads((metadata_root / "upstream.json").read_text(encoding="utf-8"))
    checkout = root / "external" / "comotion"
    patch = metadata_root / metadata["patch"]
    if not checkout.exists():
        subprocess.run(["git", "clone", "--no-checkout", metadata["repository"], str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", metadata["commit"]], check=True)
    elif not (checkout / ".git").exists():
        raise SystemExit(f"Refusing to overwrite a non-Git directory: {checkout}")
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != metadata["commit"]:
        raise SystemExit(f"CoMotion version differs from the pinned commit: {actual}")
    reverse = subprocess.run(["git", "-C", str(checkout), "apply", "--reverse", "--check", str(patch)],
                             capture_output=True)
    if reverse.returncode == 0:
        print(f"CoMotion integration is already applied: {checkout}")
        return
    changes = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True)
    if changes.strip():
        raise SystemExit("CoMotion contains unrecognized local changes; no files were overwritten.")
    subprocess.run(["git", "-C", str(checkout), "apply", "--check", str(patch)], check=True)
    subprocess.run(["git", "-C", str(checkout), "apply", str(patch)], check=True)
    print(f"CoMotion source prepared at {checkout}. Obtain checkpoints and SMPL separately under their licenses.")


if __name__ == "__main__":
    main()
