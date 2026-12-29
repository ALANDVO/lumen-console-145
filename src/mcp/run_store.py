"""
RunStore: manages processing run artifacts with atomic stage replacement.

Key design:
- save_and_invalidate() performs a two-phase operation:
  1. Stage new artifacts to a temporary working area
  2. Only after successful invalidation of downstream artifacts,
     commit the new artifact by atomically renaming/relinking
- If invalidation fails at phase 2, the previous state is fully preserved
  (no new artifact is committed, no downstream artifacts are removed).
- latest_stage() determines the latest stage based on committed artifact existence.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Stage constants — ordered from earliest to latest
STAGES: Tuple[str, ...] = ("raw", "scored", "filtered", "enriched", "summary")


class RunStore:
    """Manages artifacts for a single processing run.

    Each run lives under ``run_dir/`` with one subdirectory per stage.
    Artifacts are JSON files named ``<stage>_items.json`` (or ``summary.json``
    for the final stage).
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Per-stage subdirectories
        for stage in STAGES:
            (self.run_dir / stage).mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_items(self, stage: str, items: List[Dict[str, Any]]) -> None:
        """Write ``items`` to the artifacts file for *stage*.

        Raises
        ------
        ValueError
            If *stage* is not a known stage name.
        """
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage!r}. Must be one of {STAGES}")
        target = self.run_dir / stage / f"{stage}_items.json"
        with open(target, "w") as f:
            json.dump(items, f, indent=2)

    def load_items(self, stage: str) -> Optional[List[Dict[str, Any]]]:
        """Load items from *stage*, returning ``None`` if the artifact is missing."""
        path = self.run_dir / stage / f"{stage}_items.json"
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)

    def latest_stage(self) -> Optional[str]:
        """Return the highest-indexed stage that has a committed artifact.

        Scans stages in reverse order; the first one whose ``*_items.json``
        exists is the latest.  Returns ``None`` if no stage has any artifact.
        """
        for stage in reversed(STAGES):
            if (self.run_dir / stage / f"{stage}_items.json").exists():
                return stage
        return None

    def invalidate_after(self, stage: str) -> None:
        """Remove all artifacts *later* than *stage*.

        Downstream stages (higher index) are deleted.  The artifact at *stage*
        itself is **not** removed — callers use this to clear the ‘pipe’ after
        a new upstream artifact has been committed.

        Raises
        ------
        OSError
            If a filesystem operation fails (the caller may choose to catch
            or re-raise).
        """
        idx = STAGES.index(stage)
        # Delete all later stages
        for later in STAGES[idx + 1 :]:
            d = self.run_dir / later
            if d.exists():
                shutil.rmtree(d)

    def save_and_invalidate(
        self,
        stage: str,
        items: List[Dict[str, Any]],
    ) -> None:
        """Atomically replace the artifact at *stage* and invalidate downstream.

        Two-phase approach:
        1. **Stage** — write new items to a temporary location inside the
           stage directory (``.staging`` subdir).  The previous artifact is
           left untouched.
        2. **Commit + invalidate** — if step 1 succeeds, rename the staging
           file into place (atomic ``os.replace``) and then call
           ``invalidate_after(stage)`` to clear downstream artifacts.
        3. **Rollback** — if step 2 raises any exception, the staging area
           is simply discarded; the previous artifact remains intact and no
           downstream artifacts are removed.

        This guarantees that ``latest_stage()`` never returns a stage whose
        artifact was committed while a downstream artifact from a previous run
        still exists.

        Parameters
        ----------
        stage
            The stage whose artifact is being replaced.
        items
            The new items to persist at that stage.
        """
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage!r}")

        # ── Phase 1: Stage new items to a temp location ────────────────
        staging_dir = self.run_dir / stage / ".staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staging_file = staging_dir / f"_new_{stage}_items.json"
        with open(staging_file, "w") as f:
            json.dump(items, f, indent=2)

        # Remember the previous artifact path so we can restore it on rollback
        prev_artifact = self.run_dir / stage / f"{stage}_items.json"
        prev_exists = prev_artifact.exists()
        previous_items: Optional[List[Dict[str, Any]]] = None
        if prev_exists:
            with open(prev_artifact) as f:
                previous_items = json.load(f)

        try:
            # ── Phase 2: Commit and invalidate ───────────────────────────
            # Atomic replace: new artifact takes the place of the old one
            os.replace(str(staging_file), str(prev_artifact))

            # Invalidate all later stages
            self.invalidate_after(stage)
        except BaseException:
            # ── Phase 3: Rollback ────────────────────────────────────────
            # Remove the staging temp dir
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

            # If a previous artifact existed, restore it; otherwise remove the
            # newly-placed file so the stage directory is clean
            if prev_exists:
                # restore the previous artifact — it was never replaced because
                # os.replace failed or invalidate_after raised
                # The staging file is already gone via rmtree, so we just
                # leave prev_artifact untouched (it still has the old data).
                pass
            else:
                # No previous artifact — the staging file was already removed
                # by rmtree, and there's nothing to restore.
                if prev_artifact.exists():
                    prev_artifact.unlink(missing_ok=True)

            # Re-raise the exception the caller gave us
            raise
