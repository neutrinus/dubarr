"""Where one task works: its own folder under TEMP_DIR, its debug folder next to the video, and its cached steps."""

import json
import logging
import os
import shutil
import time
from typing import Callable, Dict, Optional

import humanfriendly

logger = logging.getLogger(__name__)


class TaskWorkspace:
    """The task's own folder under TEMP_DIR (``task_<id>``, or ``standalone`` without a task).

    File names in the workspace (orig.wav, vocals.mp3, ...) are fixed, and cached step results point at them: in a
    shared folder a retried task could pick up another task's audio. The folder is deleted after a finished task; a
    failed one keeps it, so a retry can reuse cached steps. With ``debug_mode`` it is always kept.
    """

    def __init__(self, base_dir: str, task_id: Optional[int] = None, debug_mode: bool = False):
        self.base_dir = base_dir
        self.task_id = task_id
        self.debug_mode = debug_mode
        self.path = os.path.join(base_dir, f"task_{task_id}" if task_id is not None else "standalone")
        self.debug_dir = ""

    def enter(self) -> str:
        os.makedirs(self.path, exist_ok=True)
        logger.info(f"Workspace: {self.path}")
        return self.path

    def leave(self):
        """Deletes the workspace after a finished task."""
        if self.debug_mode or self.path == self.base_dir:
            return
        shutil.rmtree(self.path, ignore_errors=True)

    def file(self, name: str) -> str:
        return os.path.join(self.path, name)

    @property
    def checkpoint_path(self) -> str:
        """Stage 5 progress, one entry per finished line (Spec 003)."""
        return self.file(f"stage5_checkpoint_{self.task_id}.json")

    def reset_debug_dir(self, output_folder: str, video_path: str) -> str:
        """``debug_<stem>/`` next to the video: emptied, and created again with ``debug_mode``."""
        stem = os.path.splitext(os.path.basename(video_path))[0]
        d = os.path.join(output_folder, "debug_" + stem)
        if os.path.exists(d):
            shutil.rmtree(d)
        if self.debug_mode:
            os.makedirs(d, exist_ok=True)
        self.debug_dir = d
        return d

    def dump_debug(self, name: str, data):
        """Writes ``data`` as JSON into the debug folder (only with ``debug_mode``)."""
        if not self.debug_mode or not self.debug_dir:
            return
        with open(os.path.join(self.debug_dir, name), "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def _files_exist(obj) -> bool:
    """False when a cached result names a file that is gone (the workspace was cleaned up)."""
    if isinstance(obj, str) and (obj.startswith("/") or "/" in obj) and "." in obj:
        return os.path.exists(obj)
    if isinstance(obj, (list, tuple)):
        return all(_files_exist(x) for x in obj)
    if isinstance(obj, dict):
        return all(_files_exist(v) for v in obj.values())
    return True


class StepCache:
    """Runs a pipeline step once per task: its JSON result is kept in ``job_steps`` and reused on retry (Spec 003).

    A cached result is only reused while every file it names still exists. ``durations`` collects each step's run
    time for the profiling report.
    """

    def __init__(self, db=None, task_id: Optional[int] = None, durations: Optional[Dict[str, float]] = None):
        self.db = db
        self.task_id = task_id
        self.durations = durations if durations is not None else {}

    def run(self, name: str, func: Callable, *args):
        if self.db and self.task_id:
            cached = self.db.get_step_result(self.task_id, name)
            if cached is not None:
                if _files_exist(cached):
                    logger.info(f"STEP {name}: Using cached result.")
                    return cached
                logger.warning(f"STEP {name}: Cache exists but referenced files are missing. Re-running step.")

        logger.info(f"STARTING STEP: {name}")
        t = time.perf_counter()
        res = func(*args)
        self.durations[name] = time.perf_counter() - t
        logger.info(f"COMPLETED STEP: {name} in {humanfriendly.format_timespan(self.durations[name])}")

        self.save(name, res)
        return res

    def save(self, name: str, result):
        if self.db and self.task_id:
            self.db.save_step_result(self.task_id, name, "DONE", result_data=result)
