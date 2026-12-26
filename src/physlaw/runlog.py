"""Runs many jobs in parallel and keeps every finished one in a log that can be continued.

The first line of the log is the plan of the experiment. Every other line is one finished job.
"""

import json
import os
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

Job = tuple[list, tuple]  # its name in the log, and the arguments of the work


def run(
    jobs: list[Job], work: Callable[..., list], failed: Callable[..., list], processes: int, log: str
) -> None:
    """Adds the jobs that are not in the log yet, one line each. A lost process loses one job.

    `failed` gets the arguments of such a job and the error, and returns its rows.
    """
    done = _lines(log)[1]
    waiting = [j for j in jobs if json.dumps(j[0]) not in done]
    with open(log, "a") as out:

        def save(job: Job, rows: list) -> None:
            line = {"job": job[0], "rows": rows}
            print(json.dumps(line, allow_nan=False), file=out, flush=True)

        while waiting:
            running: dict[Future, Job] = {}
            suspects = []
            pool = ProcessPoolExecutor(processes)
            try:
                while (waiting or running) and not suspects:
                    try:
                        while waiting and len(running) < processes:
                            running[pool.submit(work, *waiting[0][1])] = waiting[0]
                            waiting.pop(0)
                    except BrokenProcessPool:
                        pass  # the running jobs below report it
                    for f in wait(running, return_when=FIRST_COMPLETED).done:
                        job = running.pop(f)
                        try:
                            save(job, f.result())
                        except BrokenProcessPool:
                            suspects.append(job)
                if suspects:
                    for f, job in running.items():
                        try:
                            save(job, f.result())
                        except BrokenProcessPool:
                            suspects.append(job)
            finally:
                pool.shutdown(cancel_futures=True)
            for job in suspects:  # one of them ended the process: alone, it shows which
                with ProcessPoolExecutor(1) as alone:
                    try:
                        rows = alone.submit(work, *job[1]).result()
                    except BrokenProcessPool as err:
                        rows = failed(*job[1], err)
                save(job, rows)


def _lines(log: str) -> tuple[dict, dict[str, list]]:
    """The plan of a log, and the rows of every finished job. ValueError if it is not a log."""
    try:
        with open(log) as f:
            head, *lines = [json.loads(line) for line in f if line.endswith("\n")]
        found = {json.dumps(line["job"]): line["rows"] for line in lines}
        plan = head["plan"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise ValueError(f"{log} is not a log of this command") from err
    if len(found) < len(lines):
        raise ValueError(f"{log} holds a run twice")
    return plan, found


def start(log: str, plan: dict) -> None:
    """Starts a log with its plan, or checks that it belongs to the same plan."""
    if not os.path.exists(log):
        with open(log, "x") as f:
            print(json.dumps({"plan": plan}), file=f)
        return
    if _lines(log)[0] != json.loads(json.dumps(plan)):
        raise ValueError(f"{log} belongs to another experiment; choose another name")
    with open(log, "rb+") as f:  # a crash can leave half a line at the end
        f.truncate(f.read().rfind(b"\n") + 1)


def finished(log: str, keys: list[list]) -> list:
    """The rows of these jobs, in this order. ValueError when the log holds others or fewer."""
    found = _lines(log)[1]
    wanted = [json.dumps(k) for k in keys]
    if set(wanted) != set(found):
        raise ValueError(f"{log} is not finished: {len(set(wanted) - set(found))} runs are missing")
    return [row for key in wanted for row in found[key]]


def plan_of(log: str) -> dict:
    return _lines(log)[0]
