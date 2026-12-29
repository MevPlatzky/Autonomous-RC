"""Run the whole test suite faster: every test file in its own pytest process, several at a time.

python scripts/run_tests.py            all tests
python scripts/run_tests.py tests/unit --jobs 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
NO_TESTS_COLLECTED = 5
TIMED_OUT = -1


def find_files(paths: list[str]) -> list[Path]:
    """Test files, integration tests and big files first, because they usually take longest."""
    files: set[Path] = set()
    for text in paths:
        path = (ROOT / text).resolve()
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files.update(path.rglob("test_*.py"), path.rglob("*_test.py"))
        else:
            raise FileNotFoundError(f"No such test file or folder: {text}")
    return sorted(files, key=lambda f: ("integration" not in f.parts, -f.stat().st_size, str(f)))


def stop_with_children(process: subprocess.Popen) -> None:
    """Some tests start a process of their own, and it must not stay behind."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
    process.kill()
    process.wait()


def run_file(path: Path, limit: float) -> tuple[Path, int, str, float]:
    """Run one test file. After `limit` seconds it is stopped, and the output shows where every thread was waiting."""
    start = time.perf_counter()
    # The output goes to a file: a pipe would stay open as long as a forgotten child process holds it.
    with tempfile.TemporaryFile() as log:
        # No shared cache: the processes would overwrite each other's list of failed tests.
        process = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-v", "--tb=short", "-p", "no:cacheprovider",
             "-o", f"faulthandler_timeout={limit * 0.8:.1f}", str(path)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            code = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            stop_with_children(process)
            code = TIMED_OUT
        except BaseException:
            stop_with_children(process)
            raise
        log.seek(0)
        output = log.read().decode("utf-8", errors="replace")
    return path, code, output, time.perf_counter() - start


def report_failure(name: str, code: int, output: str) -> None:
    reason = "stopped, it took too long" if code == TIMED_OUT else f"exit code {code}"
    # The names of the tests that passed only hide the problem.
    text = "\n".join(line.rstrip() for line in output.splitlines() if not re.search(r" (PASSED|SKIPPED)\b.*%\]", line))
    print(f"\n=== {name} ({reason})\n{text}", flush=True)
    if os.environ.get("GITHUB_ACTIONS") == "true":  # also show it on the page of the run
        text = re.sub(r'  File "[^"]*(site-packages|<frozen)[^\n]*\n?', "", text)
        note = text[-3500:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print(f"::error title={name} ({reason})::{note}", flush=True)


def count_results(output: str) -> dict[str, int]:
    """Numbers of the last summary line, for example '3 passed, 1 skipped in 2.0s'."""
    lines = [line for line in output.splitlines() if re.search(r"\d+ \w+.* in [\d.]+s", line)]
    return {name: int(n) for n, name in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)", lines[-1])} if lines else {}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="*", default=["tests"], help="Test files or folders (default: tests).")
    # Some tests check real-time speed, so most of the processor stays free.
    p.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 4)), help="Files at the same time.")
    p.add_argument("--timeout", type=float, default=300, help="Most seconds for one file (default: 300).")
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs must be at least 1")
    if args.timeout <= 0:
        p.error("--timeout must be above 0")
    try:
        files = find_files(args.paths)
    except FileNotFoundError as exc:
        p.error(str(exc))
    start = time.perf_counter()
    totals: dict[str, int] = {}
    failed: list[str] = []
    slowest: list[tuple[float, str]] = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for job in as_completed([pool.submit(run_file, f, args.timeout) for f in files]):
            path, code, output, seconds = job.result()
            name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
            slowest.append((seconds, name))
            for key, n in count_results(output).items():
                totals[key] = totals.get(key, 0) + n
            if code not in (0, NO_TESTS_COLLECTED):
                failed.append(name)
                report_failure(name, code, output)
    for seconds, name in sorted(slowest, reverse=True)[:3]:
        print(f"{seconds:6.1f} s  {name}")
    summary = ", ".join(f"{n} {key}" for key, n in totals.items()) or "no tests ran"
    print(f"{summary} in {len(files)} files, {time.perf_counter() - start:.0f} s with {args.jobs} jobs")
    if failed:
        print("FAILED: " + ", ".join(sorted(failed)))
    return 1 if failed or not totals else 0


if __name__ == "__main__":
    raise SystemExit(main())
