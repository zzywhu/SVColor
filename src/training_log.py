"""Stream worker output to both the CLI and its persistent stage log."""
from contextlib import contextmanager
import os
import subprocess
import sys


@contextmanager
def logged_worker(command, log_path, *, cwd, env=None, stop_timeout=15):
    """Yield the started worker for PID bookkeeping, then stream until it exits."""
    env = dict(os.environ if env is None else env, PYTHONUNBUFFERED="1")
    with log_path.open("wb") as log:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        try:
            yield child
            terminal = sys.stdout.buffer
            # read1 also forwards native progress updates terminated with CR only.
            while chunk := child.stdout.read1(65536):
                log.write(chunk)
                log.flush()
                if terminal is not None:
                    try:
                        terminal.write(chunk)
                        terminal.flush()
                    except BrokenPipeError:
                        terminal = None
            code = child.wait()
            if code:
                raise RuntimeError(f"Worker exited with code {code}. See {log_path}")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=stop_timeout)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            child.stdout.close()
