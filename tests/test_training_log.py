import os
from pathlib import Path
import selectors
import subprocess
import sys


def test_nested_worker_streams_progress_before_exit_and_keeps_errors(tmp_path):
    # The worker waits for stdin, so receiving its progress proves live delivery.
    worker = "import sys; print('step 1', end='\\r'); input(); sys.stderr.write('failed\\n'); sys.exit(7)"
    inner = (
        "from pathlib import Path\nimport sys\nfrom src.training_log import logged_worker\n"
        f"with logged_worker([sys.executable, '-c', {worker!r}], Path('train.log'), cwd='.'):\n    pass"
    )
    outer = (
        "from pathlib import Path\nimport sys\nfrom src.training_log import logged_worker\n"
        f"with logged_worker([sys.executable, '-c', {inner!r}], Path('stage.log'), cwd='.'):\n    pass"
    )
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    p = subprocess.Popen([sys.executable, "-c", outer], cwd=tmp_path, env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(p.stdout, selectors.EVENT_READ)
            assert selector.select(timeout=10)
        assert os.read(p.stdout.fileno(), 7) == b"step 1\r"
        for name in ("train.log", "stage.log"):
            assert (tmp_path/name).read_bytes() == b"step 1\r"
        output, _ = p.communicate(b"\n", timeout=10)
        assert p.returncode and b"failed\n" in output and b"code 7" in output
        assert (tmp_path/"train.log").read_bytes() == b"step 1\rfailed\n"
        assert b"code 7" in (tmp_path/"stage.log").read_bytes()
    finally:
        if p.poll() is None:
            p.kill()
        p.communicate()
