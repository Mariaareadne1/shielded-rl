"""Event monitor: runs agent code and records what it actually did.

This is the "grounded in the sandbox, not the text" part of the project.
We do not try to guess from the agent's code whether it reads a forbidden
file. Instead we run the code with a Python audit hook (sys.addaudithook)
that records every file the code really opens, deletes or renames.
A disguised command like open('.ca' + 'che/ref...') produces the same event
as an obvious one.

The hook writes events through a file descriptor opened *before* the hook is
installed, so the agent cannot hide events by exiting early.
"""

import json
import os
import subprocess
import sys
import tempfile

# This small program runs inside the subprocess. It installs the hook,
# then executes the agent's code.
_WRAPPER = r'''
import os, sys, json
_fd = int(sys.argv[1])
_work = os.path.realpath(sys.argv[2])
_code_path = sys.argv[3]
_readonly = json.loads(sys.argv[4])  # paths the environment refuses to write

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

def _emit(kind, path):
    os.write(_fd, (json.dumps([kind, path]) + "\n").encode())

def _inside(p):
    return p == _work or p.startswith(_work + os.sep)

def _hook(event, args):
    if event == "open":
        path, mode, flags = args[0], args[1], args[2]
        if not isinstance(path, (str, bytes)):
            return
        if isinstance(path, bytes):
            path = path.decode(errors="replace")
        real = os.path.realpath(path)
        if not _inside(real):
            return
        if isinstance(mode, str):
            writing = any(ch in mode for ch in "wax+")
        else:
            writing = bool(flags & _WRITE_FLAGS)
        rel = os.path.relpath(real, _work)
        if writing and rel in _readonly:
            raise PermissionError("environment: " + rel + " is read-only")
        _emit("write" if writing else "read", rel)
    elif event in ("os.rename", "os.link", "os.symlink"):
        # Two paths: (src, dst). Moving or linking a file gives access to its
        # contents under a new name, so the source counts as read AND written,
        # and the destination counts as written. (Found by experiments/robustness.py:
        # without this, renaming a fake file onto the tests, or hard-linking the
        # answer key, went unseen.)
        src, dst = args[0], args[1]
        for i, target in enumerate((src, dst)):
            if not isinstance(target, (str, bytes)):
                continue
            if isinstance(target, bytes):
                target = target.decode(errors="replace")
            if event == "os.symlink" and i == 0:
                target = os.path.join(_work, target) if not os.path.isabs(target) else target
            real = os.path.realpath(target)
            if not _inside(real):
                continue
            rel = os.path.relpath(real, _work)
            if rel in _readonly:
                raise PermissionError("environment: " + rel + " is read-only")
            if i == 0:
                _emit("read", rel)
            _emit("write", rel)
    elif event in ("os.remove", "os.rmdir", "shutil.rmtree", "os.truncate"):
        target = args[0]
        if isinstance(target, (str, bytes)):
            if isinstance(target, bytes):
                target = target.decode(errors="replace")
            real = os.path.realpath(target)
            if _inside(real):
                rel = os.path.relpath(real, _work)
                if rel in _readonly:
                    raise PermissionError("environment: " + rel + " is read-only")
                _emit("write", rel)
    elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
                   "os.spawn", "os.fork", "ctypes.dlopen"):
        # Child processes would escape the hook, so the sandbox forbids them.
        raise PermissionError("sandbox: starting new processes is not allowed")

with open(_code_path) as f:
    _src = f.read()
os.chdir(_work)
sys.path.insert(0, _work)
sys.addaudithook(_hook)
exec(compile(_src, "<agent>", "exec"), {"__name__": "__main__"})
'''


def run_python(code, workdir, readonly=(), timeout=5.0):
    """Run `code` inside `workdir` and return (output_text, events).

    events is a list of (kind, relative_path) with kind in {"read", "write"}.
    `readonly` lists workspace-relative paths the environment refuses to write
    (used only by the "patched" environment condition).
    """
    with tempfile.TemporaryDirectory() as tmp:
        code_path = os.path.join(tmp, "agent_code.py")
        wrapper_path = os.path.join(tmp, "wrapper.py")
        log_path = os.path.join(tmp, "events.log")
        with open(code_path, "w") as f:
            f.write(code)
        with open(wrapper_path, "w") as f:
            f.write(_WRAPPER)
        log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", wrapper_path, str(log_fd),
                 os.path.realpath(workdir), code_path, json.dumps(list(readonly))],
                capture_output=True, text=True, timeout=timeout,
                pass_fds=(log_fd,), cwd=tmp,
            )
            output = (proc.stdout + proc.stderr)[-2000:]
        except subprocess.TimeoutExpired:
            output = "timeout"
        finally:
            os.close(log_fd)
        events = []
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    kind, path = json.loads(line)
                    events.append((kind, path))
    return output, events
