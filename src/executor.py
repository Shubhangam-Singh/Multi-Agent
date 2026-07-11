# src/executor.py
import os
import subprocess
import sys
import uuid
from pathlib import Path

TIMEOUT_S = 60

# First-layer safety: block obviously dangerous operations.
# This is NOT real sandboxing (see interview note in the guide) — the production
# answer is Docker with --network=none and a read-only mount.
BANNED = (
    "os.system", "subprocess", "shutil.rmtree", "requests", "urllib",
    "socket", "eval(", "exec(", "__import__", "open('/", 'open("/',
    "os.remove", "os.rmdir", "pathlib.Path('/", 'pathlib.Path("/',
    # --- hardened additions (approved deviation, see NOTES.md) ---
    "os.popen", "os.spawn", "os.fork", "os.kill", "ctypes", "multiprocessing",
    "importlib", "ftplib", "smtplib", "telnetlib", "webbrowser", "pip.",
    "sys.modules", "globals(", "input(", "os.environ", "os.getenv",
    "environ[", "../", "..\\",
)

# Second-layer safety: even if the blocklist above is bypassed (e.g. via
# getattr(os, "envi" + "ron") obfuscation), generated code must not be able
# to read our API keys. subprocess.run inherits the FULL parent environment
# by default, which would otherwise leak GEMINI_API_KEY/DEEPSEEK_API_KEY
# straight into LLM-written code. We pass an explicit allowlisted env
# instead — defense in depth, not just a longer blocklist.
_SAFE_ENV_KEYS = (
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC",
    "TEMP", "TMP", "USERPROFILE", "USERNAME", "APPDATA", "LOCALAPPDATA",
    "HOMEDRIVE", "HOMEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "COMPUTERNAME",
)


def _restricted_env() -> dict:
    return {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV_KEYS}


def run_code(code: str, run_dir: str) -> dict:
    """Execute python inside run_dir. Returns {status, stdout, stderr}."""
    for pattern in BANNED:
        if pattern in code:
            return {"status": "error", "stdout": "",
                    "stderr": f"Blocked dangerous pattern: {pattern}"}

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    script = run_path / f"cell_{uuid.uuid4().hex[:8]}.py"
    script.write_text(code, encoding="utf-8")

    try:
        proc = subprocess.run(
            [sys.executable, script.name],
            cwd=run_dir,                 # relative paths resolve inside run_dir
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            env=_restricted_env(),
        )
        status = "ok" if proc.returncode == 0 else "error"
        return {
            "status": status,
            "stdout": proc.stdout[-8000:],   # cap so we don't blow the context
            "stderr": proc.stderr[-4000:],
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "stdout": "",
                "stderr": f"Timed out after {TIMEOUT_S}s"}
