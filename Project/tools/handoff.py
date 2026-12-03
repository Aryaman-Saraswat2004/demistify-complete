#!/usr/bin/env python3
"""Installation-only controller; compatible with the macOS Python 3.9 bootstrap.

Configuration is parsed as data. Generated state stays inside Project.
No system installation, privilege escalation, or arbitrary process termination.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
STATE = APP / "_runtime"
LOGS = APP / "logs"
PY = APP / "venv/bin/python"
FRONT = APP / "frontend_app"


class HandoffError(Exception):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def private_dirs():
    os.umask(0o077)
    for path in (STATE, LOGS):
        if path.is_symlink():
            raise HandoffError("A private state folder is a symbolic link.")
        path.mkdir(exist_ok=True)
        path.chmod(0o700)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.chmod(0o600)
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def environment():
    # Avoid ambient service credentials, NODE_OPTIONS, PYTHONPATH, pip registry
    # overrides, and inherited tuning values changing an independent install.
    allowed = ("PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL",
               "SYSTEMROOT", "SSL_CERT_FILE", "SSL_CERT_DIR")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
                "HF_HOME": str(STATE / "huggingface"),
                "NLTK_DATA": str(STATE / "nltk_data"),
                "PIP_CACHE_DIR": str(STATE / "pip_cache"),
                "PIP_CONFIG_FILE": os.devnull,
                "npm_config_cache": str(STATE / "npm_cache"),
                "npm_config_userconfig": str(STATE / "npm-user.conf"),
                "npm_config_globalconfig": str(STATE / "npm-global.conf"),
                "NEXT_TELEMETRY_DISABLED": "1", "CI": "1",
                "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath",
                "GIT_CONFIG_VALUE_0": os.devnull,
                "SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": "",
                "OPENROUTER_API_KEY": "", "ALLOWED_ORIGINS": "http://localhost:3000"})
    return env


def run(command, logname, cwd=APP, env=None):
    print("Running " + logname + " (private details: logs/" + logname + ".log)", flush=True)
    with (LOGS / (logname + ".log")).open("w") as out:
        try:
            result = subprocess.run([str(x) for x in command], cwd=cwd,
                                    env=env or environment(), stdout=out, stderr=subprocess.STDOUT)
        except OSError:
            raise HandoffError(logname + " could not start. See Study/06-demo-and-troubleshooting.md.")
    if result.returncode:
        raise HandoffError(logname + " failed. Inspect its private local log; do not share raw logs.")


def verify(pristine=False):
    manifest = ROOT / "MANIFEST.sha256"
    if manifest.is_symlink() or not manifest.is_file():
        raise HandoffError("Missing file manifest. Copy the complete original folder.")
    entries = {}
    directories = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise HandoffError("Invalid line in MANIFEST.sha256.")
        checksum, name = match.groups()
        rel = Path(name)
        if (rel.is_absolute() or ".." in rel.parts or not rel.parts
                or name != rel.as_posix() or "\\" in name or ":" in name
                or name == manifest.name or name in entries):
            raise HandoffError("Invalid or repeated path in MANIFEST.sha256.")
        entries[name] = checksum
        directories.update(parent.as_posix() for parent in rel.parents)
    if not entries:
        raise HandoffError("MANIFEST.sha256 contains no shipped files.")

    runtime_dirs = {"Project/_runtime", "Project/logs", "Project/venv",
                    "Project/vectorstore", "Project/frontend_app/.next",
                    "Project/frontend_app/node_modules"}
    generated_files = {"Project/.env", "Project/frontend_app/.env.local",
                       "Project/frontend_app/next-env.d.ts",
                       "Project/frontend_app/tsconfig.tsbuildinfo"}
    seen = set()

    def cannot_walk(error):
        raise HandoffError("A folder could not be read.") from error

    for base, folders, files in os.walk(ROOT, onerror=cannot_walk):
        for child in folders[:]:
            path = Path(base, child)
            name = path.relative_to(ROOT).as_posix()
            if path.is_symlink():
                raise HandoffError("Unexpected symbolic link: " + name)
            if not pristine and name in runtime_dirs:
                folders.remove(child)
            elif pristine and name not in directories:
                raise HandoffError("Unexpected folder in original copy: " + name)
        for child in files:
            path = Path(base, child)
            name = path.relative_to(ROOT).as_posix()
            if path.is_symlink() or not path.is_file():
                raise HandoffError("Expected ordinary file: " + name)
            if path == manifest:
                continue
            if name in entries:
                if digest(path) != entries[name]:
                    raise HandoffError("Integrity failure: " + name)
                seen.add(name)
            elif pristine or (name not in generated_files and child != ".DS_Store"):
                raise HandoffError("Unexpected package file: " + name)
    missing = set(entries).difference(seen)
    if missing:
        raise HandoffError("Missing shipped file: " + min(missing))
    print("PASS: all " + str(len(entries)) + " listed files match SHA-256.")


def platform_check():
    if sys.platform != "darwin":
        raise HandoffError("This installer supports macOS only.")
    cpu = platform.machine()
    minimum = {"arm64": 14, "x86_64": 15}.get(cpu)
    if minimum is None:
        raise HandoffError("Unsupported CPU architecture.")
    version = platform.mac_ver()[0]
    if not version or int(version.split(".")[0]) < minimum:
        raise HandoffError("Pinned native wheels require macOS " + str(minimum) + "+ on " + cpu + ".")
    if subprocess.run(["/usr/sbin/sysctl", "-in", "sysctl.proc_translated"],
                      capture_output=True, text=True).stdout.strip() == "1":
        raise HandoffError("Open a native Terminal, with Open using Rosetta unchecked, and retry.")
    print("PASS: macOS " + version + ", " + cpu + ". Intel runtime and other OS releases remain unverified.")


def python_candidate():
    paths = [shutil.which("python3.11"),
             "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11",
             "/opt/homebrew/bin/python3.11", "/usr/local/bin/python3.11"]
    for path in paths:
        if not path or not Path(path).exists():
            continue
        probe = subprocess.run([path, "-I", "-c", "import sys,platform,json; print(json.dumps([list(sys.version_info[:2]),platform.machine()]))"],
                               capture_output=True, text=True, env=environment())
        try:
            version, cpu = json.loads(probe.stdout)
        except ValueError:
            continue
        if version == [3, 11] and cpu == platform.machine():
            return path
    raise HandoffError("Install native Python 3.11 with your permission (Study/05-install-and-operate.md), then rerun. Nothing was installed system-wide.")


def node_check():
    node = shutil.which("node")
    npm = shutil.which("npm")
    if not node or not npm:
        raise HandoffError("Install Node.js 22 or 24 LTS yourself from nodejs.org, then reopen Terminal and rerun.")
    result = subprocess.run([node, "-p", "JSON.stringify([process.versions.node,process.arch])"],
                            capture_output=True, text=True, env=environment())
    try:
        version, cpu = json.loads(result.stdout)
    except ValueError:
        raise HandoffError("Node.js did not start correctly.")
    if int(version.split(".")[0]) not in (22, 24) or cpu != {"arm64": "arm64", "x86_64": "x64"}[platform.machine()]:
        raise HandoffError("Use native Node.js 22 or 24 LTS; Next's locked minimum is 20.9.0. Other versions were not tested.")
    return npm, version


def network_check():
    for url in ("https://pypi.org/simple/", "https://registry.npmjs.org/next", "https://huggingface.co"):
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                if response.status != 200:
                    raise OSError()
        except Exception:
            raise HandoffError("Network/TLS check failed for " + url + ". See Study/06-demo-and-troubleshooting.md. TLS verification stays enabled.")
    print("PASS: dependency and model hosts reachable (individual downloads can still fail).")


def config_files():
    for template, target in ((APP / ".env.example", APP / ".env"),
                             (FRONT / ".env.local.example", FRONT / ".env.local")):
        if target.is_symlink():
            raise HandoffError("A private configuration path is a symbolic link.")
        if not target.exists():
            with target.open("x") as out:
                out.write(template.read_text())
        target.chmod(0o600)


def parse_config(path):
    if not path.is_file() or path.is_symlink():
        raise HandoffError("Configuration missing. Run install.command.")
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or key in values:
            raise HandoffError("Configuration syntax invalid; use one KEY=value per line. No values have been printed.")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def configuration():
    back, front = parse_config(APP / ".env"), parse_config(FRONT / ".env.local")
    if back.get("SUPABASE_URL") or back.get("SUPABASE_SERVICE_ROLE_KEY"):
        raise HandoffError("Leave both Supabase variables blank. This handoff keeps synchronization disabled.")
    if back.get("ALLOWED_ORIGINS", "") not in ("", "http://localhost:3000") or front.get("NEXT_PUBLIC_BACKEND_URL") != "http://localhost:8000":
        raise HandoffError("Use the supplied localhost URL and CORS values.")
    pk, sk = front.get("NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY", ""), front.get("CLERK_SECRET_KEY", "")
    valid = pk.startswith("pk_test_") and sk.startswith("sk_test_") and len(sk) > 20
    try:
        domain = base64.b64decode(pk[len("pk_test_"):] + "===").decode()
        valid = valid and domain.endswith("$") and "." in domain
    except Exception:
        valid = False
    if not valid:
        raise HandoffError("ACTION NEEDED: create YOUR Clerk development application, then edit Project/frontend_app/.env.local privately. Follow Study/05-install-and-operate.md and rerun install.command. Keys are never requested in Terminal.")
    return back, front


def busy(port):
    for address in ("127.0.0.1", "::1"):
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        with socket.socket(family) as sock:
            sock.settimeout(0.3)
            if sock.connect_ex((address, port)) == 0:
                return True
    return False


def control(record, stop_request=False):
    port = record.get("control_port")
    nonce = record.get("nonce")
    if not isinstance(port, int) or not 0 < port < 65536 or not isinstance(nonce, str) or len(nonce) < 20:
        return False
    try:
        request = urllib.request.Request("http://127.0.0.1:" + str(port) + ("/stop" if stop_request else "/"),
                                        headers={"X-Demistify-Control-Token": nonce},
                                        method="POST" if stop_request else "GET")
        with urllib.request.urlopen(request, timeout=2) as response:
            result = json.load(response)
        return result == {"service": "Demistify handoff supervisor", "nonce": nonce}
    except Exception:
        return False


def owned(record):
    return control(record)


def records():
    return read_json(STATE / "processes.json")


def refuse_running():
    if any(owned(rec) for rec in records().values()):
        raise HandoffError("This package is running. Run stop.command before installing or rebuilding.")


def backend_probe():
    run([PY, APP / "tools/runtime_probe.py", "--offline"], "runtime-probe")


def install(dependencies_only=False):
    verify()
    platform_check()
    refuse_running()
    if shutil.disk_usage(ROOT).free < 6 * 1024 ** 3:
        raise HandoffError("Keep at least 6 GiB free for dependencies, model and build; free space and rerun.")
    candidate = python_candidate()
    npm, nodeversion = node_check()
    config_files()
    checkpoint = read_json(STATE / "checkpoints.json")
    key = digest(APP / "requirements.txt") + platform.machine() + str(APP)
    if not PY.exists():
        network_check()
        run([candidate, "-m", "venv", APP / "venv"], "create-venv")
        checkpoint.pop("python", None)
    # venv scripts contain absolute paths: a moved installation must be rebuilt.
    probe = subprocess.run([str(PY), "-c", "import sys; print(sys.prefix)"],
                           capture_output=True, text=True, env=environment())
    if probe.returncode or Path(probe.stdout.strip()) != APP / "venv":
        raise HandoffError("Virtual environment belongs to another location. Copy the complete original folder to its permanent local location and install there.")
    if checkpoint.get("python") != key:
        network_check()
        run([PY, "-m", "pip", "install", "--only-binary=:all:", "--disable-pip-version-check", "-r", APP / "requirements.txt"], "python-install")
        run([PY, "-m", "pip", "check"], "pip-check")
        checkpoint["python"] = key
        write_json(STATE / "checkpoints.json", checkpoint)
    else:
        print("Python dependency checkpoint reused; no reinstall.")
        run([PY, "-m", "pip", "check"], "pip-check")
    nodekey = digest(FRONT / "package-lock.json") + platform.machine() + nodeversion
    if checkpoint.get("node") != nodekey or not (FRONT / "node_modules/next/package.json").is_file():
        network_check()
        # All dependency lifecycle hooks disabled. Native binaries come from the
        # lockfile's optional platform packages; no unreviewed postinstall runs.
        run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], "npm-ci", FRONT)
        checkpoint["node"] = nodekey
        write_json(STATE / "checkpoints.json", checkpoint)
    else:
        print("Node lockfile checkpoint reused; no reinstall.")
    run([PY, APP / "tools/runtime_probe.py"], "model-and-imports")
    checkpoint["resources"] = "verified"
    write_json(STATE / "checkpoints.json", checkpoint)
    if dependencies_only:
        print("PASS: dependency setup. Clerk configuration, build and browser acceptance remain pending.")
        return
    build()
    start()


def build():
    configuration()
    npm, _ = node_check()
    run([PY, "-m", "pip", "check"], "pip-check")
    backend_probe()
    key = hashlib.sha256((FRONT / ".env.local").read_bytes() + (APP / ".env").read_bytes()
                         + (ROOT / "MANIFEST.sha256").read_bytes()).hexdigest()
    checkpoint = read_json(STATE / "checkpoints.json")
    if checkpoint.get("build") != key or not (FRONT / ".next/BUILD_ID").is_file():
        run([FRONT / "node_modules/.bin/tsc", "--noEmit", "--incremental", "false"], "typecheck", FRONT)
        run([npm, "run", "build", "--", "--webpack"], "frontend-build", FRONT)
        checkpoint["build"] = key
        write_json(STATE / "checkpoints.json", checkpoint)
    else:
        print("Frontend build checkpoint reused.")


def ready(timeout=180):
    end = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/", timeout=3) as response:
                backend = json.load(response)
            with urllib.request.urlopen("http://localhost:3000/", timeout=5) as response:
                frontend = response.read().decode()
            if backend == {"status": "ok", "service": "Demistify Backend"} and "Demistify" in frontend:
                print("PASS: backend identity and frontend HTTP readiness at http://localhost:3000.")
                print("NOT VERIFIED here: Clerk sign-in, browser upload, and optional OpenRouter. Follow Study/06-demo-and-troubleshooting.md.")
                return
        except Exception:
            pass
        if time.monotonic() >= end:
            raise HandoffError("Readiness timed out. Run diagnose.command and inspect private service logs.")
        time.sleep(2)


def start():
    verify()
    platform_check()
    configuration()
    current = records()
    if current and all(owned(current.get(name, {})) for name in ("backend", "frontend")):
        ready(10)
        print("This package is already running; no duplicate services started.")
        return
    if busy(8000) or busy(3000):
        raise HandoffError("Port 8000 or 3000 is occupied. No existing process was stopped. Close its own Terminal or application, or stop this package first.")
    build()
    env = environment()
    back, _ = configuration()
    backend_env = dict(env, OPENROUTER_API_KEY=back.get("OPENROUTER_API_KEY", ""))
    commands = {"backend": ([str(PY), "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000", "--no-access-log"], APP),
                "frontend": ([shutil.which("npm"), "run", "start", "--", "--hostname", "127.0.0.1", "--port", "3000"], FRONT)}
    started = {}
    try:
        for name, (command, cwd) in commands.items():
            nonce = uuid.uuid4().hex
            log = (LOGS / (name + ".log")).open("a")
            control_file = STATE / (name + ".control.json")
            proc = subprocess.Popen([sys.executable, "-B", str(APP / "tools/supervisor.py"), nonce, str(control_file), *command],
                                    cwd=cwd, env=backend_env if name == "backend" else env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
            deadline = time.monotonic() + 10
            record = {}
            while time.monotonic() < deadline:
                record = read_json(control_file)
                if record.get("nonce") == nonce and owned(record):
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
            if record.get("nonce") != nonce or not owned(record):
                raise HandoffError("A service exited during launch. Check its private log.")
            record["service_port"] = 8000 if name == "backend" else 3000
            started[name] = record
            write_json(STATE / "processes.json", started)
        ready()
    except BaseException:
        stop()
        raise
    subprocess.run(["/usr/bin/open", "http://localhost:3000"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop():
    current = records()
    refused = False
    for name, record in current.items():
        if owned(record):
            if not control(record, stop_request=True):
                refused = True
            print("Stop requested for this package's " + name + ".")
        else:
            refused = True
            print("REFUSED: process identity changed for " + name + "; no signal sent.")
    until = time.monotonic() + 20
    def still_running():
        return any(owned(r) or (r.get("service_port") in (8000, 3000) and busy(r["service_port"])) for r in current.values())
    while still_running() and time.monotonic() < until:
        time.sleep(0.25)
    if still_running() or refused:
        raise HandoffError("Some processes could not be safely stopped. Run diagnose.command; no forced termination performed.")
    if (STATE / "processes.json").exists():
        (STATE / "processes.json").unlink()
    print("PASS: owned supervisors stopped, or no recorded services were running.")


def diagnose():
    problems = 0
    for label, action in (("package integrity", verify), ("OS/CPU", platform_check),
                          ("Python prerequisite", python_candidate), ("Node prerequisite", node_check),
                          ("local configuration", configuration)):
        try:
            action()
            print("PASS: " + label)
        except Exception as exc:
            problems += 1
            print("FAIL: " + label + ": " + (str(exc) if isinstance(exc, HandoffError) else type(exc).__name__))
    for port in (8000, 3000):
        print("INFO: port " + str(port) + (" listening" if busy(port) else " available"))
    for name, record in records().items():
        print("INFO: " + name + (" owned supervisor active" if owned(record) else " stale/unowned record; will not terminate"))
    if PY.exists():
        try:
            backend_probe()
            print("PASS: offline model, native imports and tokenizer probe")
        except HandoffError:
            problems += 1
            print("FAIL: offline resource probe. Inspect logs/runtime-probe.log privately.")
    else:
        print("NOT VERIFIED: backend dependencies/resources; install not yet completed.")
    print("NOT VERIFIED: Clerk account acceptance and OpenRouter availability. No credentials or log contents printed.")
    if problems:
        raise HandoffError("Diagnosis found setup work remaining. Follow Study/06-demo-and-troubleshooting.md.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("install", "start", "stop", "verify", "diagnose"))
    parser.add_argument("--dependencies-only", action="store_true")
    parser.add_argument("--pristine", action="store_true", help="verify that only shipped files are present")
    args = parser.parse_args()
    if args.pristine and args.action != "verify":
        parser.error("--pristine applies to verify")
    try:
        if args.action == "verify":
            verify(pristine=args.pristine)
            return 0
        if sys.platform != "darwin":
            raise HandoffError("The runtime controller supports macOS. File verification is available on other platforms.")
        import fcntl
        private_dirs()
        with (STATE / "controller.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise HandoffError("Another installer/launcher/diagnosis is active. Wait for it to finish.")
            if args.action == "install":
                install(args.dependencies_only)
            else:
                {"start": start, "stop": stop, "diagnose": diagnose}[args.action]()
        return 0
    except HandoffError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Rerun install.command to resume completed checkpoints.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Never expose values from a configuration/parser exception.
        print("Installation controller stopped (" + type(exc).__name__ + "). Run diagnose.command.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
