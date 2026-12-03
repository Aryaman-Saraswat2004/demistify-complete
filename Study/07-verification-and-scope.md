# Verification and source scope

This chapter describes the delivered source, what its evidence establishes, and how to repeat the checks in a separate working copy. Keep the transfer copy pristine for future comparisons.

## What the source contains

The accepted application has 82 tracked files. The handover keeps 81 corresponding paths under `Project/`. Sixty are byte-identical, and 21 were adapted for this distribution. The one omission is `phase1_hygiene.sh`, a one-time private Git history and remote-rewrite procedure. It has no application, installation or data-processing role. All frontend and backend modules, the 12 original test modules, five frontend SVG assets, both environment examples, the Python requirements, npm manifests, the classifier trainer and its labeled JSONL are represented. Runtime entry points, HTTP contracts, algorithms, dependency versions and the training data are preserved.

The personal footer was removed from the landing page. The optional Finder wrapper and its matching path assertion now resolve `Project/`. The demo manifest identifies the new synthetic corpus. The ignore list covers the standalone launcher's runtime state and logs. The short documents at the original entry points link to the maintained handbook and keep the Control Center and project doctor usable. Five architecture decision summaries retain the [design choices and revisit conditions](../Project/docs/project/decisions/README.md).

The folder adds a macOS installation and service controller, a verifier, new study material and a fictional demo. Previous installation tools were adapted to this folder structure. The source tree is browsable without downloading the encoder, NLTK data, npm dependencies or Python wheels. Local indexes, explanation caches, private configuration, installed libraries, compiled output, historical operator instructions and version-control history are excluded. A new installation creates its own state. [Source walkthrough](02-source-walkthrough.md) · [Installation](05-install-and-operate.md)

## Results for this handover

Verification used a disposable Apple Silicon working copy with native Python 3.11.15 and Node 24.13.0. Its Python libraries, Node modules and public model resources were copied into the test environment. All 20 direct Python pins matched. All 157 installed npm packages matched their lockfile versions, with 50 optional platform packages absent. No private account credentials were used.

| Check | Result and scope |
| --- | --- |
| Application tests | **PASS** · 368 discovered, 366 passed, two skipped, zero failures. The skips cover Linux-only telemetry and a check requiring a Git-tracked distribution. |
| Launcher and integrity tests | **PASS** · All 11 passed. Coverage includes manifest tampering, missing files, private configuration handling, occupied ports and stopping the controller's own test process. |
| Native runtime | **PASS** · Dependency consistency, native imports, both NLTK resources, actual 384-dimensional unit vectors and the 512-token limit were checked. |
| Public demo | **PASS** · Four files produced 18 chunks. The same renewal question yielded five concepts in each explicit intent mode. The second namespace stayed empty. An uncached, keyless summary returned 503. |
| Other inputs and supervised path | **PASS** · Markdown, text-bearing PDF and pasted text were indexed. The supplied trainer fit a 384-feature classifier on 748 examples. Automatic intent produced a graph. Clearing that disposable index returned its count to zero. This measures execution only. |
| Frontend | **PASS with warnings** · TypeScript and the production webpack build succeeded using synthetic configuration. No authenticated browser session was exercised. |
| Full project doctor | **25 PASS, one warning, three skips, zero failures.** The legacy rebuild script accepts Python 3.10 despite a dependency's 3.11 floor. Three checks rely on a Git index. A separate handover screen inspected the actual files. |

Next.js reported its deprecated middleware filename convention and an Edge Runtime warning about a Node API in the Next/Clerk import chain. Webpack also warned about serialization of a large cache string. These warnings were retained for maintainers; the tested build emitted its pages. The legacy development helpers and the managed five-launcher workflow use different service lifecycles. Use the install chapter when choosing between them.

Counts for the sample describe one run on an empty index. Returned groups and labels can change with content, intent or runtime. Results produced through FastAPI's in-process test client exercise the real indexing and retrieval path while bypassing the browser and Clerk. The disposable fitted classifier, indexes and test output are excluded from the delivery.

## Repeating a check

Begin with the untouched copy and the manifest check in [Start here](../START_HERE.md). For runtime checks, use an installed development copy. Set the local resource paths shown below and run the commands from `Project/`. The Python suite uses standard-library unittest. The launcher suite additionally exercises private test fixtures and local supervisor ownership. The full doctor checks the runtime and invokes the application tests.

```sh
export HF_HOME="$PWD/_runtime/huggingface"
export NLTK_DATA="$PWD/_runtime/nltk_data"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENROUTER_API_KEY= SUPABASE_URL= SUPABASE_SERVICE_ROLE_KEY=
venv/bin/python -B -m unittest discover -s tests -v
venv/bin/python -I -B -m unittest discover -s tools -p test_handoff.py -v
venv/bin/python -B tools/runtime_probe.py --offline
venv/bin/python -B tools/demo_smoke.py
venv/bin/python -B scripts/project_doctor.py --full
```

For TypeScript, run `./node_modules/.bin/tsc --noEmit --incremental false` inside `Project/frontend_app/` after installing. For a configured production build run `npm run build -- --webpack`. The `lint` package script invokes `next lint`, which the locked version does not supply. The unchanged layout imports the two Geist faces through Next's Google Fonts integration. A clean production build can require public font downloads. [Frontend layout](../Project/frontend_app/src/app/layout.tsx)

## Evidence from the earlier installer

The earlier installation package recorded a native Apple Silicon run with Python 3.11.15 and Node 24.13.0. Its clean-copy application suite ran 368 tests with four skips, and its launcher suite passed ten tests. Its TypeScript and webpack checks passed with synthetic configuration. It also recorded a frontend HTTP readiness timeout using synthetic Clerk configuration. Those results describe the earlier installation package. They provide no evidence of successful recipient sign-in or live provider access.

## Acceptance on another computer

Fresh dependency installation with this adapted controller on a recipient machine, live Clerk sign-in, live OpenRouter generation, remote Supabase synchronization, Intel runtime and Windows/Linux operation were **NOT TESTED** in this handover. A recipient installation must exercise fresh dependency resolution, native library loading, a real Clerk development session, the browser-to-API flow and restart on that computer. A live OpenRouter response requires the recipient's optional key. Supabase synchronization has its own infrastructure requirements and is disabled by the supplied installer. The current tests provide no labeled retrieval-quality score, generative accuracy measure, scalability benchmark or production-security certification. [Acceptance walkthrough](06-demo-and-troubleshooting.md)
