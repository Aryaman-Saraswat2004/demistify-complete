# Start here • Demistify

Demistify takes a question about code and documentation and returns a map of related passages. Each concept leads back to text you can inspect. This folder contains the application, its tests, training examples, a small sample project and two printable guides. You can study everything with a file browser, a text editor and a PDF reader.

## Choose a reading path

| If you want to… | Start with | Then open |
| --- | --- | --- |
| Understand what the application does | [Project guide PDF](Study/Demistify-Project-Guide.pdf) | [System map and API contract](Study/01-project-and-architecture.md) |
| Trace an implementation | [Source walkthrough](Study/02-source-walkthrough.md) | [FastAPI entry](Project/main.py) and [dashboard](Project/frontend_app/src/app/dashboard/page.tsx) |
| Understand the ML | [Retrieval and machine learning](Study/03-ml-and-retrieval.md) | [Encoder](Project/core/models.py), [retriever](Project/core/retriever.py) and [labeled prompts](Project/data/dataset.jsonl) |
| Prepare for an interview | [Interview workbook PDF](Study/Demistify-Interview-Workbook.pdf) | [Editable questions, worked answers and study plan](Study/04-interview-guide.md) |
| Rehearse a demo | [LendingDesk sample](Demo/README.md) | [Walkthrough, expected results and troubleshooting](Study/06-demo-and-troubleshooting.md) |
| Install on a Mac or modify the code | [Installation and operation](Study/05-install-and-operate.md) | [Application working directory](Project/README.md) |
| Review what was checked | [Verification and source scope](Study/07-verification-and-scope.md) | [Third-party notices](Study/Third-party-notices.md) |

The numbered Markdown chapters are editable and link directly into the adjacent source tree. The PDF project guide renders the diagrams for readers whose Markdown viewer does not support Mermaid. The four loose files under [Demo/LendingDesk](Demo/LendingDesk) are the contents of the small ZIP accepted by the application.

## Verify the copy

Keep the whole folder together. From its root, before installing or editing anything, run the following in Terminal with Python 3 available. It checks the listed SHA-256 values and reports extra or missing files. [Manifest](MANIFEST.sha256) · [Verifier source](Project/tools/handoff.py)

```sh
python3 -I -B Project/tools/handoff.py verify --pristine
```

For an independent comparison of listed files on macOS, use `shasum -a 256 -c MANIFEST.sha256`. The manifest covers the delivered content except for itself. An independently supplied digest of the manifest can establish that you have the intended snapshot.

## When you are ready to run it

Copy the entire folder from the portable drive to a permanent folder on a native local filesystem. Read [installation and operation](Study/05-install-and-operate.md) before starting the installer. The shell commands in the guide work when ExFAT has dropped executable bits. The optional [Control Center](Project/scripts/control_center.sh) is the original development menu. The five launchers inside `Project/` manage the installation workflow.

Use your own Clerk development application for browser sign-in. A local demonstration can show retrieval and the graph with the OpenRouter field empty. If you enable explanations, the dashboard can send selected passages to the provider when it receives a graph. Use the supplied fictional demo for a first run.
