# Install and operate a local copy

You can read the entire project without an account or installation. When you want to run it, copy the complete handover folder to its permanent location on the Mac's internal disk or another native macOS filesystem such as APFS. Keep the original folder as your reference. The installer creates a virtual environment, a model cache and private configuration at the location you choose. A virtual environment contains path-specific launchers and native libraries.

## Verify the folder you received

Open a terminal at the top-level folder containing `Project`, `Demo`, `Study` and `MANIFEST.sha256`. Run the check before installation. This command reads the files and works even if the drive lost Unix executable bits.

```sh
bash Project/verify.command --pristine
```

The expected result is a PASS with the number of listed files. This checks SHA-256, paths, missing and additional files, and symbolic links. The manifest covers every shipped file except itself. To check the manifest against an independently supplied digest on macOS, use `shasum -a 256 MANIFEST.sha256`. On a computer with Python 3.9 or newer, the read-only check can also run as `python3 -I -B Project/tools/handoff.py verify --pristine`. On Windows, use `py -3 -I -B Project/tools/handoff.py verify --pristine` when the Python launcher is available. [Verifier and controller](../Project/tools/handoff.py)

Finder may add a `.DS_Store` when browsing a copy. The pristine check reports any such addition. Once you have verified the original contents and installed locally, use `bash Project/verify.command` to check the shipped files while allowing the installer's generated state and Finder's `.DS_Store`.

**Executable permissions.** ExFAT carries the file contents but cannot reliably preserve Unix executable bits or virtual-environment symlinks. The shell launchers can be invoked explicitly with `bash`. For Finder double-click and the optional project launchers, run the following once from the handover root **on the native filesystem copy**. These commands restore the owner's execute bit on the Finder launchers, Control Center and readiness script.

```sh
chmod u+x "DEMISTIFY CONTROL CENTER.command" Project/*.command
chmod u+x Project/scripts/*.command Project/scripts/control_center.sh
chmod u+x Project/scripts/readiness_check.py
```

For a macOS script-approval prompt, review the verified script before using the system's per-file approval option. A managed Mac may require its administrator's policy. [Installation entry point](../Project/install.command)

## Runtime prerequisites

| Requirement | What the installer checks |
| --- | --- |
| Operating system | Native macOS. Apple Silicon requires macOS 14 or newer. Intel requires macOS 15 or newer. A Rosetta-translated process is rejected. |
| Python | Native CPython 3.11 with `venv` and pip. The pinned native wheels determine compatibility. |
| JavaScript runtime | Native Node.js major 22 or 24 with npm. npm installs the provided lockfile. |
| Disk and ports | At least 6 GiB free before installation. Services use local ports 3000 and 8000. |
| Account | A Clerk development application for the interactive browser session. |

The platform floors are checks in the installer. Other macOS versions above those floors, Intel machines, other operating systems and particular runtime combinations require their own validation. Use a Python distribution or version manager supplying native 3.11 and a native Node distribution for the Mac. The controller leaves system-wide installation to you. Reopen Terminal after adding either tool. [Python for macOS](https://www.python.org/downloads/macos/) · [Node.js downloads](https://nodejs.org/en/download) · [Application pins](../Project/requirements.txt) · [Frontend lockfile](../Project/frontend_app/package-lock.json)

Initial setup requires internet access to PyPI and its file host, the npm registry, Hugging Face model distribution and the NLTK data host. The frontend build fetches Geist fonts through Next.js. Browser authentication needs your Clerk instance. The controller's network preflight checks three hosts. Later resource and build steps also have to succeed. [Model loader](../Project/core/models.py) · [NLTK and model probe](../Project/tools/runtime_probe.py) · [Frontend layout](../Project/frontend_app/src/app/layout.tsx)

## Prepare dependencies and private configuration

From the root of the **local working copy**, run the first phase. Keeping setup in two phases lets you check the model before creating a browser account.

```sh
bash Project/install.command --dependencies-only
```

The controller checks the manifest and platform, copies missing templates to their local configuration paths, creates `Project/venv/`, installs the pinned Python requirements from binary wheels, runs `pip check`, and runs `npm ci --ignore-scripts`. It fetches tokenizer data and the ONNX model, imports the native libraries, encodes two texts and checks for 384-dimensional unit vectors. It also checks the token limit on split text. A second run reuses completed dependency checkpoints. Run it again after restoring connectivity if a download is interrupted. [Controller](../Project/tools/handoff.py) · [Runtime probe](../Project/tools/runtime_probe.py)

Open `Project/frontend_app/.env.local` in a plain-text editor. Finder shows hidden files with Command–Shift–period. Create your own Clerk application, select its development instance, enable a sign-in method you can complete, and copy the matching publishable and secret keys from its API keys page. Keep the backend URL at the supplied value. Only the publishable key belongs in a `NEXT_PUBLIC_` field. [Clerk Dashboard](https://dashboard.clerk.com/) · [Clerk environment variables](https://clerk.com/docs/guides/development/clerk-environment-variables) · [Frontend template](../Project/frontend_app/.env.local.example)

```dotenv
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=
CLERK_SECRET_KEY=
```

Edit the corresponding keys in your private file. Keep the tracked example blank. The controller checks the local development key format. Your browser sign-in confirms the pair belongs to a usable account. If your instance restricts domains or sign-in methods, allow the development flow for `http://localhost:3000`.

**Backend configuration.** In `Project/.env`, leave `ALLOWED_ORIGINS` blank to select `http://localhost:3000`, or enter that exact origin. Keep both Supabase fields blank for this installer. Local retrieval and graph construction work with an empty `OPENROUTER_API_KEY`. [Backend template](../Project/.env.example)

**Optional explanations.** To enable live summaries, create a key in your own OpenRouter account and enter it privately in `Project/.env`. Graph display can automatically prefetch explanations. For a cache miss, the service may receive up to ten selected source passages in a concept prompt. Use material you can send to the provider. Key limits, model availability and account credits affect success. Restart the local services after changing the key. [OpenRouter key settings](https://openrouter.ai/keys) · [API authentication](https://openrouter.ai/docs/api_reference/authentication) · [Explanation path](../Project/core/explainer.py)

**Optional storage in a development copy.** The source supports syncing index and metadata objects to a Supabase Storage bucket named `faiss-indexes`. A maintainer exploring that integration supplies their own project's URL and server-side service-role credential under the two names in the backend template and provisions the private bucket in that project. This can transfer passage text and filenames as well as index vectors. The managed installer deliberately uses local storage and rejects configured Supabase fields. Keep privileged keys out of the frontend. Evaluate API authorization before exposing any instance. [Storage client](../Project/core/supabase.py) · [Index synchronization](../Project/core/embedding.py) · [Supabase key types](https://supabase.com/docs/guides/getting-started/api-keys)

## Launch, confirm and stop

Run the complete installer once you have saved your keys. After the first successful installation use the start and stop commands for ordinary sessions.

```sh
bash Project/install.command
```

It typechecks the frontend, builds the production application with webpack and starts two loopback services. HTTP readiness requires the backend identity and a Demistify frontend page. Open `http://localhost:3000`, complete your own sign-in, open the dashboard, then follow the sample upload and query walkthrough. This browser exercise verifies your credentials, the upload workflow and rendering on your machine. [Demo and acceptance](06-demo-and-troubleshooting.md)

```sh
bash Project/stop.command
bash Project/start.command
```

The supervisor uses a private local control record to identify the services started by this copy. Start refuses occupied ports. Stop requests termination through the associated supervisors. Stopping leaves your index and configuration available for the next session. After editing credentials, stop the services and start again so the frontend can rebuild with the changed configuration. [Start](../Project/start.command) · [Stop](../Project/stop.command) · [Supervisor](../Project/tools/supervisor.py)

## Where local state lives

| Path inside Project | Contents |
| --- | --- |
| `.env` and `frontend_app/.env.local` | Your private service configuration. |
| `venv/` and `frontend_app/node_modules/` | Platform-specific dependencies. |
| `frontend_app/.next/` | Generated frontend output with build-time public configuration. |
| `_runtime/` | Model, tokenizer, NLTK and package caches, installation checkpoints and service-control records. |
| `logs/` | Local diagnostic and service logs. Filenames, paths and account identifiers can appear here. |
| `vectorstore/` | Per-user indexes and passage metadata. Successful explanations can also be cached here. |

For a new machine or a move to a different directory, begin with the clean delivered folder in its permanent location and install there. Retain an installed copy privately if you need its configuration or indexed material.

## Working on the source

Keep the manifest for the delivered snapshot. Its hash checks detect intentional edits as well as accidental ones. For development, create a separate native-filesystem copy and run dependency setup there before changing tracked files. With your private Clerk configuration in place, start the backend in one terminal in `Project`. The paths below reuse the model and NLTK resources installed for this working copy.

```sh
export HF_HOME="$PWD/_runtime/huggingface"
export NLTK_DATA="$PWD/_runtime/nltk_data"
venv/bin/python -B -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal in `Project/frontend_app`, run `npm run dev -- --hostname 127.0.0.1 --port 3000`. Open the same localhost URL. Stop these foreground processes with Control-C in their respective terminals. Keep the managed launcher stopped while these ports are in use. The developer route reads your configuration directly and allows edits to app files. [Backend entry](../Project/main.py) · [Frontend scripts](../Project/frontend_app/package.json)
