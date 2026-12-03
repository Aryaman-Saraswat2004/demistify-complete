# Demistify application

Demistify searches a collection of code and documents and presents the retrieved passages as a query-specific concept map. The frontend uses Next.js and Clerk. The FastAPI backend parses files, embeds passages locally, indexes normalized vectors in FAISS, ranks matches and returns a graph that links its concepts back to excerpts.

Start reading at the backend entry point and follow a file upload into the retrieval pipeline. The dashboard owns the corresponding browser state. [Backend entry](main.py) · [Upload routes](routers/upload.py) · [Query routes](routers/query.py) · [Dashboard](frontend_app/src/app/dashboard/page.tsx)

The root guide and editable study chapters are one level above this directory. They cover source navigation, architecture, machine learning, interview practice, configuration and the demonstration. [Start here](../START_HERE.md) · [Source walkthrough](../Study/02-source-walkthrough.md) · [Installation](../Study/05-install-and-operate.md) · [Demo](../Study/06-demo-and-troubleshooting.md)

The shell entry points beside this file support a recipient-managed macOS installation. Keep the whole handover folder together for manifest verification and access to its sample. The application itself runs from this directory. Its backend reads local configuration and creates a per-user vector store here at runtime. [Install](install.command) · [Start](start.command) · [Stop](stop.command) · [Verify](verify.command) · [Diagnose](diagnose.command)
