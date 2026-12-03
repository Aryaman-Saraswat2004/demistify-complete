# Demonstrate the project and diagnose a run

The demonstration uses a fictional lending desk. It contains two short Python modules and two policy documents. You can check the examples by reading the four files, then compare what Demistify retrieves with what those files actually say. The upload ZIP contains the same four files. [Browse the fixture](../Demo/README.md) · [Ready-to-upload ZIP](../Demo/LendingDesk.zip)

## Rehearse the example offline

Follow one transaction. A copy checked out on day 10 is due on day 24. A return on day 28 is four days late. Two days fall within the grace period, so the fee is 50 cents. If another reader has a hold, the current borrower cannot renew even on the due date. A returned copy goes to the first waiting reader. The policies explain the decisions in prose and the Python functions express them as conditions and arithmetic. [Loan functions](../Demo/LendingDesk/loans.py) · [Loan policy](../Demo/LendingDesk/loan-policy.md) · [Waitlist functions](../Demo/LendingDesk/holds.py) · [Hold policy](../Demo/LendingDesk/hold-policy.md)

For a code-only rehearsal, run native Python from the fixture's directory. These two checks use the standard library and write no state.

```sh
cd Demo/LendingDesk
python3 -B - <<'PY'
from loans import due_day, overdue_fee_cents
from holds import offer_returned_copy
print(due_day(10), overdue_fee_cents(24, 28))
print(offer_returned_copy(["A", "B"]))
PY
```

The first line prints `24 50`. The second prints `('A', ['B'])`. This is a check of the sample's rules. The retrieval demo below runs Demistify itself.

## Run the browser demonstration

1. **Open the dashboard.** After local installation, visit `http://localhost:3000`, sign in through the landing page and open the dashboard. Use a fresh demo account if you want the counts below to refer only to the fixture. A new account starts with an empty index.
2. **Index the fixture once.** Choose **Upload**, select **Upload Files**, add `Demo/LendingDesk.zip`, then press **Index File**. A queued response means parsing finished and the backend scheduled embedding. Wait for **Done** and look at the **Uploaded Content** counts under **Query**. For this fixture in an empty account, expect four sources, two code and two documentation. Uploading the same archive again appends more chunks.
3. **Ask for implementation evidence.** Choose **Documentation → Code**. Ask “When does a waiting reader block a loan renewal?” Open a concept, choose **View Chunks** and look for the renewal guard in `LendingDesk/loans.py`. A candidate passage can also point to policy text. Record the path and check it against the browseable source.
4. **Ask the reverse question.** Choose **Code → Documentation** and ask “What grace period and maximum fee explain overdue_fee_cents?” Look for `LendingDesk/loan-policy.md`. Compare its worked return example with the arithmetic in `overdue_fee_cents`. Changing intent reweights evidence types and can change the mix or order. It does not guarantee that a particular passage is first.
5. **Read the relationships.** In **Semantic** view, select two nearby nodes and compare their excerpts. Switch to **Topological** for edges inferred from earlier and later passages in shared sources. Pan, zoom and reset the view as needed. A missing reading order is a valid outcome when the returned groups share insufficient source positions. [Map](../Project/frontend_app/src/components/ConceptMap.tsx) · [Node details](../Project/frontend_app/src/components/ConceptDetails.tsx)
6. **Show the optional explanation.** A fresh installation with a blank OpenRouter key can still display maps and source passages. On an uncached concept, its summary request should be unavailable. With your own key and this synthetic fixture, compare any generated summary with the source conditions. Provider availability and cached responses influence what appears.
7. **Check a second session.** Stop the managed services, start them again, and sign in with the same account. The local index should support another query without another upload. A different new account should start empty. Use the normal sign-out flow to test the protected dashboard in a signed-out session.

For a third query, try “When a copy comes back, which reader gets it and what happens to the queue?” A useful answer should be traceable to `offer_returned_copy` or the hold policy. The literal concept labels, number of groups, ranking and coordinates depend on the retrieved passages. The sample makes relevance inspectable without requiring a memorized graph. [Waitlist implementation](../Demo/LendingDesk/holds.py)

**Optional paste demonstration.** In **Upload → Paste Text**, enter “At the repair desk, returned lamps are inspected before being put back on the shelf.” Choose **Process Text**, wait for indexing, then query “What happens to returned lamps?” The pasted text becomes a documentation passage under `pasted_text`. A second paste can add chunks without increasing the count of unique filenames. [Upload view](../Project/frontend_app/src/components/FileUpload.tsx)

## Recipient acceptance record

Use these visible outcomes to record results for your installation. Mark a step PASS only after observing the result. Record a failed symptom or mark an unattempted step NOT TESTED.

| Check | Observation to record |
| --- | --- |
| Folder integrity | The pristine verify command completed with a matching SHA-256 for each listed file. |
| Runtime setup | Platform checks, dependency installation and native model probe completed on this machine. |
| Application startup | Backend identity and frontend landing page passed the launcher's HTTP check. |
| Browser authentication | Your sign-in opened the dashboard. Signing out changed access to the protected route. |
| Indexing | The four-source fixture was accepted and the chunk count reached the reported target. |
| Retrieval and presentation | Both intent choices produced inspectable chunks. You used both map views and compared an excerpt to a source file. |
| Persistence and stop | After restart, the same account could query its corpus. The two local services stopped through this copy's stop command. |
| Optional generation | Record an unavailable uncached explanation with a blank key, or a source-grounded summary with a recipient-supplied key. Record which path you used. |

## Local diagnostics

From the local handover root, use `bash Project/diagnose.command`. It reports configuration shape, platform, prerequisites, occupied ports, ownership of supervised services and an offline resource check when the virtual environment exists. A check can fail normally on a machine that has only copied the files. Detailed logs stay under `Project/logs/`. Preserve the brief symptom and check name if sharing a diagnosis. Raw logs and indexes can identify accounts or uploaded files. [Diagnostic launcher](../Project/diagnose.command) · [Runtime checks](../Project/tools/runtime_probe.py)

| Symptom | Check and recovery |
| --- | --- |
| Original file mismatch | Compare the root manifest digest with the separately supplied value. Copy a fresh original into another directory. Use the development workflow for intentionally edited code. |
| Python or native import fails | Check native CPython 3.11, processor architecture and the OS floor. Use a new local installation for a moved virtual environment. Read `python-install.log` or `runtime-probe.log` privately. |
| Package install or model fetch stops | Check available disk, internet access, TLS trust and the package or model host named in the local log. Rerun the installer to resume completed phases. |
| Font fetch or webpack fails | Check `frontend-build.log`, access to Google Fonts and its font CDN, and the locked dependency installation. The production build bundles fonts resolved by Next.js. |
| Port 3000 or 8000 is occupied | Stop the application that owns the port in its own terminal. For another managed copy, use its own stop command. Then retry. |
| A service record is stale | Use the diagnostic output to identify which supervisor is missing. After confirming that both services have exited and the ports are free, retain the stale `Project/_runtime/processes.json` under a different name in that directory and restart. |
| Page loads but sign-in fails | Check the matching development instance, its sign-in method and the localhost origin. After correcting the private frontend file, stop and start the services to rebuild with the publishable key. |
| Browser cannot reach the API | Use the supplied frontend URL `http://localhost:3000`. Check the backend URL in the frontend configuration, backend identity at `http://localhost:8000/` and the backend origin allowlist. |
| Upload is queued for a long time | The UI polls chunk counts every three seconds, up to 80 times. Read `backend.log` privately and compare the total to the queued target before trying another upload. It can still be working after the UI stops polling. |
| A query says no index or returns zero results | Check the account and completed upload. A 404 indicates no searchable corpus for that ID. A successful empty graph can mean the score filter found no suitable passages. Try a term from the sample. |
| A 503 reports inconsistent local index | Preserve the affected working copy and any original inputs. A FAISS file and its matching metadata list must be treated as a pair. For a disposable demo account only, **Clear Vectorstore** asks for a second confirmation before deleting its indexed content. Upload the fixture once after clearing. |
| Summary is unavailable but excerpts work | Check whether explanations were enabled. With a configured key, provider limits or model availability can still cause 503. Reuse the map and discuss the source passages. |

## Check the sample without a browser

From an installed working copy, run the following from its top-level folder. The test uploads the shipped ZIP into a temporary index with synthetic identifiers, runs both retrieval directions and checks the response when a summary is requested with the provider disabled. The temporary index is discarded when the test exits.

```sh
cd Project
venv/bin/python -B tools/demo_smoke.py
```

For the application and launcher suites, the offline model probe, frontend build, and evidence from earlier installations, see the [verification chapter](07-verification-and-scope.md). For the API assertions used by the demonstration, read the [smoke test](../Project/tools/demo_smoke.py).
