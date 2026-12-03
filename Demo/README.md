# Lending desk demonstration

Upload **LendingDesk.zip** once into a fresh Demistify demo account. It contains the same four files you can open in the [LendingDesk folder](LendingDesk/). The code and policies describe a fictional library that uses whole-number days, integer-cent fees and an ordered waitlist. The fixture needs no packages or account to read.

| Start here | Question to follow |
| --- | --- |
| [loans.py](LendingDesk/loans.py) and [loan policy](LendingDesk/loan-policy.md) | How do the grace period and maximum fee affect a return four days after the due date? |
| [holds.py](LendingDesk/holds.py) and [hold policy](LendingDesk/hold-policy.md) | Which reader receives a returned copy, and when does a waiting reader block renewal? |

For the browser walkthrough, ask the first question using **Code → Documentation** and the second using **Documentation → Code**. Open a matching node and compare the text under **View Chunks** with the file you read. The separate API smoke test also uses this archive. [Demo instructions and expected observations](../Study/06-demo-and-troubleshooting.md) · [Sample identity](../Project/scripts/demo_manifest.json)
