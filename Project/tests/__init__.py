"""Tests for the Phase 1B.1 correctness and reliability work.

Standard-library `unittest` on purpose: this project has no test dependency,
and adding pytest to run a handful of cases would mean a new pin in
requirements.txt for something that ships nothing.

Run them all from the repository root:

    python -m unittest discover -s tests -v

Everything here is offline. External HTTP is mocked, no Clerk account is
touched, and each test that writes to disk uses its own temp directory -- no
test reads or modifies the real `vectorstore/`.
"""
