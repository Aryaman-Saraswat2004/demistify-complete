import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Next 16's `next dev` writes an AGENTS.md and a CLAUDE.md into this folder on
  // every start, and re-creates them if they are deleted. Its own generated text
  // suggests committing them.
  //
  // This repository cannot accept that. `AGENTS.md` at the root is the single
  // vendor-neutral entry point for agents and `CLAUDE.md` is a deliberately thin
  // adapter pointing at it; both say, in as many words, not to create a second
  // project brain. A generated `frontend_app/CLAUDE.md` containing `@AGENTS.md`
  // would do exactly that — an agent working in this directory would load Next's
  // block instead of the project's protocol, which is the specific failure both
  // documents exist to prevent.
  //
  // Turning the generator off is the supported switch for this (`agentRules` is a
  // typed NextConfig key), and it keeps the tree clean without a gitignore entry
  // papering over files that would still be on disk and still be misleading.
  agentRules: false,
};

export default nextConfig;
