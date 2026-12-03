'use client'
import React, { useState, useEffect } from 'react';
import { FileUpload } from '@/components/FileUpload';
import { QueryInterface } from '@/components/QueryInterface';
import { ConceptMap } from '@/components/ConceptMap';
import { ConceptDetails } from '@/components/ConceptDetails';
import { Sidebar } from '@/components/Sidebar';
import { GraphData, ConceptExplanation, Chunk } from '../types';
import { useAuth, UserButton } from '@clerk/nextjs';
type ViewMode = 'upload' | 'query' | 'visualization';
function App() {
  const [currentView, setCurrentView] = useState<ViewMode>('upload');
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [currentQuery, setCurrentQuery] = useState<string>('');
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [selectedConcept, setSelectedConcept] = useState<string | null>(null);
  const [conceptExplanation, setConceptExplanation] = useState<ConceptExplanation | null>(null);
  const [showChunks, setShowChunks] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<'semantic' | 'topological'>('semantic');
  // Inline error/notice state — never use alert() on the query path.
  const [queryNotice, setQueryNotice] = useState<string | null>(null);
  // Get the userId from auth() -- if null, the user is not signed in, or
  // Clerk hasn't hydrated yet. isLoaded distinguishes "still loading" from
  // "actually signed out" so we never pass a null userId to a child that
  // expects a string.
  const { isLoaded, isSignedIn, userId } = useAuth();

  // Warm the backend as early as possible. Historically this mattered because
  // a hosted free instance spun down when idle and took ~50s to return; that
  // deployment is gone and Demistify runs on localhost now, where the process
  // itself is ready in ~0.2s because the embedder loads from a local cache
  // rather than importing torch (see core/models.py). The probe is retained
  // because startup still does real work before the first query. The landing
  // page fires the same ping, so this is the backstop for a direct link to
  // /dashboard. Fire-and-forget on purpose:
  // if it fails, the real request will surface the error properly, and a
  // failed ping should never block rendering.
  useEffect(() => {
    fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/keep-alive`).catch(() => {});
  }, []);

  const handleFilesUploaded = (files: File[]) => {
    setUploadedFiles(prev => [...prev, ...files]);
  };

  const handleTextInput = (_text: string) => {
    // Notification hook only. FileUpload POSTs pasted text to /upload-text
    // itself and clears its own field; the dashboard has nothing further to
    // do, but keeps the callback so the flow stays symmetric with
    // onFilesUploaded and there's an obvious seam if this ever needs to
    // update shared state.
  };

  const hasResults = !!graphData && graphData.num_concepts > 0;

  const handleQuery = async (query: string, intent: string) => {
    setCurrentQuery(query);
    setIsLoading(true);
    setQueryNotice(null);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/graph-data`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ user_id: userId, user_query: query, intent: intent }),
      });

      if (!response.ok) {
        let detail = "There was a problem generating the concept map.";
        try {
          const body = await response.json();
          if (typeof body?.detail === 'string') detail = body.detail;
        } catch {
          // response wasn't JSON — keep the generic message
        }
        setQueryNotice(detail);
        return;
      }

      const result: GraphData = await response.json();
      setGraphData(result);

      if (result.num_concepts === 0) {
        // CLAUDE.md: never render a blank graph. Stay on the query view and
        // explain what happened instead of switching to an empty canvas.
        setQueryNotice("No matching concepts found for that query. Try rephrasing, or upload more content first.");
        return;
      }

      setCurrentView("visualization");
      prefetchExplanations(result);
    } catch (error) {
      console.error("Error generating concept map:", error);
      setQueryNotice("There was a problem generating the concept map. Please try again.");
    } finally {
      setIsLoading(false);
    }
  };

  /**
   * Warm the explanation cache for every concept as soon as the graph renders.
   *
   * The node-click round trip is the slowest thing in the app by an order of
   * magnitude — the graph comes back in ~10ms, but a cache-miss explanation is
   * a free-tier LLM call at 7–23s. Nothing makes that call fast; it can only
   * happen earlier. The seconds a user spends reading the map and choosing a
   * node are otherwise dead, so spending them on the request they're about to
   * make turns the click into a cache hit.
   *
   * Sequential, and cancelled when superseded. Both matter:
   *   - concurrent requests to these endpoints get HTTP 429 almost immediately;
   *   - and without the generation check, running a second query started a
   *     *second* loop while the first was still going — two loops competing for
   *     a rate-limited endpoint, with the older one warming a graph no longer
   *     on screen. Bumping a counter and bailing when it moves keeps exactly
   *     one loop alive, always for the graph the user is actually looking at.
   *
   * Gives up after two consecutive failures. If the models are rate-limiting or
   * delisted, continuing to walk the list just produces a slow stream of
   * errors; the click path will retry and report properly if the user asks for
   * one specifically.
   *
   * Deliberately silent otherwise: this is an optimization, not a feature, and
   * a background warm-up must never surface an error for a request the user
   * didn't make.
   */
  const prefetchGeneration = React.useRef(0);

  const prefetchExplanations = async (graph: GraphData) => {
    const generation = ++prefetchGeneration.current;
    let consecutiveFailures = 0;

    for (const concept of graph.concepts) {
      if (prefetchGeneration.current !== generation) return; // superseded
      const chunks = graph.layout.chunks.filter(c => c.concept_id === concept.concept_id);
      if (!chunks.length) continue;
      try {
        const res = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/concept-summary`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            concept_id: concept.concept_id,
            chunks,
            label: concept.label,
          }),
        });
        // A failed generation is now a 503 from the backend rather than a 200
        // carrying a sentinel string, so a non-ok response is the whole
        // failure signal. Still swallowed: this is a background optimization
        // for a request the user hasn't made yet, and it must never surface.
        if (!res.ok) throw new Error(String(res.status));
        const body = await res.json();
        consecutiveFailures = body?.explanation ? 0 : consecutiveFailures + 1;
      } catch {
        consecutiveFailures += 1;
      }
      if (consecutiveFailures >= 2) return;
    }
  };

  const handleConceptClick = async (conceptId: string) => {
    setSelectedConcept(conceptId);

    const concept = graphData?.concepts.find(c => c.concept_id === conceptId);
    const relatedChunks = graphData?.layout.chunks.filter(c => c.concept_id === conceptId);

    // Set loading state before fetching
    setConceptExplanation({
      explanation: "Fetching data...",
      concept_id: conceptId,
      label: concept?.label || [],
    });

    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/concept-summary`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          concept_id: conceptId,
          chunks: relatedChunks,
          label: concept?.label || [],
        }),
      });

      // 503 is the backend saying the explanation service itself is
      // unavailable — no API key configured, or every free-tier model failed or
      // rate-limited. That is a normal, recoverable state rather than a bug, so
      // it gets its own wording, and the node's real label is kept: replacing
      // it with "Error" made a working map look broken when only this one
      // optional panel was affected.
      if (response.status === 503) {
        setConceptExplanation({
          explanation: "Explanation is temporarily unavailable. The map and its chunks are unaffected — try this node again in a moment.",
          concept_id: conceptId,
          label: concept?.label || [],
        });
        return;
      }

      if (!response.ok) {
        throw new Error('Failed to fetch concept summary');
      }

      const data = await response.json();
      setConceptExplanation(data);
    } catch (error) {
      console.error('Error fetching explanation:', error);
      setConceptExplanation({
        explanation: "Explanation is temporarily unavailable. Please try this node again in a moment.",
        concept_id: conceptId,
        label: concept?.label || [],
      });
    }
  };


  const handleShowChunks = () => {
    setShowChunks(true);
  };

  const handleCloseDetails = () => {
    setSelectedConcept(null);
    setConceptExplanation(null);
    setShowChunks(false);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
      <div className="flex h-screen">
        <Sidebar
          currentView={currentView}
          onViewChange={setCurrentView}
          uploadedFiles={uploadedFiles}
          hasQueryResponse={hasResults}
          graphData={graphData}
          viewMode={viewMode}
        />

        <main className="flex-1 overflow-hidden">
          {currentView === 'upload' && (
            <div className="h-full w-full overflow-y-auto p-8 flex justify-center query-scroll">
              <div className="w-full max-w-4xl">
                {isSignedIn && (
                  <div className="flex justify-end mb-4">
                    <UserButton />
                  </div>
                )}
                <div className="text-center mb-12">
                  <h1 className="text-5xl font-bold text-white mb-4">
                    Demistify
                  </h1>
                  <p className="text-xl text-white/70 mb-8">
                    Transform your code and documentation into interactive concept maps
                  </p>
                </div>
                {!isLoaded ? (
                  <div className="text-center text-white/60">Loading your session…</div>
                ) : userId ? (
                  <FileUpload
                    onFilesUploaded={handleFilesUploaded}
                    onTextInput={handleTextInput}
                    userId={userId}
                  />
                ) : (
                  <div className="text-center text-white/60">Please sign in to upload content.</div>
                )}
              </div>
            </div>
          )}

          {currentView === 'query' && (
            <div className="h-full w-full overflow-y-auto p-8 flex justify-center query-scroll">
              <div className="w-full max-w-4xl">
                {isSignedIn && (
                  <div className="flex justify-end mb-4">
                    <UserButton />
                  </div>
                )}
                {queryNotice && (
                  <div className="mb-6 flex items-start justify-between gap-4 rounded-lg border border-amber-400/40 bg-amber-400/10 px-4 py-3 text-sm text-amber-200">
                    <span>{queryNotice}</span>
                    <button
                      onClick={() => setQueryNotice(null)}
                      className="text-amber-200/70 hover:text-amber-100"
                      aria-label="Dismiss"
                    >
                      ✕
                    </button>
                  </div>
                )}
                {!isLoaded ? (
                  <div className="text-center text-white/60">Loading your session…</div>
                ) : userId ? (
                  <QueryInterface
                    userId={userId}
                    onQuery={handleQuery}
                    isLoading={isLoading}
                    uploadedFiles={uploadedFiles}
                  />
                ) : (
                  <div className="text-center text-white/60">Please sign in to run a query.</div>
                )}
              </div>
            </div>
          )}

          {currentView === 'visualization' && graphData && (
            <div className="h-full relative overflow-y-auto  query-scroll">
              <ConceptMap
                graphData={graphData}
                onConceptClick={handleConceptClick}
                selectedConcept={selectedConcept}
                viewMode={viewMode}
                setViewMode={setViewMode}
              />
              {selectedConcept && conceptExplanation && (
                <ConceptDetails
                  graphData={graphData}
                  concept={conceptExplanation}
                  chunks={
                    graphData.layout?.chunks
                      ?.filter(chunk => chunk.concept_id === selectedConcept && chunk.chunk_meta)
                      .map(chunk => chunk.chunk_meta as Chunk) || []
                  }
                  showChunks={showChunks}
                  onShowChunks={handleShowChunks}
                  onClose={handleCloseDetails}
                />
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
