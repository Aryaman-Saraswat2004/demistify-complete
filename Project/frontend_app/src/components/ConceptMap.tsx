'use client';
import React, { useRef, useState, useCallback, useEffect, useMemo } from 'react';
import { GraphData } from '@/app/types';
import { GitBranch, Shuffle, ZoomIn, ZoomOut, Maximize2 } from 'lucide-react';

interface ConceptMapProps {
  graphData: GraphData;
  onConceptClick: (conceptId: string) => void;
  selectedConcept: string | null;
  viewMode: 'semantic' | 'topological';
  setViewMode: (mode: 'semantic' | 'topological') => void;
}

// ─── helpers ────────────────────────────────────────────────────────────────

function quadBezierPoint(t: number, p0: [number,number], p1: [number,number], p2: [number,number]) {
  const x = (1-t)*(1-t)*p0[0] + 2*(1-t)*t*p1[0] + t*t*p2[0];
  const y = (1-t)*(1-t)*p0[1] + 2*(1-t)*t*p1[1] + t*t*p2[1];
  return [x, y] as [number, number];
}
function quadBezierTangent(t: number, p0: [number,number], p1: [number,number], p2: [number,number]) {
  const dx = 2*(1-t)*(p1[0]-p0[0]) + 2*t*(p2[0]-p1[0]);
  const dy = 2*(1-t)*(p1[1]-p0[1]) + 2*t*(p2[1]-p1[1]);
  return Math.atan2(dy, dx) * 180 / Math.PI;
}

/** Clamp a value between lo and hi */
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

// ─── constants ───────────────────────────────────────────────────────────────

const W = 1400;
const H = 900;
const PADDING = 120;          // px of breathing room on each side
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 4.0;

// A fixed, deliberate neutral for the "unclustered" bucket (backend label:
// "Miscellaneous") -- chunks that didn't cohere into a topic. Previously this
// same grey only showed up as an *accidental* fallback for any concept_id
// that missed a hardcoded palette entry (concept_10+), which made a real
// cluster indistinguishable from "didn't cluster." Naming it here keeps that
// distinction intentional even though the two cases still share a color.
const UNCLUSTERED_COLOR = '#64748B';

// Centroid circle radius (unselected) — see the centroid renderer below, which
// uses `sel ? 24 : 18`. Topological edges stop this far short of their target
// so the arrowhead isn't buried under the node it points at.
const NODE_RADIUS = 18;
// Extra clearance so the arrowhead sits just outside the circle rather than
// touching it, and stays clear of the selected radius (24) too.
const ARROW_GAP = 10;

/**
 * Golden-angle hue rotation. Unlike a hardcoded concept_0..concept_9 palette
 * (which silently ran out and turned grey past 10 concepts), this produces a
 * visually distinct color for any concept index -- adjacent indices are
 * always ~137.5° apart on the hue wheel, so colors never bunch up even as
 * the count grows.
 */
function hslColor(index: number): string {
  const hue = (index * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 70%, 60%)`;
}

function buildColorMap(concepts: { concept_id: string }[]): Record<string, string> {
  const map: Record<string, string> = {};
  let i = 0;
  for (const c of concepts) {
    if (c.concept_id === 'unclustered') {
      map[c.concept_id] = UNCLUSTERED_COLOR;
    } else {
      map[c.concept_id] = hslColor(i);
      i += 1;
    }
  }
  return map;
}

// ─── component ───────────────────────────────────────────────────────────────

export const ConceptMap: React.FC<ConceptMapProps> = ({
  graphData,
  onConceptClick,
  selectedConcept,
  viewMode,
  setViewMode,
}) => {
  const svgRef = useRef<SVGSVGElement>(null);

  // transform state: translation + scale
  const [transform, setTransform] = useState({ x: 0, y: 0, scale: 1 });
  const isDragging = useRef(false);
  const dragStart  = useRef({ x: 0, y: 0 });
  const txStart    = useRef({ x: 0, y: 0 });
  const [hoveredNode, setHoveredNode] = useState<string | null>(null);

  const colorMap = useMemo(() => buildColorMap(graphData.concepts), [graphData.concepts]);

  // ── coordinate system ──────────────────────────────────────────────────────

  const allCoords = [...graphData.layout.centroids, ...graphData.layout.chunks];
  const allX = allCoords.map(c => c.x);
  const allY = allCoords.map(c => c.y);
  const minX = allX.length ? Math.min(...allX) : 0;
  const maxX = allX.length ? Math.max(...allX) : 1;
  const minY = allY.length ? Math.min(...allY) : 0;
  const maxY = allY.length ? Math.max(...allY) : 1;
  const rangeX = maxX - minX || 1;
  const rangeY = maxY - minY || 1;

  const toSVG = useCallback((x: number, y: number) => ({
    x: ((x - minX) / rangeX) * (W - PADDING * 2) + PADDING,
    y: ((y - minY) / rangeY) * (H - PADDING * 2) + PADDING,
  }), [minX, maxX, minY, maxY]); // eslint-disable-line

  // ── pan ───────────────────────────────────────────────────────────────────

  const handleMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    if ((e.target as Element).closest('.node-interactive')) return;
    isDragging.current = true;
    dragStart.current  = { x: e.clientX, y: e.clientY };
    txStart.current    = { x: transform.x, y: transform.y };
    e.currentTarget.style.cursor = 'grabbing';
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!isDragging.current) return;
    const dx = e.clientX - dragStart.current.x;
    const dy = e.clientY - dragStart.current.y;
    setTransform(t => ({ ...t, x: txStart.current.x + dx, y: txStart.current.y + dy }));
  };

  const handleMouseUp = (e: React.MouseEvent<SVGSVGElement>) => {
    isDragging.current = false;
    e.currentTarget.style.cursor = 'grab';
  };

  // ── wheel zoom ────────────────────────────────────────────────────────────

  const handleWheel = useCallback((e: WheelEvent) => {
    e.preventDefault();
    const svg = svgRef.current;
    if (!svg) return;
    const rect  = svg.getBoundingClientRect();
    const cx    = e.clientX - rect.left;          // cursor in screen-px
    const cy    = e.clientY - rect.top;

    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;

    setTransform(t => {
      const newScale = clamp(t.scale * factor, MIN_ZOOM, MAX_ZOOM);
      const ratio    = newScale / t.scale;
      // keep the point under the cursor stationary
      const nx = cx - ratio * (cx - t.x);
      const ny = cy - ratio * (cy - t.y);
      return { x: nx, y: ny, scale: newScale };
    });
  }, []);

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    svg.addEventListener('wheel', handleWheel, { passive: false });
    return () => svg.removeEventListener('wheel', handleWheel);
  }, [handleWheel]);

  // ── button zoom ───────────────────────────────────────────────────────────

  const zoomBy = (factor: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const cx = rect.width  / 2;
    const cy = rect.height / 2;
    setTransform(t => {
      const newScale = clamp(t.scale * factor, MIN_ZOOM, MAX_ZOOM);
      const ratio    = newScale / t.scale;
      return { x: cx - ratio * (cx - t.x), y: cy - ratio * (cy - t.y), scale: newScale };
    });
  };

  const resetView = () => setTransform({ x: 0, y: 0, scale: 1 });

  // ── colours ───────────────────────────────────────────────────────────────

  const getColor = (conceptId: string, selected: boolean, hovered: boolean) => {
    if (selected) return '#F59E0B';
    if (hovered)  return '#EC4899';
    return colorMap[conceptId] || UNCLUSTERED_COLOR;
  };

  // ── render ────────────────────────────────────────────────────────────────

  const edges = viewMode === 'semantic' ? graphData.edges : graphData.directed_edges;

  /**
   * The two edge sets carry weights on completely different scales, so they
   * cannot share a stroke-width formula:
   *   - `edges` (semantic): cosine similarity, bounded [0, 1].
   *   - `directed_edges` (reading order): a raw chunk-index delta — an
   *     unbounded positive integer that grows with document length.
   * Applying the semantic formula (`weight * 2.5`) to a directed weight of 26
   * produced a 65px stroke on a 1400px canvas — a slab across the graph
   * rather than an edge. Normalizing each mode against its own observed range
   * keeps both readable and keeps relative weight visible within a mode.
   */
  const MIN_STROKE = 1.5;
  const MAX_STROKE = 5;
  const weightExtent = useMemo(() => {
    const ws = edges.map(e => e.weight).filter(w => Number.isFinite(w));
    if (!ws.length) return { lo: 0, hi: 1 };
    const lo = Math.min(...ws);
    const hi = Math.max(...ws);
    return { lo, hi: hi > lo ? hi : lo + 1 };
  }, [edges]);

  const strokeWidthFor = (weight: number) => {
    if (!Number.isFinite(weight)) return MIN_STROKE;
    const t = (weight - weightExtent.lo) / (weightExtent.hi - weightExtent.lo);
    return MIN_STROKE + clamp(t, 0, 1) * (MAX_STROKE - MIN_STROKE);
  };

  return (
    <div className="h-full bg-slate-900/50 relative select-none">

      {/* ── Header ── */}
      <div className="absolute top-4 left-4 right-4 z-10 flex items-center justify-between pointer-events-none">
        <div className="flex items-center space-x-4 pointer-events-auto">
          <h2 className="text-2xl font-bold text-white drop-shadow">Concept Map</h2>
          <div className="flex items-center space-x-1 bg-white/10 backdrop-blur-md rounded-lg p-1">
            <button
              onClick={() => setViewMode('semantic')}
              className={`px-3 py-1 rounded-md text-sm transition-all ${
                viewMode === 'semantic' ? 'bg-white/20 text-white' : 'text-white/70 hover:text-white'
              }`}
            >
              <GitBranch className="w-4 h-4 inline mr-1" />Semantic
            </button>
            <button
              onClick={() => setViewMode('topological')}
              className={`px-3 py-1 rounded-md text-sm transition-all ${
                viewMode === 'topological' ? 'bg-white/20 text-white' : 'text-white/70 hover:text-white'
              }`}
            >
              <Shuffle className="w-4 h-4 inline mr-1" />Topological
            </button>
          </div>
        </div>

        {/* Zoom controls */}
        <div className="flex items-center space-x-1 bg-white/10 backdrop-blur-md rounded-lg p-1 pointer-events-auto">
          <button onClick={() => zoomBy(1.25)} title="Zoom in"
            className="p-1.5 rounded hover:bg-white/20 text-white transition-all">
            <ZoomIn className="w-4 h-4" />
          </button>
          <button onClick={() => zoomBy(1/1.25)} title="Zoom out"
            className="p-1.5 rounded hover:bg-white/20 text-white transition-all">
            <ZoomOut className="w-4 h-4" />
          </button>
          <button onClick={resetView} title="Reset view"
            className="p-1.5 rounded hover:bg-white/20 text-white transition-all">
            <Maximize2 className="w-4 h-4" />
          </button>
          <span className="text-xs text-white/50 px-1 tabular-nums">
            {Math.round(transform.scale * 100)}%
          </span>
        </div>
      </div>

      {/* ── Hint ── */}
      <div className="absolute top-16 left-1/2 -translate-x-1/2 z-10 pointer-events-none">
        <span className="text-xs text-white/30">Scroll to zoom · Drag to pan · Click a node to explore</span>
      </div>

      {/* ── SVG ── */}
      <svg
        ref={svgRef}
        width="100%"
        height="100%"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="xMidYMid meet"
        className="cursor-grab"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        <defs>
          <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
          </filter>
          <filter id="labelShadow" x="-20%" y="-40%" width="140%" height="180%">
            <feDropShadow dx="0" dy="1" stdDeviation="2" floodColor="rgba(0,0,0,0.7)" />
          </filter>
          {/* Arrow marker for topological edges.
              markerUnits="userSpaceOnUse" is deliberate: the default
              ("strokeWidth") multiplies the marker's size by the stroke width,
              so arrowheads would swell and shrink with each edge's weight —
              a 5px-wide edge got a 40px arrowhead. Fixed size in user units
              keeps every arrow legible and identical, and lets stroke width
              carry weight information on its own. */}
          <marker
            id="arrow"
            markerUnits="userSpaceOnUse"
            markerWidth="14"
            markerHeight="14"
            viewBox="0 0 8 6"
            refX="7"
            refY="3"
            orient="auto"
          >
            <path d="M0,0 L0,6 L8,3 z" fill="rgba(255,255,255,0.92)" />
          </marker>
          {/* Background grid */}
          <pattern id="grid" width="60" height="60" patternUnits="userSpaceOnUse">
            <path d="M 60 0 L 0 0 0 60" fill="none" stroke="rgba(255,255,255,0.04)" strokeWidth="1"/>
          </pattern>
        </defs>

        <rect width="100%" height="100%" fill="url(#grid)" />

        {/* All graph content lives in one transform group */}
        <g transform={`translate(${transform.x},${transform.y}) scale(${transform.scale})`}
           style={{ transformOrigin: '0 0' }}>

          {/* ── Edges ── */}
          {edges.map((edge, idx) => {
            const src = graphData.layout.centroids.find(c => c.concept_id === edge.source);
            const tgt = graphData.layout.centroids.find(c => c.concept_id === edge.target);
            if (!src || !tgt) return null;

            const sp = toSVG(src.x, src.y);
            const tp = toSVG(tgt.x, tgt.y);
            const strokeColor = colorMap[edge.source] || UNCLUSTERED_COLOR;
            const sw = strokeWidthFor(edge.weight);

            if (viewMode === 'topological') {
              const dx = tp.x - sp.x;
              const dy = tp.y - sp.y;
              const cx = sp.x + dx * 0.5 - dy * 0.15;
              const cy = sp.y + dy * 0.5 + dx * 0.15;

              // Stop the curve short of the target node instead of running it
              // to the centre. Centroid circles are drawn *after* the edges and
              // are r=18 (24 selected), so a curve ending at the centre put its
              // arrowhead underneath the very node it points at — the arrows
              // were being rendered and then painted over. Backing off along
              // the curve's own end tangent (for a quadratic Bézier that's the
              // control point → endpoint direction) keeps the arrow just
              // outside the circle at any approach angle.
              const tanX = tp.x - cx;
              const tanY = tp.y - cy;
              const tanLen = Math.hypot(tanX, tanY) || 1;
              const back = NODE_RADIUS + ARROW_GAP;
              const ex = tp.x - (tanX / tanLen) * back;
              const ey = tp.y - (tanY / tanLen) * back;

              return (
                <path
                  key={`e-${idx}`}
                  d={`M ${sp.x} ${sp.y} Q ${cx} ${cy} ${ex} ${ey}`}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={sw}
                  opacity={0.75}
                  markerEnd="url(#arrow)"
                />
              );
            }
            return (
              <line
                key={`e-${idx}`}
                x1={sp.x} y1={sp.y} x2={tp.x} y2={tp.y}
                stroke={strokeColor}
                strokeWidth={sw}
                opacity={0.45}
              />
            );
          })}

          {/* ── Chunk dots ── */}
          {graphData.layout.chunks.map((chunk, idx) => {
            const pos = toSVG(chunk.x, chunk.y);
            const sel = selectedConcept === chunk.concept_id;
            const hov = hoveredNode === `chunk-${idx}`;
            return (
              <g key={`ch-${idx}`} className="node-interactive">
                <circle
                  cx={pos.x} cy={pos.y}
                  r={sel ? 9 : hov ? 7 : 5}
                  fill={getColor(chunk.concept_id, sel, hov)}
                  stroke="rgba(255,255,255,0.3)"
                  strokeWidth="1"
                  opacity={sel ? 1 : 0.65}
                  filter={sel ? 'url(#glow)' : undefined}
                  className="transition-all duration-150 cursor-pointer"
                  onMouseEnter={() => setHoveredNode(`chunk-${idx}`)}
                  onMouseLeave={() => setHoveredNode(null)}
                  onClick={() => onConceptClick(chunk.concept_id)}
                />
                {(hov || sel) && (
                  <text
                    x={pos.x} y={pos.y - 12}
                    textAnchor="middle"
                    fontSize="11"
                    fill="white"
                    filter="url(#labelShadow)"
                    className="pointer-events-none"
                  >
                    {chunk.chunk_meta?.file_name || 'Chunk'}
                  </text>
                )}
              </g>
            );
          })}

          {/* ── Centroid nodes ── */}
          {graphData.layout.centroids.map((centroid, idx) => {
            const pos = toSVG(centroid.x, centroid.y);
            const concept   = graphData.concepts.find(c => c.concept_id === centroid.concept_id);
            const sel = selectedConcept === centroid.concept_id;
            const hov = hoveredNode === `cen-${idx}`;
            const color = getColor(centroid.concept_id, sel, hov);

            // Full label for the pill; truncate only very long strings
            const rawLabel    = concept?.label?.[0] || centroid.concept_id;
            const displayLabel = rawLabel.length > 22 ? rawLabel.substring(0, 20) + '…' : rawLabel;

            // Pill geometry — measured in SVG units (before user zoom)
            const fontSize    = 12;
            const charW       = fontSize * 0.58;   // rough monospace estimate
            const pillW       = displayLabel.length * charW + 24;
            const pillH       = 22;
            const pillX       = pos.x - pillW / 2;
            const pillY       = pos.y - (sel ? 24 : 18) - pillH - 6;

            const nodeR = sel ? 24 : 18;

            return (
              <g key={`cen-${idx}`} className="node-interactive cursor-pointer">
                {/* Outer glow ring when selected */}
                {sel && (
                  <circle cx={pos.x} cy={pos.y} r={nodeR + 8}
                    fill="none" stroke={color} strokeWidth="2" opacity={0.35}
                    filter="url(#glow)" />
                )}

                {/* Main node circle */}
                <circle
                  cx={pos.x} cy={pos.y} r={nodeR}
                  fill={color}
                  stroke="rgba(255,255,255,0.7)"
                  strokeWidth={sel ? 3 : 2}
                  filter={sel ? 'url(#glow)' : undefined}
                  className="transition-all duration-200"
                  onMouseEnter={() => setHoveredNode(`cen-${idx}`)}
                  onMouseLeave={() => setHoveredNode(null)}
                  onClick={() => onConceptClick(centroid.concept_id)}
                />

                {/* Chunk count inside the circle */}
                <text
                  x={pos.x} y={pos.y + fontSize * 0.35}
                  textAnchor="middle"
                  fontSize={fontSize}
                  fontWeight="700"
                  fill="white"
                  className="pointer-events-none select-none"
                >
                  {concept?.num_chunks ?? ''}
                </text>

                {/* Label pill — always visible */}
                <rect
                  x={pillX} y={pillY}
                  width={pillW} height={pillH}
                  rx={pillH / 2}
                  fill="rgba(10,15,30,0.88)"
                  stroke={color}
                  strokeWidth="1.5"
                  className="pointer-events-none"
                />
                <text
                  x={pos.x} y={pillY + pillH * 0.68}
                  textAnchor="middle"
                  fontSize={fontSize}
                  fontWeight="600"
                  fill="#F1F5F9"
                  className="pointer-events-none select-none"
                >
                  {displayLabel}
                </text>
              </g>
            );
          })}
        </g>
      </svg>

      {/* ── Legend ── */}
      <div className="absolute bottom-4 left-4 bg-black/40 backdrop-blur-md border border-white/10 rounded-xl p-4 max-h-56 overflow-y-auto">
        <h3 className="text-xs font-semibold text-white/60 uppercase tracking-wider mb-2">Clusters</h3>
        <div className="space-y-1.5">
          {graphData.concepts.map(concept => {
            const color = colorMap[concept.concept_id] || UNCLUSTERED_COLOR;
            const label = concept.label?.[0] || concept.concept_id;
            const isSel = selectedConcept === concept.concept_id;
            return (
              <div
                key={concept.concept_id}
                className="flex items-center space-x-2 cursor-pointer group"
                onClick={() => onConceptClick(concept.concept_id)}
              >
                <div className="w-3 h-3 rounded-full flex-shrink-0 ring-2 ring-transparent group-hover:ring-white/30 transition-all"
                  style={{ backgroundColor: color, boxShadow: isSel ? `0 0 8px ${color}` : undefined }}
                />
                <span className={`text-xs truncate max-w-[10rem] transition-colors ${
                  isSel ? 'text-white font-semibold' : 'text-white/60 group-hover:text-white/90'
                }`}>{label}</span>
                <span className="text-xs text-white/30 flex-shrink-0">{concept.num_chunks}</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* ── Stats ── */}
      <div className="absolute bottom-4 right-4 flex space-x-3">
        <div className="bg-black/40 backdrop-blur-md border border-white/10 rounded-xl p-3 text-center">
          <div className="text-xl font-bold text-white">{graphData.num_concepts}</div>
          <div className="text-[10px] text-white/50 uppercase tracking-wider">Concepts</div>
        </div>
        <div className="bg-black/40 backdrop-blur-md border border-white/10 rounded-xl p-3 text-center">
          <div className="text-xl font-bold text-white">{graphData.layout.chunks.length}</div>
          <div className="text-[10px] text-white/50 uppercase tracking-wider">Chunks</div>
        </div>
      </div>
    </div>
  );
};
