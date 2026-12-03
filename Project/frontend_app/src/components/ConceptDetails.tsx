'use client'
import React, { useState } from 'react';
import { X, ChevronDown, ChevronRight, FileText, Code, Eye, BookOpen } from 'lucide-react';
import { ConceptExplanation, Chunk, GraphData } from '@/app/types';
import ReactMarkdown from 'react-markdown';
interface ConceptDetailsProps {
  graphData: GraphData;
  concept: ConceptExplanation;
  chunks: Chunk[];
  showChunks: boolean;
  onShowChunks: () => void;
  onClose: () => void;
}

export const ConceptDetails: React.FC<ConceptDetailsProps> = ({
  graphData,
  concept,
  chunks,
  showChunks,
  onShowChunks,
  onClose
}) => {
  const [expandedChunks, setExpandedChunks] = useState<Set<string>>(new Set());
  // Extract concept_id for easy reference
const conceptId = concept.concept_id;

// Get Similar Concepts using undirected edges
const similarConcepts = graphData.edges
  .filter(edge => edge.source === conceptId || edge.target === conceptId)
  .map(edge => (edge.source === conceptId ? edge.target : edge.source))
  .map(id => graphData.concepts.find(c => c.concept_id === id))
  .filter(Boolean);

// Get Next Concepts using directed edges (outgoing)
const nextConcepts = graphData.directed_edges
  .filter(edge => edge.source === conceptId)
  .map(edge => graphData.concepts.find(c => c.concept_id === edge.target))
  .filter(Boolean);

  const toggleChunk = (chunkId: string) => {
    setExpandedChunks(prev => {
      const newSet = new Set(prev);
      if (newSet.has(chunkId)) {
        newSet.delete(chunkId);
      } else {
        newSet.add(chunkId);
      }
      return newSet;
    });
  };

  const getChunkIcon = (docType: string) => {
    return docType === 'code' ? <Code className="w-4 h-4" /> : <FileText className="w-4 h-4" />;
  };

  const formatContent = (content: string, docType: string) => {
    if (docType === 'code') {
      return content;
    }
    return content.length > 200 ? content.substring(0, 200) + '...' : content;
  };

  return (
    <div className="absolute top-0 right-0 w-96 h-full bg-black/80 backdrop-blur-xl border-l border-white/10 overflow-y-auto">
      <div className="p-6">
        {/* Header */}
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
              <BookOpen className="w-5 h-5 text-white" />
            </div>
            <div>
              {/* Main Heading from first label */}
              <h2 className="text-xl font-bold text-white">
                {Array.isArray(concept.label) && concept.label.length > 0 
                  ? concept.label[0] 
                  : "Untitled Concept"}
              </h2>

              {/* Remaining labels as chips */}
              {/* <div className="flex flex-wrap gap-2 mt-1">
                {Array.isArray(concept.label) &&
                  concept.label.slice(1).map((label, idx) => (
                    <span
                      key={idx}
                      className="px-2 py-0.5 bg-blue-500/20 text-blue-300 rounded-full text-xs font-medium"
                    >
                      {label}
                    </span>
                  ))}
              </div> */}
            </div>
          </div>
          
          <button
            onClick={onClose}
            className="w-10 h-10 flex items-center justify-center text-white/60 hover:text-white transition-colors relative"
          >
            <X className="mt-4 w-5 h-5 pointer-events-none" />
          </button>
        </div>


        {/* Concept Info */}
        <div className="bg-white/10 rounded-xl p-4 mb-6">
          <div className="flex flex-wrap gap-2 mb-4">
            {Array.isArray(concept?.label) && concept.label.map((label, index) => (
              <span
                key={index}
                className="px-3 py-1 bg-blue-500/20 text-blue-300 rounded-full text-sm font-medium"
              >
                {label}
              </span>
            ))}
          </div>
          
          <h3 className="text-lg font-semibold text-white mb-3">Explanation</h3>
          <div className="text-white/80 text-sm leading-relaxed prose prose-invert">
          <ReactMarkdown>{concept.explanation}</ReactMarkdown>
        </div>
        </div>
        {/* Similar Concepts */}
        <div className="bg-white/5 rounded-xl p-4 mb-6">
          <h3 className="text-lg font-semibold text-white mb-3">Similar Concepts</h3>
          <ul className="list-disc list-inside text-white/80 text-sm space-y-1">
            {similarConcepts.map((c, i) => (
              <li key={i}>{c?.label[0]}</li>  // display first label for brevity
            ))}
          </ul>
        </div>

        {/* Next Concepts */}
        <div className="bg-white/5 rounded-xl p-4 mb-6">
          <h3 className="text-lg font-semibold text-white mb-3">Next Concepts</h3>
          <ul className="list-disc list-inside text-white/80 text-sm space-y-1">
            {nextConcepts.map((c, i) => (
              <li key={i}>{c?.label[0]}</li>
            ))}
          </ul>
        </div>

        {/* Action Buttons */}
        <div className="flex space-x-3 mb-6">
          <button
            onClick={onShowChunks}
            className="flex-1 flex items-center justify-center space-x-2 px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors"
          >
            <Eye className="w-4 h-4" />
            <span>View Chunks</span>
          </button>
        </div>

        {/* Source Chunks */}
        {showChunks && (
          <div className="space-y-4">
            <h3 className="text-lg font-semibold text-white flex items-center">
              <FileText className="w-5 h-5 mr-2" />
              Source Chunks ({chunks.length})
            </h3>
            
            <div className="space-y-3">
              {chunks.map((chunk) => {
                const isExpanded = expandedChunks.has(chunk.id);
                
                return (
                  <div key={chunk.id} className="bg-white/5 rounded-lg border border-white/10">
                    <button
                      onClick={() => toggleChunk(chunk.id)}
                      className="w-full p-4 text-left hover:bg-white/5 transition-colors"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-3">
                          <div className={`p-2 rounded-lg ${
                            chunk.doc_type === 'code' 
                              ? 'bg-purple-500/20 text-purple-300' 
                              : 'bg-teal-500/20 text-teal-300'
                          }`}>
                            {getChunkIcon(chunk.doc_type)}
                          </div>
                          <div>
                            <div className="font-medium text-white">
                              {/* file_name is set for code chunks only; doc
                                  chunks fall back to their source file. */}
                              {chunk.file_name || chunk.source}
                            </div>
                            <div className="text-sm text-white/60">
                              {chunk.doc_type} • {chunk.source}
                            </div>
                          </div>
                        </div>
                        {isExpanded ? (
                          <ChevronDown className="w-5 h-5 text-white/60" />
                        ) : (
                          <ChevronRight className="w-5 h-5 text-white/60" />
                        )}
                      </div>
                    </button>
                    
                    {isExpanded && (
                      <div className="px-4 pb-4">
                        <div className="bg-black/30 rounded-lg p-3">
                          <pre className="text-sm text-white/80 whitespace-pre-wrap font-mono overflow-x-auto">
                            {formatContent(chunk.content, chunk.doc_type)}
                          </pre>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};