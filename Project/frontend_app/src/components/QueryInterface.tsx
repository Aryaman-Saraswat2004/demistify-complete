'use client'
import React, { useState, useEffect } from 'react';
import { Search, Send, FileText, Code, Loader2 } from 'lucide-react';

interface QueryInterfaceProps {
  userId:string
  onQuery: (query: string, selectedIntent:string) => void;
  isLoading: boolean;
  uploadedFiles: File[];
}

interface FileSummary {
  total_unique_files: number;
  code_files_count: number;
  doc_files_count: number;
}

export const QueryInterface: React.FC<QueryInterfaceProps> = ({ 
  userId,
  onQuery, 
  isLoading, 
  uploadedFiles 
}) => {
  const [query, setQuery] = useState('');
  const [selectedIntent, setSelectedIntent] = useState<'code_to_doc' | 'doc_to_code' | 'auto'>('auto');
  const [fileSummary, setFileSummary] = useState<FileSummary | null>(null);

useEffect(() => {
  const fetchFileSummary = async () => {
    //console.log('Fetching file summary...');
    try {
      const res = await fetch(
        `${process.env.NEXT_PUBLIC_BACKEND_URL}/file-summary?user_id=${encodeURIComponent(userId)}`
      );
      const data = await res.json();
      //console.log("File summary:", data);
      setFileSummary(data);
    } catch (err) {
      console.error('Failed to fetch file summary:', err);
    }
  };

  if (userId) {
    fetchFileSummary();
  }
}, [userId]);

  const submit = () => {
    if (query.trim() && !isLoading) {
      onQuery(query.trim(), selectedIntent);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    submit();
  };

  // A <textarea> doesn't submit its form on Enter the way an <input> does, so
  // the reflexive "type question, hit Enter" just inserted a newline and looked
  // broken. Enter submits; Shift+Enter still inserts a newline for anyone who
  // genuinely wants a multi-line query.
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  // Deliberately phrased against what's actually indexed for the demo (this
  // repo's own backend + README). The previous set asked about an
  // authentication system and a database connection, neither of which exists
  // in the indexed corpus -- clicking one produced a thin, unconvincing graph,
  // which is the worst possible thing for a one-click affordance to do.
  const exampleQueries = [
    "How does the app explain a concept to the user?",
    "What happens end to end when a user submits a query?",
    "How does the retriever re-rank results by intent?",
    "How is reading order inferred between concepts?",
    "How is the FAISS index built and searched?",
  ];

  const intentOptions = [
    { id: 'auto' as const, label: 'Auto-detect', description: 'Let AI determine the best approach' },
    { id: 'code_to_doc' as const, label: 'Code → Documentation', description: 'Explain code with documentation' },
    { id: 'doc_to_code' as const, label: 'Documentation → Code', description: 'Find code from descriptions' }
  ];

  return (
    <div className="max-w-4xl mx-auto">
      <div className="text-center mb-12">
        <h2 className="text-4xl font-bold text-white mb-4">Ask Questions</h2>
        <p className="text-xl text-white/70">
          Query your uploaded content to discover relationships and explanations
        </p>
      </div>

      {/* Files Summary */}
      <div className="bg-white/10 backdrop-blur-md rounded-xl p-6 mb-8">
        <h3 className="text-lg font-semibold text-white mb-4 flex items-center">
          <FileText className="w-5 h-5 mr-2" />
          Uploaded Content
        </h3>
        {fileSummary ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="text-center">
              <div className="text-2xl font-bold text-blue-400">{fileSummary.total_unique_files}</div>
              <div className="text-white/60 text-sm">Files</div>
            </div>
            <div className="text-center">
              <div className="text-2xl font-bold text-purple-400">{fileSummary.code_files_count}</div>
              <div className="text-white/60 text-sm">Code Files</div>
            </div>
            <div className="text-center">
              <div className="text-2xl font-bold text-teal-400">{fileSummary.doc_files_count}</div>
              <div className="text-white/60 text-sm">Documentation</div>
            </div>
          </div>
        ) : (
          <div className="text-white/60 text-sm">Loading file summary...</div>
        )}
      </div>


      {/* Intent Selection */}
      <div className="bg-white/10 backdrop-blur-md rounded-xl p-6 mb-8">
        <h3 className="text-lg font-semibold text-white mb-4">Query Intent</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {intentOptions.map((option) => (
            <button
              key={option.id}
              onClick={() => setSelectedIntent(option.id)}
              className={`p-4 rounded-lg border-2 transition-all duration-200 text-left ${
                selectedIntent === option.id
                  ? 'border-blue-400 bg-blue-400/10 text-white'
                  : 'border-white/20 bg-white/5 text-white/70 hover:border-white/40 hover:bg-white/10'
              }`}
            >
              <div className="font-medium mb-1">{option.label}</div>
              <div className="text-sm opacity-70">{option.description}</div>
            </button>
          ))}
        </div>
      </div>

      {/* Query Form */}
      <form onSubmit={handleSubmit} className="bg-white/10 backdrop-blur-md rounded-xl p-6 mb-8">
        <div className="relative">
          <Search className="absolute left-4 top-4 w-5 h-5 text-white/50" />
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask anything about your uploaded content...  (Enter to search, Shift+Enter for a new line)"
            className="w-full pl-12 pr-16 py-4 bg-white/10 border border-white/20 rounded-lg text-white placeholder-white/50 resize-none focus:outline-none focus:ring-2 focus:ring-blue-400 focus:border-transparent min-h-[120px]"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={!query.trim() || isLoading}
            className="absolute right-3 bottom-3 p-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {isLoading ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : (
              <Send className="w-5 h-5" />
            )}
          </button>
        </div>
      </form>

      {/* Example Queries */}
      <div className="bg-white/10 backdrop-blur-md rounded-xl p-6">
        <h3 className="text-lg font-semibold text-white mb-4">Example Queries</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {exampleQueries.map((example, index) => (
            <button
              key={index}
              onClick={() => setQuery(example)}
              className="p-3 text-left bg-white/5 rounded-lg text-white/70 hover:bg-white/10 hover:text-white transition-all duration-200 border border-white/10"
              disabled={isLoading}
            >
              <div className="flex items-start space-x-2">
                <Code className="w-4 h-4 mt-0.5 flex-shrink-0" />
                <span className="text-sm">{example}</span>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};