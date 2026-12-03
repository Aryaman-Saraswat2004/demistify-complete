'use client'
import React, { useState, useCallback } from 'react';
import { Upload, File, FileText, Archive, X, CheckCircle } from 'lucide-react';

// Mirrors MAX_UPLOAD_MB in routers/upload.py. The server is authoritative;
// this copy exists so the UI can warn up front and reject before uploading.
const MAX_UPLOAD_MB = 25;

interface FileUploadProps {
  onFilesUploaded: (files: File[]) => void;
  onTextInput: (text: string) => void;
  userId: string
}

export const FileUpload: React.FC<FileUploadProps> = ({ onFilesUploaded, onTextInput, userId }) => {
  const [dragActive, setDragActive] = useState(false);
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [textInput, setTextInput] = useState('');
  const [activeTab, setActiveTab] = useState<'files' | 'text'>('files');
  const [isUploading, setIsUploading] = useState(false);
  const [isClearing, setIsClearing] = useState(false);
  // Clearing deletes the index from local disk *and* Supabase, and there is no
  // undo -- the only way back is re-indexing every source file. One stray
  // click destroyed a prepared demo dataset, so the button now has to be
  // pressed twice, and says what it is about to do in between.
  const [confirmClear, setConfirmClear] = useState(false);
  const [isTextUploading, setIsTextUploading] = useState(false);
  const [indexingQueued, setIndexingQueued] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [indexStatus, setIndexStatus] = useState<string | null>(null);

  /** How many chunks the currently readable index holds, or null if unknown.
   *
   * Progress is measured in CHUNKS, not unique file names. File names are the
   * wrong unit: /upload-text always labels its content "pasted_text", and a
   * re-uploaded archive repeats names the index already has, so appending real
   * content can leave total_unique_files completely unchanged while the upload
   * genuinely succeeded. Chunk count moves whenever chunks are appended. */
  const readIndexedChunks = async (): Promise<number | null> => {
    try {
      const r = await fetch(
        `${process.env.NEXT_PUBLIC_BACKEND_URL}/file-summary?user_id=${encodeURIComponent(userId)}`
      );
      if (!r.ok) return null;
      return (await r.json())?.total_chunks ?? 0;
    } catch {
      return null;
    }
  };

  /** Poll /file-summary until the index holds the chunks this upload queued.
   *
   * Indexing is a background task, so /upload returns "queued" immediately and
   * the UI previously said nothing further. Indexing is CPU-bound, and on a
   * slow machine a few hundred chunks take a minute or more (measured on the
   * former 0.1 vCPU hosted instance), which is indistinguishable from a hang if
   * nothing on screen moves.
   *
   * The target is absolute -- the baseline read BEFORE the upload POST plus the
   * num_chunks the upload endpoints reported. Waiting for a specific number
   * beats watching for a count to stop changing: "stopped growing" cannot tell
   * a finished job apart from one that never started, and it silently fails
   * whenever the file count does not move. */
  const trackIndexing = async (targetChunks: number) => {
    let latest = (await readIndexedChunks()) ?? 0;

    setIndexStatus('Indexing…');
    for (let poll = 1; poll <= 80; poll++) {
      await new Promise((res) => setTimeout(res, 3000));
      const total = await readIndexedChunks();
      if (total !== null && total > latest) latest = total;

      if (latest >= targetChunks) {
        setIndexStatus(`Done — ${latest} chunk${latest === 1 ? '' : 's'} indexed`);
        setTimeout(() => setIndexStatus(null), 6000);
        return;
      }
      setIndexStatus(`Indexing… ${latest}/${targetChunks} chunks (${poll * 3}s)`);
    }
    // Four minutes and the target was never reached. Say so plainly rather than
    // claiming Done: the job may still be running, or it may have failed in the
    // background, and this UI cannot tell those two apart.
    setIndexStatus(
      `Still indexing — ${latest}/${targetChunks} chunks so far. ` +
      `Large uploads can take several minutes.`
    );
    setTimeout(() => setIndexStatus(null), 8000);
  };

  const showQueuedBadge = (queuedChunks: number, targetChunks: number) => {
    if (queuedChunks <= 0) {
      // A successful queue really can report zero chunks: nothing rejects an
      // empty file or an archive with no indexable members, and the background
      // worker returns immediately on an empty list. The target would already
      // be met, so tracking would print a misleading "Done" for an upload that
      // added nothing.
      setIndexStatus('Nothing to index — no readable content was found in that upload.');
      setTimeout(() => setIndexStatus(null), 8000);
      return;
    }
    setIndexingQueued(true);
    setTimeout(() => setIndexingQueued(false), 4000);
    void trackIndexing(targetChunks);
  };

  const handleIndexFiles = async () => {
  if (uploadedFiles.length === 0 || isUploading) return;

  // Reject oversized files here, before spending time uploading them only to
  // be refused. The server enforces the same limit -- this is convenience, not
  // security.
  const tooBig = uploadedFiles.filter((f) => f.size > MAX_UPLOAD_MB * 1024 * 1024);
  if (tooBig.length > 0) {
    const names = tooBig
      .map((f) => `${f.name} (${(f.size / 1024 / 1024).toFixed(0)} MB)`)
      .join(', ');
    setErrorMessage(
      `Too large to index here: ${names}. The limit is ${MAX_UPLOAD_MB} MB — ` +
      `zip source files only, without node_modules, venv, build output or media.`
    );
    return;
  }

  setIsUploading(true);
  setErrorMessage(null);

  // Read the index size BEFORE the upload starts. Reading it afterwards races
  // the background worker: a small job can finish in the gap, and the tracker
  // then sees no growth at all and waits for something that already happened.
  const baselineChunks = (await readIndexedChunks()) ?? 0;

  try {
    // Upload all files in parallel — backend returns instantly (background task)
    const results = await Promise.all(
      uploadedFiles.map((file) => {
        const formData = new FormData();
        formData.append("file", file);
        formData.append("user_id", userId);
        return fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/upload`, {
          method: "POST",
          body: formData,
        }).then(async (res) => {
          if (!res.ok) {
            // Surface the server's own explanation. The size-limit rejection
            // (413) says exactly what is wrong and what to do about it, and
            // replacing that with a generic string throws away the only
            // useful information in the response.
            let detail = `Failed to upload ${file.name}`;
            try {
              const body = await res.json();
              if (typeof body?.detail === "string") detail = body.detail;
            } catch {
              // not JSON — keep the generic message
            }
            throw new Error(detail);
          }
          return res.json();
        });
      })
    );

    // Each /upload response reports how many chunks it queued; their sum is
    // exactly what the index should grow by.
    const queuedChunks = results.reduce(
      (sum: number, r: { num_chunks?: number }) => sum + Number(r?.num_chunks ?? 0),
      0
    );

    // Clear files and show instant success — indexing happens in background
    setUploadedFiles([]);
    showQueuedBadge(queuedChunks, baselineChunks + queuedChunks);
  } catch (error) {
    console.error("Error uploading files:", error);
    setErrorMessage(
      error instanceof Error
        ? error.message
        : "There was an error queuing one or more files for indexing."
    );
  } finally {
    setIsUploading(false);
  }
};

  const handleClearVectorstore = async () => {
  if (isClearing) return;

  // First press arms it, second press does it. Auto-disarms so the button
  // can't sit in a primed state waiting to catch someone out later.
  if (!confirmClear) {
    setConfirmClear(true);
    setErrorMessage(null);
    setTimeout(() => setConfirmClear(false), 5000);
    return;
  }
  setConfirmClear(false);
  setIsClearing(true);
  try {
    const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/refresh-index`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ user_id: userId }), // Pass userId in body
    });

    if (!response.ok) {
      throw new Error("Failed to clear vectorstore.");
    }

    const result = await response.json();
  } catch (error) {
    console.error("Error clearing vectorstore:", error);
    // alert("There was an error clearing the vectorstore.");
  } finally {
    setIsClearing(false);
  }
};


  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    const files = Array.from(e.dataTransfer.files);
    const validFiles = files.filter(file => 
      file.name.endsWith('.zip') || 
      file.name.endsWith('.pdf') || 
      file.name.endsWith('.md') ||
      file.type.startsWith('text/')
    );

    if (validFiles.length > 0) {
      setUploadedFiles(prev => [...prev, ...validFiles]);
      onFilesUploaded(validFiles);
    }
  }, [onFilesUploaded]);

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0) {
      setUploadedFiles(prev => [...prev, ...files]);
      onFilesUploaded(files);
    }
  };

  const removeFile = (index: number) => {
    setUploadedFiles(prev => prev.filter((_, i) => i !== index));
  };

  const handleTextSubmit = async () => {
    const trimmedText = textInput.trim();
    if (!trimmedText || isTextUploading) return;

    setIsTextUploading(true);
    setErrorMessage(null);

    // Same reason as the file path: the baseline has to predate the POST.
    const baselineChunks = (await readIndexedChunks()) ?? 0;

    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/upload-text`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          user_id: userId,
          text: trimmedText,
          label: "pasted_text",
        }),
      });

      if (!response.ok) {
        throw new Error("Failed to process text.");
      }

      const result = await response.json();
      const queuedChunks = Number(result?.num_chunks ?? 0);
      setTextInput(""); 
      onTextInput(trimmedText);
      showQueuedBadge(queuedChunks, baselineChunks + queuedChunks);
    } catch (error) {
      console.error("Error uploading text:", error);
      setErrorMessage("There was an error processing the pasted text.");
    } finally {
      setIsTextUploading(false);
    }
  };

  const getFileIcon = (fileName: string) => {
    if (fileName.endsWith('.zip')) return <Archive className="w-5 h-5 text-purple-500" />;
    if (fileName.endsWith('.pdf')) return <FileText className="w-5 h-5 text-red-500" />;
    if (fileName.endsWith('.md')) return <FileText className="w-5 h-5 text-blue-500" />;
    return <File className="w-5 h-5 text-gray-500" />;
  };

  return (
    <div className="w-full max-w-2xl mx-auto">
      {/* Size guidance, stated before the upload rather than after a failure.
          Indexing is CPU-bound: every chunk goes through a BERT forward pass,
          so time scales with how much source is in the archive, not with the
          zip's size on disk. */}
      <div className="mb-6 rounded-lg border border-amber-400/30 bg-amber-400/10 px-4 py-3 text-sm text-amber-100">
        <div className="font-medium">Keep uploads under {MAX_UPLOAD_MB} MB</div>
        <div className="mt-1 text-amber-100/80">
          Zip <span className="text-amber-200">source files only</span> — exclude{' '}
          <code className="text-amber-200">node_modules</code>,{' '}
          <code className="text-amber-200">venv</code>, build output and media.
          Every chunk gets embedded locally, so indexing time tracks how much
          code is inside, not the file size: a small project is seconds, a large
          one can take a few minutes. Progress is shown below.
        </div>
      </div>
      {errorMessage && (
        <div className="mb-6 flex items-start justify-between gap-4 rounded-lg border border-red-400/40 bg-red-400/10 px-4 py-3 text-sm text-red-200">
          <span>{errorMessage}</span>
          <button
            onClick={() => setErrorMessage(null)}
            className="text-red-200/70 hover:text-red-100"
            aria-label="Dismiss"
          >
            ✕
          </button>
        </div>
      )}
      {/* Tab Navigation */}
      <div className="flex mb-6 bg-white/10 backdrop-blur-md rounded-lg p-1">
        <button
          onClick={() => setActiveTab('files')}
          className={`flex-1 py-2 px-4 rounded-md transition-all duration-200 ${
            activeTab === 'files' 
              ? 'bg-white text-gray-900 shadow-md' 
              : 'text-white hover:bg-white/10'
          }`}
        >
          Upload Files
        </button>
        <button
          onClick={() => setActiveTab('text')}
          className={`flex-1 py-2 px-4 rounded-md transition-all duration-200 ${
            activeTab === 'text' 
              ? 'bg-white text-gray-900 shadow-md' 
              : 'text-white hover:bg-white/10'
          }`}
        >
          Paste Text
        </button>
      </div>

      {activeTab === 'files' ? (
        <div className="space-y-6">
          {/* File Upload Area */}
          <div
            className={`relative border-2 border-dashed rounded-xl p-8 transition-all duration-300 ${
              dragActive 
                ? 'border-blue-400 bg-blue-50/50 scale-105' 
                : 'border-white/30 bg-white/5 hover:bg-white/10'
            }`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
          >
            <input
              type="file"
              multiple
              accept=".zip,.pdf,.md,.txt"
              onChange={handleFileInput}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
            />
            
            <div className="text-center">
              <Upload className="w-12 h-12 text-white/70 mx-auto mb-4" />
              <h3 className="text-xl font-semibold text-white mb-2">
                Drop files here or click to browse
              </h3>
              <p className="text-white/60 mb-4">
                Supports .zip, .pdf, .md files and text documents
              </p>
              <div className="flex justify-center space-x-4 text-sm text-white/50">
                <span className="flex items-center"><Archive className="w-4 h-4 mr-1" /> ZIP</span>
                <span className="flex items-center"><FileText className="w-4 h-4 mr-1" /> PDF</span>
                <span className="flex items-center"><FileText className="w-4 h-4 mr-1" /> MD</span>
              </div>
            </div>
          </div>
            {/* Index File Button */}
          <div className="mt-6 flex justify-between items-center">
          <button
            onClick={handleIndexFiles}
            disabled={isUploading}
            className={`px-6 py-2 rounded-lg transition-all flex items-center gap-2 ${
              isUploading
                ? 'bg-blue-500 text-white cursor-not-allowed'
                : 'bg-green-600 hover:bg-green-700 text-white'
            }`}
          >
            {isUploading ? (
              <><span className="animate-spin inline-block w-4 h-4 border-2 border-white border-t-transparent rounded-full" />Uploading...</>
            ) : 'Index File'}
          </button>

          <button
            onClick={handleClearVectorstore}
            disabled={isClearing}
            className={`px-6 py-2 rounded-lg transition-colors ${
              isClearing
                ? 'bg-gray-400 text-white cursor-not-allowed'
                : confirmClear
                  ? 'bg-amber-500 hover:bg-amber-600 text-white ring-2 ring-amber-300'
                  : 'bg-red-600 hover:bg-red-700 text-white'
            }`}
          >
            {isClearing
              ? 'Clearing...'
              : confirmClear
                ? 'Delete everything? Click again'
                : 'Clear Vectorstore'}
          </button>
        </div>

        {indexingQueued && (
            <div className="mt-3 flex items-center gap-2 bg-green-500/20 border border-green-500/40 rounded-lg px-4 py-2 text-green-300 text-sm animate-pulse">
              <CheckCircle className="w-4 h-4" />
              Files queued — indexing has started. Wait for the indexing status to
              finish before relying on the new content in queries.
            </div>
          )}

          {/* Uploaded Files List */}
          {uploadedFiles.length > 0 && (
            <div className="bg-white/10 backdrop-blur-md rounded-xl p-6">
              <h4 className="text-lg font-semibold text-white mb-4">Documents Added for Indexing</h4>
              <div className="max-h-64 overflow-y-auto space-y-3 pr-2">
                {uploadedFiles.map((file, index) => (
                  <div key={index} className="flex items-center justify-between bg-white/10 rounded-lg p-3">
                    <div className="flex items-center space-x-3">
                      {getFileIcon(file.name)}
                      <div>
                        <p className="text-white font-medium">{file.name}</p>
                        <p className="text-white/60 text-sm">{(file.size / 1024).toFixed(1)} KB</p>
                      </div>
                    </div>
                    <button
                      onClick={() => removeFile(index)}
                      className="text-white/60 hover:text-red-400 transition-colors"
                    >
                      <X className="w-5 h-5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="bg-white/10 backdrop-blur-md rounded-xl p-6">
          <h4 className="text-lg font-semibold text-white mb-4">Paste Your Content</h4>
          <textarea
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            placeholder="Paste your code, documentation, or any text content here..."
            className="w-full h-64 bg-white/10 border border-white/20 rounded-lg p-4 text-white placeholder-white/50 resize-none focus:outline-none focus:ring-2 focus:ring-blue-400 focus:border-transparent"
          />
          <div className="mt-4 flex justify-between items-center">
          <button
          onClick={handleTextSubmit}
          disabled={!textInput.trim() || isTextUploading}
          className="px-6 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
        >
          {isTextUploading ? (
            <><span className="animate-spin inline-block w-4 h-4 border-2 border-white border-t-transparent rounded-full" />Processing...</>
          ) : 'Process Text'}
        </button>
          <button
            onClick={handleClearVectorstore}
            disabled={isClearing}
            className={`px-6 py-2 rounded-lg transition-colors ${
              isClearing
                ? 'bg-gray-400 text-white cursor-not-allowed'
                : confirmClear
                  ? 'bg-amber-500 hover:bg-amber-600 text-white ring-2 ring-amber-300'
                  : 'bg-red-600 hover:bg-red-700 text-white'
            }`}
          >
            {isClearing
              ? 'Clearing...'
              : confirmClear
                ? 'Delete everything? Click again'
                : 'Clear Vectorstore'}
          </button>
        </div>
        {indexingQueued && (
          <div className="mt-3 flex items-center gap-2 bg-green-500/20 border border-green-500/40 rounded-lg px-4 py-2 text-green-300 text-sm animate-pulse">
            <CheckCircle className="w-4 h-4" />
            Text queued — indexing has started. Wait for the indexing status to
            finish before relying on the new content in queries.
          </div>
        )}
        </div>
      )}

      {/* Background indexing status.
          Deliberately OUTSIDE the files/text branch. showQueuedBadge starts the
          tracker for pasted text as well, and the pasted-text copy tells the
          user to wait for this status -- so it has to be visible in both modes.
          Exactly one of these blocks exists. */}
      {indexStatus && (
        <div className="mt-3 flex items-center gap-2 bg-blue-500/20 border border-blue-500/40 rounded-lg px-4 py-2 text-blue-200 text-sm">
          <span className="animate-spin inline-block w-4 h-4 border-2 border-blue-200 border-t-transparent rounded-full" />
          {indexStatus}
        </div>
      )}
    </div>
  );
};