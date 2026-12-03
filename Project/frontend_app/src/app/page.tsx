'use client'
import React from 'react';
import { useRouter } from 'next/navigation';
import { Upload, Search, Brain, Compass, FileText, Zap, Users, HardDrive, RotateCcw,  ArrowRight, Menu, X} from 'lucide-react';
import { SignInButton, SignUpButton, UserButton, useAuth } from "@clerk/nextjs";

function App() {
  const { isSignedIn } = useAuth();
  const [isMenuOpen, setIsMenuOpen] = React.useState(false);
  const router = useRouter();

  // Start warming the backend the moment anyone lands on the page.
  //
  // This probe was originally motivated by a hosted free instance that spun
  // down after idling; that deployment is gone and Demistify now runs on
  // localhost. The probe is kept because it still pays for itself: the first
  // request a backend serves is its most expensive one (the embedder loads
  // and the example queries are pre-embedded at startup), and the dashboard
  // only pings on mount, by which point the visitor is seconds from querying.
  // Firing here overlaps that warm-up with reading the page and signing in --
  // the longest stretch of human time in the flow.
  //
  // Fire-and-forget on purpose: a failed ping must never block rendering, and
  // the real request will surface any genuine error properly.
  React.useEffect(() => {
    fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/keep-alive`).catch(() => {});
  }, []);
  const features = [
    {
      icon: Upload,
      title: "Upload & Search Across Your Code and Docs",
      description: "Upload codebases (ZIPs), PDFs, Markdown, or even just pasted text. Ask natural language questions like 'Where is token validation implemented?' or 'What does update_user_info actually do?'"
    },
    {
      icon: Brain,
      title: "Auto-Generated Concept Maps",
      description: "See a visual graph of related concepts extracted from your code and docs. Each node represents a core idea or function. Click a node to read what it does — powered by LLM or extractive summaries."
    },
    {
      icon: Compass,
      title: "Tailored to Your Intent",
      description: "Automatically detects whether you're asking for documentation about a piece of code or code that implements a certain functionality. Returns results weighted accordingly."
    },
    {
      icon: FileText,
      title: "Unified View of Multi-Format Inputs",
      description: "All content — code, PDFs, markdown, or plain text — is parsed, chunked, and indexed. Concept clusters combine chunks from across file types with full source info tracking."
    },
    {
      icon: Zap,
      title: "Smart Clustering & Visual Navigation",
      description: "Uses HDBSCAN to group concepts by meaning — no fixed number of clusters, and chunks that don't cohere are labelled honestly rather than forced into a topic. Positions come from a PCA projection into 2D, with concept labels derived by class-based TF-IDF."
    },
    {
      icon: Users,
      title: "Per-User Local Indexing",
      description: "Each signed-in user gets their own local index namespace, so uploads and queries stay separate per account. This is a localhost demo boundary, not production-grade multi-tenant authorization."
    },
    {
      icon: HardDrive,
      title: "Local-First Index Storage",
      description: "FAISS indexes live on local disk for the normal localhost workflow, cached in-process for fast retrieval. Optional Supabase synchronization exists but stays dormant unless it is explicitly configured."
    },
    {
      icon: RotateCcw,
      title: "Reset or Refresh Anytime",
      description: "Clear your local index from the interface when you need a clean slate. Because it is destructive, clearing asks for confirmation before it runs. Useful when re-uploading updated code or docs, or starting fresh with a new codebase."
    }
  ];

  return (
    <div className="min-h-screen bg-slate-900">
      {/* Navigation */}
      <nav className="bg-slate-800/50 backdrop-blur-lg border-b border-slate-700/50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center h-16">
            <div className="flex items-center">
              <div className="flex-shrink-0">
                <h1 className="text-2xl font-bold bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent">
                  Demistify
                </h1>
              </div>
            </div>
            
            {/* Desktop Navigation */}
            <div className="hidden md:block">
              <div className="ml-10 flex items-baseline space-x-4">
                <a href="#features" className="text-slate-300 hover:text-white px-3 py-2 rounded-md text-sm font-medium transition-colors">Features</a>
                <a href="#how-it-works" className="text-slate-300 hover:text-white px-3 py-2 rounded-md text-sm font-medium transition-colors">How it Works</a>
              </div>
            </div>

            {/* Desktop auth buttons */}
            <div className="hidden md:block">
              <div className="ml-4 flex items-center md:ml-6 space-x-3">
                {!isSignedIn && (<>
                <SignInButton mode="modal" forceRedirectUrl={'/dashboard'}>
                  <button className="text-slate-300 hover:text-white px-4 py-2 rounded-md text-sm font-medium">
                    Log In
                  </button>
                </SignInButton>
                <SignUpButton mode="modal" forceRedirectUrl={'/dashboard'}>
                  <button className="bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 text-white px-4 py-2 rounded-md text-sm font-medium">
                    Sign Up
                  </button>
                </SignUpButton>
              </>)}
              {/* Show this when user IS signed in */}
              {isSignedIn && (<>
                {/* User profile menu with sign-out option */}
                <UserButton />
              </>)}
              </div>
            </div>

            {/* Mobile menu toggle */}
            <div className="md:hidden">
              <button
                type="button"
                onClick={() => setIsMenuOpen((open) => !open)}
                aria-label={isMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
                aria-expanded={isMenuOpen}
                className="text-slate-300 hover:text-white p-2 rounded-md transition-colors"
              >
                {isMenuOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
              </button>
            </div>

          </div>
        </div>

        {isMenuOpen && (
    <div className="md:hidden bg-slate-800/95 backdrop-blur-lg border-t border-slate-700/50">
    <div className="px-2 pt-2 pb-3 space-y-1">
      <a href="#features" className="text-slate-300 hover:text-white block px-3 py-2 rounded-md text-base font-medium">Features</a>
      <a href="#how-it-works" className="text-slate-300 hover:text-white block px-3 py-2 rounded-md text-base font-medium">How it Works</a>

      
      <div className="pt-4 pb-3 border-t border-slate-700/50">
        <div className="flex items-center px-3 space-x-3">
          {!isSignedIn && (<>
                <SignInButton mode="modal" forceRedirectUrl={'/dashboard'}>
                  <button className="text-slate-300 hover:text-white px-4 py-2 rounded-md text-sm font-medium">
                    Log In
                  </button>
                </SignInButton>
                <SignUpButton mode="modal" forceRedirectUrl={'/dashboard'}>
                  <button className="bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 text-white px-4 py-2 rounded-md text-sm font-medium">
                    Sign Up
                  </button>
                </SignUpButton>
              </>)}
              {/* Show this when user IS signed in */}
              {isSignedIn && (<>
                {/* User profile menu with sign-out option */}
                <UserButton />
              </>)}
        </div>
      </div>
    </div>
  </div>
)}
      </nav>

      {/* Hero Section */}
      <section className="relative bg-gradient-to-br from-slate-900 via-purple-900/20 to-slate-900 py-24 lg:py-36 overflow-visible">
        {/* Background decoration */}
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-purple-900/20 via-slate-900 to-slate-900"></div>
        <div className="absolute inset-0 bg-grid-slate-700/25 [mask-image:linear-gradient(0deg,white,rgba(255,255,255,0.6))]"></div>
        
        <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center">
            <h1 className="text-4xl md:text-6xl font-bold text-white mb-6 leading-tight">
              <span className="block">Unify. Understand.</span>
              <span className="block bg-gradient-to-r from-purple-400 via-pink-400 to-indigo-400 bg-clip-text text-transparent">
                Navigate.
              </span>
            </h1>
            <p className="text-xl md:text-2xl text-slate-300 mb-8 max-w-3xl mx-auto leading-relaxed">
              Turn your codebase and documentation into a searchable, interactive concept map.
              Ask questions in natural language and explore the concepts behind the answer.
            </p>
            <div className="flex flex-col sm:flex-row gap-4 justify-center items-center">
              <button
                onClick={() => router.push('/dashboard')}
                className="bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-700 hover:to-pink-700 text-white px-8 py-4 rounded-lg text-lg font-semibold transition-all transform hover:scale-105 shadow-lg hover:shadow-purple-500/25 flex items-center gap-2"
              >
                Get Started Free
                <ArrowRight size={20} />
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Features Section */}
      <section id="features" className="py-20 lg:py-32 bg-slate-800/50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              Powerful Features for Code Intelligence
            </h2>
            <p className="text-xl text-slate-300 max-w-3xl mx-auto">
              Everything you need to understand, navigate, and work with complex codebases and documentation.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-2 gap-8">
            {features.map((feature, index) => (
              <div
                key={index}
                className="bg-slate-800/80 backdrop-blur-sm rounded-xl p-8 shadow-xl hover:shadow-2xl hover:shadow-purple-500/10 transition-all duration-300 border border-slate-700/50 hover:border-purple-500/30 group"
              >
                <div className="flex items-start space-x-4">
                  <div className="flex-shrink-0">
                    <div className="w-12 h-12 bg-gradient-to-br from-purple-500/20 to-pink-500/20 rounded-lg flex items-center justify-center group-hover:from-purple-500/30 group-hover:to-pink-500/30 transition-all border border-purple-500/20">
                      <feature.icon className="w-6 h-6 text-purple-400" />
                    </div>
                  </div>
                  <div className="flex-1">
                    <h3 className="text-xl font-semibold text-white mb-3">
                      {feature.title}
                    </h3>
                    <p className="text-slate-300 leading-relaxed">
                      {feature.description}
                    </p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* How It Works Section */}
      <section id="how-it-works" className="py-20 lg:py-32 bg-slate-900">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center mb-16">
            <h2 className="text-3xl md:text-4xl font-bold text-white mb-4">
              How Demistify Works
            </h2>
            <p className="text-xl text-slate-300 max-w-3xl mx-auto">
              Simple steps to transform your code and docs into an intelligent knowledge base.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            <div className="text-center">
              <div className="w-16 h-16 bg-gradient-to-br from-purple-500/20 to-pink-500/20 rounded-full flex items-center justify-center mx-auto mb-6 border border-purple-500/20">
                <Upload className="w-8 h-8 text-purple-400" />
              </div>
              <h3 className="text-xl font-semibold text-white mb-4">1. Upload Your Content</h3>
              <p className="text-slate-300">
                Upload codebases, PDFs, markdown files, or paste text directly. We support multiple formats and file types.
              </p>
            </div>
            
            <div className="text-center">
              <div className="w-16 h-16 bg-gradient-to-br from-indigo-500/20 to-purple-500/20 rounded-full flex items-center justify-center mx-auto mb-6 border border-indigo-500/20">
                <Brain className="w-8 h-8 text-indigo-400" />
              </div>
              <h3 className="text-xl font-semibold text-white mb-4">2. AI Processing</h3>
              <p className="text-slate-300">
                Retrieval and clustering analyse your content, group it into labelled concepts, and connect those concepts by meaning and by source order.
              </p>
            </div>
            
            <div className="text-center">
              <div className="w-16 h-16 bg-gradient-to-br from-pink-500/20 to-rose-500/20 rounded-full flex items-center justify-center mx-auto mb-6 border border-pink-500/20">
                <Search className="w-8 h-8 text-pink-400" />
              </div>
              <h3 className="text-xl font-semibold text-white mb-4">3. Ask & Explore</h3>
              <p className="text-slate-300">
                Ask natural language questions and explore visual concept maps to understand your codebase like never before.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
        <footer className="bg-slate-950 text-white py-12 border-t border-slate-800">
        <div className="max-w-3xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col items-center text-center">
            <h3 className="text-2xl font-bold bg-gradient-to-r from-purple-400 to-pink-400 bg-clip-text text-transparent mb-4">
            Demistify
            </h3>
            <p className="text-slate-400 mb-6 max-w-md">
            Turn your codebase and documentation into a searchable, interactive concept map.
            </p>

        </div>
        </footer>

    </div>
  );
}

export default App;