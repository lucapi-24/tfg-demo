import { useState, useEffect, useCallback } from 'react'

export default function DualPaneViewer({ originalSrc, reconstructedSrc }) {
  const [expanded, setExpanded] = useState(null);

  const close = useCallback(() => setExpanded(null), []);

  useEffect(() => {
    if (!expanded) return;
    const handler = (e) => { if (e.key === 'Escape') close(); };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [expanded, close]);

  return (
    <>
      <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-text-primary">Image Reconstruction</h3>
          <div className="flex gap-2 text-xs">
            <span className="px-2 py-1 rounded bg-cyan-400/10 text-cyan-400">Original</span>
            <span className="px-2 py-1 rounded bg-navy-600 text-text-secondary">Reconstructed</span>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div className="aspect-[4/3] bg-navy-700 rounded-lg border border-navy-500 overflow-hidden">
            {originalSrc ? (
              <img
                src={originalSrc}
                alt="Source"
                className="w-full h-full object-contain cursor-pointer"
                onClick={() => setExpanded('original')}
              />
            ) : (
              <div className="flex h-full items-center justify-center p-4 text-center">
                <div>
                  <svg className="w-12 h-12 mx-auto mb-2 text-navy-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.41a2.25 2.25 0 013.182 0l2.909 2.91m-18 3.75h16.5a1.5 1.5 0 001.5-1.5V6a1.5 1.5 0 00-1.5-1.5H3.75A1.5 1.5 0 002.25 6v12a1.5 1.5 0 001.5 1.5zm10.5-11.25h.008v.008h-.008V8.25zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0z" />
                  </svg>
                  <p className="text-xs text-text-muted">Source Image</p>
                  <p className="text-[10px] text-text-muted mt-1">Upload a file to preview</p>
                </div>
              </div>
            )}
          </div>
          <div className="aspect-[4/3] bg-navy-700 rounded-lg border border-navy-500 overflow-hidden">
            {reconstructedSrc ? (
              <img
                src={reconstructedSrc}
                alt="Reconstructed"
                className="w-full h-full object-contain cursor-pointer"
                onClick={() => setExpanded('reconstructed')}
              />
            ) : (
              <div className="flex h-full items-center justify-center p-4 text-center">
                <div>
                  <svg className="w-12 h-12 mx-auto mb-2 text-cyan-400/50" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.41a2.25 2.25 0 013.182 0l2.909 2.91m-18 3.75h16.5a1.5 1.5 0 001.5-1.5V6a1.5 1.5 0 00-1.5-1.5H3.75A1.5 1.5 0 002.25 6v12a1.5 1.5 0 001.5 1.5zm10.5-11.25h.008v.008h-.008V8.25zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0z" />
                  </svg>
                  <p className="text-xs text-text-muted">Reconstructed Output</p>
                  <p className="text-[10px] text-text-muted mt-1">Run compression to preview</p>
                </div>
              </div>
            )}
          </div>
        </div>
        <div className="flex items-center justify-center gap-4 mt-3 text-xs text-text-muted">
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded bg-success inline-block" /> Channel 1 (R)</span>
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded bg-cyan-400 inline-block" /> Channel 2 (G)</span>
          <span className="flex items-center gap-1"><span className="w-2 h-2 rounded bg-warning inline-block" /> Channel 3 (B)</span>
        </div>
      </div>

      {expanded && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center cursor-pointer"
          onClick={close}
        >
          <img
            src={expanded === 'original' ? originalSrc : reconstructedSrc}
            alt={expanded === 'original' ? 'Original' : 'Reconstructed'}
            className="max-w-[95vw] max-h-[95vh] object-contain cursor-default"
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </>
  );
}
