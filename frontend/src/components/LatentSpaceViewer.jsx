export default function LatentSpaceViewer({ latent, mapUrl }) {
  if (!latent) {
    return (
      <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-medium text-text-primary">Latent Space</h3>
          <span className="text-[10px] text-text-muted px-2 py-1 rounded bg-navy-700">— × — × —</span>
        </div>
        <div className="flex items-center justify-center h-32 text-xs text-text-muted">
          Compress an image to see the latent space
        </div>
      </div>
    );
  }

  const [h, w, c] = latent.shape;

  return (
    <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-medium text-text-primary">Latent Space</h3>
        <span className="text-[10px] text-text-muted px-2 py-1 rounded bg-navy-700">{w} × {h} × {c}</span>
      </div>
      <div className="relative bg-navy-900 rounded-lg overflow-hidden">
        {mapUrl ? (
          <img src={mapUrl} alt="Latent activation heatmap" className="w-full h-auto" style={{ imageRendering: 'pixelated' }} />
        ) : (
          <div className="h-32" />
        )}
      </div>
      <div className="flex items-center justify-between mt-3">
        <div className="flex items-center gap-2 text-[10px] text-text-muted">
          <span className="flex items-center gap-1">
            <span className="w-3 h-2 rounded-sm bg-navy-900 inline-block" /> Low Act.
          </span>
          <span className="flex items-center gap-1">
            <span className="w-3 h-2 rounded-sm bg-cyan-400 inline-block" /> High Act.
          </span>
        </div>
        <span className="text-[10px] text-text-muted">Mean activation across {c} channels</span>
      </div>
    </div>
  );
}
