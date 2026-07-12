export default function HyperpriorMap({ mapUrl, shape }) {
  return (
    <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-medium text-text-primary">Hyperprior Map</h3>
        {shape && (
          <span className="text-[10px] text-text-muted px-2 py-1 rounded bg-navy-700">
            {shape[0]}×{shape[1]}×{shape[2]}
          </span>
        )}
      </div>

      <div className="relative bg-navy-900 rounded-lg overflow-hidden">
        {mapUrl ? (
          <img src={mapUrl} alt="Hyper-latent activation heatmap" className="w-full h-auto" style={{ imageRendering: 'pixelated' }} />
        ) : (
          <div className="h-32 flex items-center justify-center text-text-muted text-xs">
            No hyper-latent data
          </div>
        )}
      </div>
    </div>
  );
}
