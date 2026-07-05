export default function LatentSpaceViewer() {
  const rows = 8;
  const cols = 16;
  const cells = Array.from({ length: rows * cols }, (_, i) => ({
    value: Math.random() * 0.7 + 0.15,
  }));

  return (
    <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-medium text-text-primary">Latent Space</h3>
        <span className="text-[10px] text-text-muted px-2 py-1 rounded bg-navy-700">16 × 8 × 256</span>
      </div>
      <div className="grid gap-[1.5px]" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
        {cells.map((cell, i) => (
          <div
            key={i}
            className="aspect-square rounded-sm"
            style={{ backgroundColor: `rgba(6, 182, 212, ${cell.value})` }}
          />
        ))}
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
        <span className="text-[10px] text-text-muted">Feature Tensor (3D → 2D Projection)</span>
      </div>
    </div>
  );
}
