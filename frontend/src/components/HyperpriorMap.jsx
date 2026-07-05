export default function HyperpriorMap() {
  const rows = 6;
  const cols = 12;
  const muCells = Array.from({ length: rows * cols }, () => Math.random() * 0.8 + 0.1);
  const sigmaCells = Array.from({ length: rows * cols }, () => Math.random() * 0.6 + 0.1);

  return (
    <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-medium text-text-primary">Hyperprior Map</h3>
        <span className="text-[10px] text-text-muted px-2 py-1 rounded bg-navy-700">μ | σ Distribution</span>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div>
          <p className="text-[10px] font-medium text-text-muted mb-2 text-center">μ (Mean)</p>
          <div className="grid gap-[1.5px]" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
            {muCells.map((v, i) => (
              <div key={i} className="aspect-square rounded-sm" style={{ backgroundColor: `rgba(6, 182, 212, ${v})` }} />
            ))}
          </div>
        </div>
        <div>
          <p className="text-[10px] font-medium text-text-muted mb-2 text-center">σ (Std Dev)</p>
          <div className="grid gap-[1.5px]" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
            {sigmaCells.map((v, i) => (
              <div key={i} className="aspect-square rounded-sm" style={{ backgroundColor: `rgba(245, 158, 11, ${v})` }} />
            ))}
          </div>
        </div>
      </div>

      <div className="flex items-center gap-4 mt-3 text-[10px] text-text-muted justify-center">
        <span className="flex items-center gap-1"><span className="w-3 h-2 rounded-sm bg-cyan-400 inline-block" /> μ</span>
        <span className="flex items-center gap-1"><span className="w-3 h-2 rounded-sm bg-warning inline-block" /> σ</span>
        <span className="flex items-center gap-1 text-text-muted">Entropy Estimation</span>
      </div>
    </div>
  );
}
