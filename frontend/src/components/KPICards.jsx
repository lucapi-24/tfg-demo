const metrics = [
  { label: 'Bitrate (BPP)', value: '0.128', unit: 'bpp', trend: '-12%', trendUp: false },
  { label: 'PSNR', value: '38.42', unit: 'dB', trend: '+2.1%', trendUp: true },
  { label: 'SSIM', value: '0.974', unit: '', trend: '+0.8%', trendUp: true },
  { label: 'Latency', value: '42', unit: 'ms', trend: '-5%', trendUp: false },
];

export default function KPICards() {
  return (
    <div className="grid grid-cols-4 gap-4">
      {metrics.map((m) => (
        <div key={m.label} className="bg-navy-800 border border-navy-600 rounded-xl p-4">
          <p className="text-xs text-text-muted mb-1">{m.label}</p>
          <div className="flex items-baseline gap-1.5">
            <span className="text-2xl font-semibold text-text-primary">{m.value}</span>
            {m.unit && <span className="text-xs text-text-muted">{m.unit}</span>}
          </div>
          <div className={`flex items-center gap-1 mt-2 text-xs ${m.trendUp ? 'text-success' : 'text-danger'}`}>
            <span>{m.trendUp ? '↑' : '↓'}</span>
            <span>{m.trend}</span>
            <span className="text-text-muted ml-1">vs baseline</span>
          </div>
        </div>
      ))}
    </div>
  );
}
