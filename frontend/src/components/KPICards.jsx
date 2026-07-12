function formatSize(bytes) {
  if (bytes == null) return '--';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function KPICards({ metrics }) {
  const items = [
    { label: 'PSNR', value: metrics?.psnr, unit: 'dB', decimals: 2 },
    { label: 'SSIM', value: metrics?.ssim, unit: '', decimals: 4 },
    { label: 'Bitrate (BPP)', value: metrics?.bpp, unit: 'bpp', decimals: 4 },
    { label: 'Latency', value: metrics?.latency_ms, unit: 'ms', decimals: 1 },
    { label: 'Compression', value: metrics?.compression_ratio, unit: ':1', decimals: 2 },
  ];

  return (
    <div className="grid grid-cols-5 gap-4">
      {items.map((m) => (
        <div key={m.label} className="bg-navy-800 border border-navy-600 rounded-xl p-4">
          <p className="text-xs text-text-muted mb-1">{m.label}</p>
          <div className="flex items-baseline gap-1.5">
            <span className="text-2xl font-semibold text-text-primary">
              {m.value != null ? m.value.toFixed(m.decimals) : '--'}
            </span>
            {m.unit && <span className="text-xs text-text-muted">{m.unit}</span>}
          </div>
          {metrics && m.label === 'Compression' && (
            <div className="text-[10px] text-text-muted mt-1">
              Compressed: {formatSize(metrics.compressed_size)}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
