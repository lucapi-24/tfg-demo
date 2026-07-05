import { useState, useEffect } from 'react';

const architectureMap = {
  'ai_v2': 'vanilla',
  'ai_v3': 'vae',
  'ai_v5': 'vanilla',
  'ai_hyperprior': 'hyperprior',
};

const architectureInfo = {
  vanilla: { label: 'Vanilla AE', icon: '⊕', desc: 'Standard Bottleneck' },
  vae: { label: 'Variational AE', icon: '∇', desc: 'Probabilistic Latent Space' },
  hyperprior: { label: 'AE Hyperprior', icon: '⊡', desc: 'Entropy Coding Optimization' },
};

export default function Sidebar({ selectedArchitecture, onArchitectureSelect, selectedModel, onModelSelect, models }) {
  const [filteredModels, setFilteredModels] = useState([]);

  useEffect(() => {
    // Filter models by selected architecture
    const filtered = models.filter(model => {
      const arch = architectureMap[model.service];
      return arch === selectedArchitecture;
    });
    setFilteredModels(filtered);
  }, [selectedArchitecture, models]);

  return (
    <aside className="w-64 bg-navy-800 border-r border-navy-600 flex flex-col shrink-0">
      <div className="p-5 border-b border-navy-600">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-cyan-400/20 flex items-center justify-center">
            <span className="text-cyan-400 text-lg font-bold">N</span>
          </div>
          <div>
            <h1 className="text-sm font-semibold text-text-primary leading-tight">Neural Compression</h1>
            <p className="text-[11px] text-text-muted">Research Lab</p>
          </div>
        </div>
      </div>

      <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
        {/* Architecture Selection */}
        <p className="text-[11px] font-medium text-text-muted uppercase tracking-wider px-3 pb-2 pt-1">Architectures</p>
        {Object.entries(architectureInfo).map(([archId, archData]) => (
          <button
            key={archId}
            onClick={() => onArchitectureSelect(archId)}
            className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-all ${
              selectedArchitecture === archId
                ? 'bg-cyan-400/10 text-cyan-400 border border-cyan-400/20'
                : 'text-text-secondary hover:bg-navy-700 hover:text-text-primary border border-transparent'
            }`}
          >
            <span className="text-base font-mono w-5 text-center">{archData.icon}</span>
            <div className="text-left">
              <p className="text-sm font-medium">{archData.label}</p>
              <p className="text-[10px] text-text-muted">{archData.desc}</p>
            </div>
          </button>
        ))}

        {/* Model Selection */}
        {filteredModels.length > 0 && (
          <div className="mt-4 pt-4 border-t border-navy-600">
            <p className="text-[11px] font-medium text-text-muted uppercase tracking-wider px-3 pb-2 pt-1">Models</p>
            {filteredModels.map((model) => (
              <button
                key={model.id}
                onClick={() => onModelSelect(model)}
                className={`w-full text-left px-3 py-2.5 rounded-lg text-xs transition-all ${
                  selectedModel?.id === model.id
                    ? 'bg-cyan-400/10 text-cyan-400 border border-cyan-400/20'
                    : 'text-text-secondary hover:bg-navy-700 hover:text-text-primary border border-transparent'
                }`}
              >
                <p className="font-medium truncate">{model.name}</p>
                <p className="text-[9px] text-text-muted">{model.service}</p>
              </button>
            ))}
          </div>
        )}
      </nav>

      <div className="p-4 border-t border-navy-600">
        <div className="flex items-center gap-2 text-xs text-text-muted">
          <div className="w-2 h-2 rounded-full bg-success" />
          <span>System Ready</span>
        </div>
        <p className="text-[10px] text-text-muted mt-1">
          {selectedModel ? `Selected: ${selectedModel.id}` : 'Select a model'}
        </p>
      </div>
    </aside>
  );
}
