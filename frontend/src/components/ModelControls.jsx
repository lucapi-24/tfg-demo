import { useState, useEffect } from 'react';

export default function ModelControls() {
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('');
  const [loading, setLoading] = useState(true);
  const [qualityLevel, setQualityLevel] = useState(0.05);
  const [compressionRatio, setCompressionRatio] = useState(8);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchModels = async () => {
      try {
        setLoading(true);
        const response = await fetch('http://localhost:8080/models');
        if (!response.ok) {
          throw new Error('Failed to fetch models');
        }
        const data = await response.json();
        
        // Flatten models from all services
        const allModels = [];
        if (data && Array.isArray(data)) {
          data.forEach(serviceGroup => {
            if (serviceGroup.models && Array.isArray(serviceGroup.models)) {
              serviceGroup.models.forEach(model => {
                allModels.push({
                  id: model.id,
                  name: model.name,
                  service: serviceGroup.service
                });
              });
            }
          });
        }
        
        setModels(allModels);
        if (allModels.length > 0) {
          setSelectedModel(allModels[0].id);
        }
        setError(null);
      } catch (err) {
        console.error('Error fetching models:', err);
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

    fetchModels();
  }, []);

  const handleCompress = async () => {
    if (!selectedModel) {
      alert('Please select a model');
      return;
    }

    try {
      // Find which service has this model
      const model = models.find(m => m.id === selectedModel);
      if (!model) {
        alert('Model not found');
        return;
      }

      const response = await fetch(`http://localhost:8080/compress?service=${model.service}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: selectedModel,
          quality: qualityLevel,
        }),
      });

      if (!response.ok) {
        throw new Error('Compression failed');
      }

      const result = await response.json();
      console.log('Compression result:', result);
      alert('Compression completed successfully!');
    } catch (err) {
      console.error('Error during compression:', err);
      alert('Compression failed: ' + err.message);
    }
  };

  return (
    <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
      <h3 className="text-sm font-medium text-text-primary mb-4">Inference Controls</h3>

      <div className="space-y-4">
        {/* Model Selection */}
        <div>
          <label className="text-xs text-text-muted block mb-2">Select Model</label>
          {loading ? (
            <div className="text-xs text-text-muted">Loading models...</div>
          ) : error ? (
            <div className="text-xs text-red-400">Error: {error}</div>
          ) : (
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="w-full px-3 py-2 bg-navy-700 border border-navy-500 rounded-lg text-xs text-text-primary hover:border-cyan-400/50 focus:border-cyan-400 outline-none transition-colors"
            >
              <option value="">-- Select a model --</option>
              {models.map((model) => (
                <option key={model.id} value={model.id}>
                  {model.name} ({model.service})
                </option>
              ))}
            </select>
          )}
          {selectedModel && (
            <div className="text-[10px] text-cyan-400 mt-1">
              ✓ {models.find(m => m.id === selectedModel)?.name}
            </div>
          )}
        </div>

        {/* Quality Level Slider */}
        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label className="text-xs text-text-muted">Quality Level (λ)</label>
            <span className="text-xs text-cyan-400 font-mono">{qualityLevel.toFixed(3)}</span>
          </div>
          <input
            type="range"
            min="0.001"
            max="0.5"
            step="0.001"
            value={qualityLevel}
            onChange={(e) => setQualityLevel(parseFloat(e.target.value))}
            className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-navy-600 accent-cyan-400 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3.5 [&::-webkit-slider-thumb]:h-3.5 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-cyan-400 [&::-webkit-slider-thumb]:shadow-lg [&::-webkit-slider-thumb]:shadow-cyan-400/30"
          />
          <div className="flex justify-between text-[10px] text-text-muted mt-0.5">
            <span>Low Quality</span>
            <span>High Quality</span>
          </div>
        </div>

        {/* Compression Ratio Slider */}
        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label className="text-xs text-text-muted">Compression Ratio</label>
            <span className="text-xs text-cyan-400 font-mono">{compressionRatio}:1</span>
          </div>
          <input
            type="range"
            min="1"
            max="64"
            step="1"
            value={compressionRatio}
            onChange={(e) => setCompressionRatio(parseInt(e.target.value))}
            className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-navy-600 accent-cyan-400 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3.5 [&::-webkit-slider-thumb]:h-3.5 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-cyan-400 [&::-webkit-slider-thumb]:shadow-lg [&::-webkit-slider-thumb]:shadow-cyan-400/30"
          />
          <div className="flex justify-between text-[10px] text-text-muted mt-0.5">
            <span>Max Compression</span>
            <span>Lossless</span>
          </div>
        </div>

        {/* Compress Button */}
        <button
          onClick={handleCompress}
          disabled={loading || !selectedModel}
          className="w-full py-2.5 px-4 bg-cyan-400/10 border border-cyan-400/30 text-cyan-400 rounded-lg text-sm font-medium hover:bg-cyan-400/20 transition-colors flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 24 24">
            <path d="M8 5v14l11-7z" />
          </svg>
          Run Compression
        </button>
      </div>

      {/* Model Info */}
      <div className="mt-4 pt-4 border-t border-navy-600">
        <div className="flex items-center justify-between text-xs">
          <span className="text-text-muted">Model Status</span>
          <span className={`flex items-center gap-1.5 ${selectedModel ? 'text-success' : 'text-yellow-500'}`}>
            <span className={`w-1.5 h-1.5 rounded-full ${selectedModel ? 'bg-success' : 'bg-yellow-500'}`} />
            {selectedModel ? 'Ready' : 'Select Model'}
          </span>
        </div>
        <div className="flex items-center justify-between text-xs mt-2">
          <span className="text-text-muted">Models Available</span>
          <span className="text-text-secondary">{models.length}</span>
        </div>
        <div className="flex items-center justify-between text-xs mt-2">
          <span className="text-text-muted">Services</span>
          <span className="text-text-secondary">
            {new Set(models.map(m => m.service)).size} active
          </span>
        </div>
      </div>
    </div>
  );
}
