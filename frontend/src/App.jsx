import { useState, useEffect } from 'react'
import Sidebar from './components/Sidebar'
import KPICards from './components/KPICards'
import DualPaneViewer from './components/DualPaneViewer'
import LatentSpaceViewer from './components/LatentSpaceViewer'
import HyperpriorMap from './components/HyperpriorMap'

const architectureDescriptions = {
  vanilla: 'Standard bottleneck architecture for lossy image compression',
  vae: 'Probabilistic latent space with variational inference',
  hyperprior: 'Side-information entropy coding for rate-distortion optimization',
};

const architectureLabels = {
  vanilla: 'Vanilla Autoencoder',
  vae: 'Variational Autoencoder',
  hyperprior: 'AE Hyperprior',
};

const architectureMap = {
  'ai_v2': 'vanilla',
  'ai_v3': 'vae',
  'ai_v5': 'vanilla',
  'ai_hyperprior': 'hyperprior',
};

function App() {
  const [selectedArchitecture, setSelectedArchitecture] = useState('vanilla');
  const [selectedModel, setSelectedModel] = useState(null);
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [imageFile, setImageFile] = useState(null);
  const [sourceImageUrl, setSourceImageUrl] = useState(null);
  const [reconstructedImageUrl, setReconstructedImageUrl] = useState(null);
  const [compressing, setCompressing] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchModels = async () => {
      try {
        const response = await fetch('http://localhost:8080/models');
        const data = await response.json();

        const allModels = [];
        if (data && Array.isArray(data)) {
          data.forEach(serviceGroup => {
            if (serviceGroup.models && Array.isArray(serviceGroup.models)) {
              serviceGroup.models.forEach(model => {
                allModels.push({
                  id: model.id,
                  name: model.name,
                  service: serviceGroup.service,
                  architecture: architectureMap[serviceGroup.service],
                });
              });
            }
          });
        }
        setModels(allModels);

        const firstVanilla = allModels.find(m => m.architecture === 'vanilla');
        if (firstVanilla) {
          setSelectedModel(firstVanilla);
          setSelectedArchitecture(firstVanilla.architecture);
        }
      } catch (err) {
        console.error('Error fetching models:', err);
        setError('Failed to load models from backend.')
      } finally {
        setLoading(false);
      }
    };

    fetchModels();
  }, []);

  const handleArchitectureSelect = (archId) => {
    setSelectedArchitecture(archId);
    setSelectedModel(null);
  };

  const handleModelSelect = (model) => {
    setSelectedModel(model);
    setSelectedArchitecture(model.architecture);
  };

  const handleImageChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) {
      setImageFile(null);
      setSourceImageUrl(null);
      setReconstructedImageUrl(null);
      return;
    }

    setImageFile(file);
    setSourceImageUrl(URL.createObjectURL(file));
    setReconstructedImageUrl(null);
    setError(null);
  };

  const handleCompress = async () => {
    if (!selectedModel) {
      setError('Selecciona primero un modelo en la barra lateral.');
      return;
    }
    if (!imageFile) {
      setError('Selecciona una imagen para comprimir.');
      return;
    }

    setCompressing(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', imageFile);
      formData.append('model', selectedModel.id);

      const response = await fetch(`http://localhost:8080/compress?service=${selectedModel.service}`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || 'Compression failed');
      }

      const blob = await response.blob();
      if (!blob.type.startsWith('image/')) {
        const text = await blob.text();
        throw new Error(text || 'Invalid response from backend');
      }

      setReconstructedImageUrl(URL.createObjectURL(blob));
    } catch (err) {
      console.error('Compression error:', err);
      setError(err.message || 'Error during compression');
    } finally {
      setCompressing(false);
    }
  };

  return (
    <div className="flex h-screen bg-navy-900">
      <Sidebar
        selectedArchitecture={selectedArchitecture}
        onArchitectureSelect={handleArchitectureSelect}
        selectedModel={selectedModel}
        onModelSelect={handleModelSelect}
        models={models}
      />

      <main className="flex-1 overflow-y-auto p-6">
        <div className="max-w-7xl mx-auto space-y-6">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-xl font-semibold text-text-primary">Autoencoder Compression Dashboard</h2>
              <p className="text-sm text-text-muted mt-0.5">
                {architectureDescriptions[selectedArchitecture]}
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs text-text-muted">
              <span className="px-2.5 py-1.5 rounded-lg bg-navy-800 border border-navy-600">
                {architectureLabels[selectedArchitecture]}
              </span>
              {selectedModel && (
                <span className="px-2.5 py-1.5 rounded-lg bg-navy-800 border border-navy-600">
                  {selectedModel.id}
                </span>
              )}
            </div>
          </div>

          <KPICards />

          <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-sm font-medium text-text-primary">Image Compression Flow</h3>
                <p className="text-xs text-text-muted mt-1">
                  Selecciona un modelo en la barra lateral y sube una imagen para enviar al backend Go y al microservicio Python.
                </p>
              </div>
              <div className="text-xs text-text-secondary">
                {loading ? 'Cargando modelos...' : `${models.length} modelos disponibles`}
              </div>
            </div>

            <div className="grid gap-4">
              <label className="block text-xs text-text-muted">
                Imagen de entrada
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleImageChange}
                  className="mt-2 w-full rounded-lg border border-navy-600 bg-navy-900 px-3 py-2 text-text-primary"
                />
              </label>

              <div className="flex flex-col justify-end">
                <button
                  onClick={handleCompress}
                  disabled={compressing || !selectedModel || !imageFile}
                  className="w-full py-2.5 rounded-lg border border-cyan-400/30 bg-cyan-400/10 text-cyan-400 text-sm font-medium hover:bg-cyan-400/20 transition disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {compressing ? 'Comprimiendo...' : 'Ejecutar compresión'}
                </button>
              </div>

              {error && <p className="text-sm text-red-400">{error}</p>}

              {selectedModel && (
                <p className="text-xs text-text-muted">
                  Enviando a servicio <span className="text-cyan-300">{selectedModel.service}</span> con modelo <strong>{selectedModel.name}</strong>.
                </p>
              )}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-4">
            <div className="col-span-2">
              <DualPaneViewer
                originalSrc={sourceImageUrl}
                reconstructedSrc={reconstructedImageUrl}
              />
            </div>
            <div className="space-y-4">
              <LatentSpaceViewer />
              {selectedModel?.architecture === 'hyperprior' && <HyperpriorMap />}
            </div>
          </div>

          <div className="bg-navy-800 border border-navy-600 rounded-xl p-4">
            <h3 className="text-sm font-medium text-text-primary mb-3">Rate-Distortion Curve</h3>
            <div className="relative h-40 bg-navy-900 rounded-lg border border-navy-600 overflow-hidden">
              <svg className="w-full h-full" viewBox="0 0 300 120" preserveAspectRatio="none">
                <path
                  d="M0 100 Q50 90 100 70 Q150 45 200 30 Q250 18 300 10"
                  fill="none"
                  stroke="#06b6d4"
                  strokeWidth="1.5"
                  strokeDasharray="4 2"
                />
                <path
                  d="M0 100 Q50 85 100 60 Q150 35 200 20 Q250 10 300 5"
                  fill="none"
                  stroke="#06b6d4"
                  strokeWidth="2"
                />
                <circle cx="180" cy="26" r="3" fill="#06b6d4" className="animate-pulse" />
              </svg>
              <div className="absolute bottom-1.5 left-0 right-0 flex justify-between px-3 text-[9px] text-text-muted">
                <span>0.0</span>
                <span>0.5</span>
                <span>1.0</span>
                <span>1.5</span>
                <span>2.0</span>
                <span>2.5</span>
                <span>BPP</span>
              </div>
            </div>
            <div className="flex items-center justify-center gap-4 mt-2 text-[10px] text-text-muted">
              <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-cyan-400 inline-block" /> Current</span>
              <span className="flex items-center gap-1"><span className="w-3 h-0.5 bg-cyan-400/50 inline-block border-dashed" style={{ borderTop: '1px dashed rgba(6,182,212,0.5)', height: 0 }} /> Baseline</span>
            </div>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
