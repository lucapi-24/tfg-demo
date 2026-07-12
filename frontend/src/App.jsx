import { useState, useEffect } from 'react'
import Sidebar from './components/Sidebar'
import KPICards from './components/KPICards'
import DualPaneViewer from './components/DualPaneViewer'
import LatentSpaceViewer from './components/LatentSpaceViewer'
import HyperpriorMap from './components/HyperpriorMap'

const architectureDescriptions = {
  vanilla: 'Standard bottleneck architecture for lossy image compression',
  hyperprior: 'Side-information entropy coding for rate-distortion optimization',
};

const architectureLabels = {
  vanilla: 'Vanilla Autoencoder',
  hyperprior: 'AE Hyperprior',
};

const architectureMap = {
  'ai_v2': 'vanilla',
  'ai_v3': 'vanilla',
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
  const [metrics, setMetrics] = useState(null);
  const [latentData, setLatentData] = useState(null);
  const [latentMapUrl, setLatentMapUrl] = useState(null);
  const [zhLatentMapUrl, setZhLatentMapUrl] = useState(null);
  const [zhLatentShape, setZhLatentShape] = useState(null);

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
    setMetrics(null);
    setLatentData(null);
    setLatentMapUrl(null);
    setZhLatentMapUrl(null);
    setZhLatentShape(null);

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

      const data = await response.json();

      if (!data.image) {
        throw new Error('No image in response');
      }

      const binaryStr = atob(data.image);
      const bytes = Uint8Array.from(binaryStr, c => c.charCodeAt(0));
      const blob = new Blob([bytes], { type: 'image/png' });
      setReconstructedImageUrl(URL.createObjectURL(blob));

      if (data.metrics) {
        setMetrics(data.metrics);
      }
      if (data.latent_map) {
        const binaryStr = atob(data.latent_map);
        const bytes = Uint8Array.from(binaryStr, c => c.charCodeAt(0));
        const blob = new Blob([bytes], { type: 'image/png' });
        setLatentMapUrl(URL.createObjectURL(blob));
        setLatentData({ shape: data.latent_shape });
      }
      if (data.zh_latent_map) {
        const binaryStr = atob(data.zh_latent_map);
        const bytes = Uint8Array.from(binaryStr, c => c.charCodeAt(0));
        const blob = new Blob([bytes], { type: 'image/png' });
        setZhLatentMapUrl(URL.createObjectURL(blob));
        setZhLatentShape(data.zh_latent_shape);
      }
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

          <KPICards metrics={metrics} />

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
              <LatentSpaceViewer latent={latentData} mapUrl={latentMapUrl} />
              {selectedModel?.architecture === 'hyperprior' && <HyperpriorMap mapUrl={zhLatentMapUrl} shape={zhLatentShape} />}
            </div>
          </div>
        </div>
      </main>
    </div>
  )
}

export default App
