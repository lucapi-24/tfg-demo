import os
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import gzip  # Añadido obligatoriamente para calcular el BPP
from tensorflow.keras import mixed_precision
import random

# Importar tu nueva clase Hyperprior
from hyperprior_model_v2 import HyperpriorAutoencoder

# ==========================================
# 0. OPTIMIZACIÓN EXCLUSIVA PARA RTX 4060
# ==========================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ Crecimiento de memoria activado para la GPU.")
    except RuntimeError as e:
        print(e)

def set_reproducibility(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"🔒 Entorno configurado con semilla determinista: {seed}", flush=True)

set_reproducibility(42)

# ==========================================
# 1. CONFIGURACIÓN Y FUNCIONES BASE
# ==========================================
TFRECORDS_DIR = "/remote-repositorio/afrodita/repo-ultra/lpetidier_tfg/data/tfrecords/"
CHECKPOINT_DIR = "checkpoints"
IMG_HEIGHT = 1088
IMG_WIDTH = 1920
LATENT_CHANNELS = 128
HYPER_CHANNELS = 192
OUTPUT_ERRORS_DIR = "imagenes_criticas"
os.makedirs(OUTPUT_ERRORS_DIR, exist_ok=True)

# Mantenemos precisión mixta para que la 4060 vuele usando sus Tensor Cores
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
suspensas = 0

def parse_tfrecord_fn(example_proto):
    feature_description = {'image': tf.io.FixedLenFeature([], tf.string)}
    example = tf.io.parse_single_example(example_proto, feature_description)
    img = tf.io.decode_jpeg(example['image'], channels=3)
    
    img = tf.cast(img, tf.float32) / 255.0  
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y  = 0.299*r + 0.587*g + 0.114*b
    cb = -0.168736*r - 0.331264*g + 0.5*b + 0.5
    cr = 0.5*r - 0.418688*g - 0.081312*b + 0.5
    ycbcr = tf.stack([y, cb, cr], axis=-1)
    ycbcr = tf.clip_by_value(ycbcr, 0.0, 1.0) 
    
    ycbcr.set_shape([IMG_HEIGHT, IMG_WIDTH, 3])
    return ycbcr, ycbcr

# ==========================================
# 2. CARGA DEL MODELO Y DATASET DE TEST (VERSIÓN SECUENCIAL SEGURA)
# ==========================================
print("Cargando modelo Hyperprior y pesos...")
model = HyperpriorAutoencoder(
    input_channels=3, 
    spatial_bottleneck_channels=LATENT_CHANNELS, 
    hyper_channels=HYPER_CHANNELS
)
dummy_input = tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 3))
_ = model(dummy_input)

# Checkpoint cargado: beta002_v2
model.load_weights(f"{CHECKPOINT_DIR}/model_hyperprior_best_beta002_v2.weights.h5")

print("Cargando Test TFRecords (Modo compatible RTX 4060)...")
test_files = tf.io.gfile.glob(os.path.join(TFRECORDS_DIR, "test_*.tfrecord"))
if not test_files:
    raise ValueError(f"No se encontraron archivos test_*.tfrecord en {TFRECORDS_DIR}")

test_ds = tf.data.TFRecordDataset(test_files).map(parse_tfrecord_fn).batch(1)

# ==========================================
# 3. EJECUCIÓN Y GENERACIÓN DE MAPAS
# ==========================================
def ycbcr_to_rgb_tf(img):
    y  = img[..., 0]
    cb = img[..., 1] - 0.5
    cr = img[..., 2] - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = tf.stack([r, g, b], axis=-1)
    return tf.clip_by_value(rgb, 0.0, 1.0)

def run_test_evaluation():
    global suspensas
    print(f"\n🚀 Iniciando evaluación masiva en RTX 4060...")
    
    lista_psnr = []
    lista_ssim = []
    lista_bpp = []  # Almacena los BPP por imagen
    
    TOTAL_PIXELS = IMG_WIDTH * IMG_HEIGHT
    
    for i, (img_test, _) in enumerate(test_ds):
        outputs = model(img_test, training=False)
        pred_ycbcr = outputs["reconstruction"]
        
        # --- CÁLCULO DE BITRATE (BPP) EN HYPERPRIOR ---
        # Extraemos ambos tensores cuantizados del diccionario de tu 'call'
        z_main = outputs.get("z_quantized", None)
        z_hyper = outputs.get("zh_quantized", None)
        
        if z_main is not None and z_hyper is not None:
            # 1. Procesar Latente Principal (z_quantized)
            z_main_np = z_main.numpy().astype(np.float16)
            m_min, m_max = z_main_np.min(), z_main_np.max()
            z_main_uint8 = (255 * (z_main_np - m_min) / (m_max - m_min + 1e-5)).astype(np.uint8)
            
            # 2. Procesar Hiper-latente (zh_quantized)
            z_hyper_np = z_hyper.numpy().astype(np.float16)
            h_min, h_max = z_hyper_np.min(), z_hyper_np.max()
            z_hyper_uint8 = (255 * (z_hyper_np - h_min) / (h_max - h_min + 1e-5)).astype(np.uint8)
            
            # 3. Comprimir ambos flujos en el mismo archivo temporal (Bitstream Real)
            tmp_gz = f"tmp_eval_128ch_{i}.gz"
            with gzip.open(tmp_gz, "wb") as f:
                f.write(z_main_uint8.tobytes())
                f.write(z_hyper_uint8.tobytes())
            
            # 4. Calcular los BPP totales combinados
            file_bytes = os.path.getsize(tmp_gz)
            bpp_val = (file_bytes * 8) / TOTAL_PIXELS
            lista_bpp.append(bpp_val)
            os.remove(tmp_gz)
        else:
            print("⚠️ Advertencia: No se encontraron los tensores latentes en esta iteración.")
            bpp_val = 0.0
            lista_bpp.append(bpp_val)
        
        # --- MÉTRICAS DE CALIDAD ---
        gt_ycbcr_single = img_test[0]
        pred_ycbcr_single = pred_ycbcr[0]

        rgb_gt = ycbcr_to_rgb_tf(gt_ycbcr_single)
        rgb_pred = ycbcr_to_rgb_tf(pred_ycbcr_single)

        psnr_tensor = tf.image.psnr(rgb_gt, rgb_pred, max_val=1.0)
        ssim_tensor = tf.image.ssim(rgb_gt, rgb_pred, max_val=1.0)

        psnr_val = psnr_tensor.numpy()
        ssim_val = ssim_tensor.numpy()
        
        lista_psnr.append(psnr_val)
        lista_ssim.append(ssim_val)

        if psnr_val < 28.0:
            suspensas += 1

        if i % 100 == 0:
            print(f" ├─ [Progreso: {i:04d} imágenes] PSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.4f} | BPP: {bpp_val:.4f}", flush=True)

    # ==========================================
    # 4. CONSOLIDACIÓN MATEMÁTICA FINAL
    # ==========================================
    total_imagenes = len(lista_psnr)
    if total_imagenes == 0:
        print("❌ No se procesaron imágenes.")
        return

    mean_psnr = np.mean(lista_psnr)
    std_psnr = np.std(lista_psnr)
    min_psnr = np.min(lista_psnr)
    max_psnr = np.max(lista_psnr)
    
    mean_ssim = np.mean(lista_ssim)
    std_ssim = np.std(lista_ssim)
    
    mean_bpp = np.mean(lista_bpp)

    print("\n" + "="*50)
    print("📊 REPORTE ESTADÍSTICO FINAL DEL CONJUNTO DE TEST MASIVO (128 Canales)")
    print("="*50)
    print(f"🔹 Total de imágenes evaluadas: {total_imagenes}")
    print(f"🔹 PSNR Medio:                 {mean_psnr:.2f} dB (± {std_psnr:.2f})")
    print(f"🔹 PSNR Rango:                 [{min_psnr:.2f} dB  -  {max_psnr:.2f} dB]")
    print(f"🔹 SSIM Medio:                 {mean_ssim:.4f} (± {std_ssim:.4f})")
    print(f"🔹 Bitrate Medio (BPP Gzip):   {mean_bpp:.4f} bpp")
    print("="*50)

    porcentaje_suspensas = (suspensas / total_imagenes) * 100 if total_imagenes > 0 else 0
    print(f"Han fallado el test {suspensas} imágenes. Un {porcentaje_suspensas:.2f}%")
    
    # IMPORTANTE: Cambiado a beta002 para mantener concordancia con tus pesos cargados
    np.save("results_test_psnr_beta00005_v2.npy", np.array(lista_psnr))
    np.save("results_test_ssim_beta0005_v2.npy", np.array(lista_ssim))
    np.save("results_test_bpp_beta0005_v2.npy", np.array(lista_bpp))
    print("✅ Datos de calidad y bitrate guardados con éxito (.npy).")

run_test_evaluation()