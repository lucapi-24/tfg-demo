import os
import gzip
import numpy as np
import tensorflow as tf
from tensorflow.keras import mixed_precision
from modelv3 import ConvolutionalAutoencoder

# ==========================================
# 0. OPTIMIZACIÓN EXCLUSIVA PARA RTX 4060
# ==========================================
NP_SEED = 42
tf.keras.utils.set_random_seed(NP_SEED)  # Setea la semilla en Python, NumPy y TensorFlow de golpe
tf.config.experimental.enable_op_determinism() # Fuerza a la GPU a ser totalmente determinista

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ Crecimiento de memoria activado para la GPU.")
    except RuntimeError as e:
        print(e)

# Activamos precisión mixta para que los Tensor Cores de la 4060 vuelen
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS Y DIMENSIONES
# ==========================================
TFRECORDS_DIR = "/remote-repositorio/afrodita/repo-ultra/lpetidier_tfg/data/tfrecords/"
RUTA_MODELO = "./checkpoints/model_perceptual_best_v4.keras" 

IMG_HEIGHT = 1088
IMG_WIDTH = 1920
BOTTLENECK_CHANNELS = 256
suspensas = 0

# ==========================================
# 2. PIPELINE DE LECTURA DE DATASET (TFRECORDS)
# ==========================================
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

print("Cargando Test TFRecords...")
test_files = tf.io.gfile.glob(os.path.join(TFRECORDS_DIR, "test_*.tfrecord"))
if not test_files:
    raise ValueError(f"No se encontraron archivos test_*.tfrecord en {TFRECORDS_DIR}")

test_ds = tf.data.TFRecordDataset(test_files).map(parse_tfrecord_fn).batch(1)

# ==========================================
# 3. CARGA DEL MODELO BASE
# ==========================================
print(f"Instanciando ConvolutionalAutoencoder con {BOTTLENECK_CHANNELS} canales...")
model = ConvolutionalAutoencoder(input_channels=3, spatial_bottleneck_channels=BOTTLENECK_CHANNELS)

print("Inicializando arquitectura...")
imagen_fantasma = tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 3))
_ = model(imagen_fantasma)

print(f"Cargando pesos desde: {RUTA_MODELO}...")
model.load_weights(RUTA_MODELO)

# ==========================================
# 4. FUNCIONES DE CONVERSIÓN Y EVALUACIÓN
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
    print(f"\n🚀 Iniciando evaluación masiva del MODELO BASE en RTX 4060...")
    
    lista_psnr = []
    lista_ssim = []
    lista_bpp = [] 
    
    TOTAL_PIXELS = IMG_WIDTH * IMG_HEIGHT
    
    for i, (img_test, _) in enumerate(test_ds):
        # 1. Ejecutar inferencia completa para reconstrucción
        pred_ycbcr = model(img_test, training=False)
        
        # 2. Extraer el espacio latente puro mediante el método de tu encoder
        latent_puro = model.encode(img_test)
        
        # --- CÁLCULO DE BITRATE (BPP) ---
        if latent_puro is not None:
            # Convertir a Numpy y asegurar precisión media
            latent_data = latent_puro.numpy().astype(np.float16)
            l_min, l_max = latent_data.min(), latent_data.max()
            
            # Cuantización lineal a 8 bits (Uint8) para el compresor
            latent_uint8 = (255 * (latent_data - l_min) / (l_max - l_min + 1e-5)).astype(np.uint8)
            
            # Comprimir el flujo latente único con Gzip
            tmp_gz = f"tmp_eval_base_{i}.gz"
            with gzip.open(tmp_gz, "wb") as f:
                f.write(latent_uint8.tobytes())
            
            # Calcular los BPP reales de este archivo comprimido
            file_bytes = os.path.getsize(tmp_gz)
            bpp_val = (file_bytes * 8) / TOTAL_PIXELS
            lista_bpp.append(bpp_val)
            os.remove(tmp_gz)
        else:
            print(f"⚠️ Advertencia: Error al extraer el espacio latente en la imagen {i}.")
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
    # 5. REPORTE ESTADÍSTICO Y GUARDADO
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
    print(f"📊 REPORTE ESTADÍSTICO FINAL - MODELO BASE ({BOTTLENECK_CHANNELS} Canales)")
    print("="*50)
    print(f"🔹 Total de imágenes evaluadas: {total_imagenes}")
    print(f"🔹 PSNR Medio:                 {mean_psnr:.2f} dB (± {std_psnr:.2f})")
    print(f"🔹 PSNR Rango:                 [{min_psnr:.2f} dB  -  {max_psnr:.2f} dB]")
    print(f"🔹 SSIM Medio:                 {mean_ssim:.4f} (± {std_ssim:.4f})")
    print(f"🔹 Bitrate Medio (BPP Gzip):   {mean_bpp:.4f} bpp")
    print("="*50)

    porcentaje_suspensas = (suspensas / total_imagenes) * 100
    print(f"Han fallado el test {suspensas} imágenes ({porcentaje_suspensas:.2f}%)")
    
    # Guardamos los archivos con el sufijo '_base_64ch' para que no sobrescriban tus otros datos
    np.save("results_test_psnr_v5_128ch.npy", np.array(lista_psnr))
    np.save("results_test_ssim_v5_128ch.npy", np.array(lista_ssim))
    np.save("results_test_bpp_v5_128ch.npy", np.array(lista_bpp))
    print("✅ Datos del modelo base guardados con éxito (.npy). ready para comparar en tus gráficas!")

run_test_evaluation()