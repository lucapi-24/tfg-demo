import os
import time
import csv
import random
import numpy as np

# ==========================================
# 0. CONFIGURACIÓN DE HARDWARE Y REPRODUCIBILIDAD
# ==========================================
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['XLA_FLAGS'] = '--xla_gpu_strict_conv_algorithm_picker=false'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['PYTHONUNBUFFERED'] = '1'

import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from hyperprior_model_v2 import HyperpriorAutoencoder

def set_reproducibility(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"🔒 Entorno configurado con semilla determinista: {seed}", flush=True)

set_reproducibility(42)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

IMG_HEIGHT = 1088
IMG_WIDTH = 1920
BATCH_SIZE = 16  
EPOCHS = 100

LATENT_CHANNELS = 128
HYPER_CHANNELS = 192

GET_WEIGHTS = 0
VGG_ON = 0
TFRECORDS_DIR = "/remote-repositorio/afrodita/repo-ultra/lpetidier_tfg/data/tfrecords/"
CHECKPOINT_DIR = "checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================================
# 1. PREPARACIÓN DE DATOS (Pipeline YCbCr)
# ==========================================
def rgb_to_ycbcr(img):
    img = tf.cast(img, tf.float32) / 255.0  
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y  = 0.299*r + 0.587*g + 0.114*b
    cb = -0.168736*r - 0.331264*g + 0.5*b + 0.5
    cr = 0.5*r - 0.418688*g - 0.081312*b + 0.5
    ycbcr = tf.stack([y, cb, cr], axis=-1)
    return tf.clip_by_value(ycbcr, 0.0, 1.0) 

def parse_tfrecord_fn(example_proto):
    feature_description = {'image': tf.io.FixedLenFeature([], tf.string)}
    example = tf.io.parse_single_example(example_proto, feature_description)
    img = tf.io.decode_jpeg(example['image'], channels=3)
    img = rgb_to_ycbcr(img)
    img.set_shape([IMG_HEIGHT, IMG_WIDTH, 3])
    return img, img

print("🛠️ Configurando pipeline de datos de ENTRAREMANIENTO...")
# 1. Buscamos los archivos de train
train_files = tf.io.gfile.glob(os.path.join(TFRECORDS_DIR, "train_*.tfrecord"))
if not train_files:
    raise ValueError(f"No se encontraron archivos train_*.tfrecord en {TFRECORDS_DIR}")

# 2. Creamos el dataset leyendo múltiples archivos en paralelo
train_ds = tf.data.TFRecordDataset(train_files, num_parallel_reads=tf.data.AUTOTUNE)

# 3. Mezclamos, parseamos, agrupamos en batches y precargamos de forma asíncrona
train_ds = train_ds.shuffle(buffer_size=2000, seed=42) \
                   .map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE) \
                   .batch(BATCH_SIZE) \
                   .prefetch(buffer_size=tf.data.AUTOTUNE)


print("🛠️ Configurando pipeline de datos de VALIDACIÓN...")
# 1. Buscamos los archivos de val
val_files = tf.io.gfile.glob(os.path.join(TFRECORDS_DIR, "val_*.tfrecord"))
if not val_files:
    raise ValueError(f"No se encontraron archivos val_*.tfrecord en {TFRECORDS_DIR}")

# 2. Creamos el dataset de validación en paralelo
val_ds = tf.data.TFRecordDataset(val_files, num_parallel_reads=tf.data.AUTOTUNE)

# 3. Parseamos, agrupamos y precargamos (aquí no hace falta shuffle)
val_ds = val_ds.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE) \
               .batch(BATCH_SIZE) \
               .prefetch(buffer_size=tf.data.AUTOTUNE)

print("✅ Pipelines de datos listos y optimizados para la GPU.")

# ==========================================
# 2. EXTRACCIÓN PERCEPTUAL (VGG16)
# ==========================================
if VGG_ON:
    print("Cargando la red VGG16 para la Perceptual Loss...", flush=True)
    vgg = VGG16(include_top=False, weights='imagenet', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    vgg.trainable = False 
    capa_juez = vgg.get_layer('block3_conv3').output
    extractor_caracteristicas = Model(inputs=vgg.input, outputs=capa_juez)
    extractor_caracteristicas.trainable = False
else:
    print("No toca vgg", flush=True)

def ycbcr_to_rgb(img):
    y  = img[..., 0]
    cb = img[..., 1] - 0.5
    cr = img[..., 2] - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = tf.stack([r, g, b], axis=-1)
    return tf.clip_by_value(rgb, 0.0, 1.0)

# ==========================================
# 3. PÉRDIDAS Y ESTIMACIÓN RIGUROSA DE BPP
# ==========================================
def ultimate_loss(y_true, y_pred):
    # 1. PASAMOS DE YCbCr A RGB DIRECTAMENTE AQUÍ (Para alinearnos con el test)
    y_true_rgb = ycbcr_to_rgb(y_true)
    y_pred_rgb = ycbcr_to_rgb(y_pred)
    
    # 2. CAMBIO CRÍTICO: MSE en lugar de MAE (Eleva el error al cuadrado para forzar nitidez)
    mse_rgb = tf.reduce_mean(tf.square(y_true_rgb - y_pred_rgb))
    
    # 3. SSIM evaluado también sobre el espacio RGB real
    ssim_loss_rgb = 1 - tf.reduce_mean(tf.image.ssim(y_true_rgb, y_pred_rgb, max_val=1.0))
    
    # Casteos de seguridad para evitar problemas de tipos en Keras
    mse_32 = tf.cast(mse_rgb, tf.float32)
    ssim_loss_32 = tf.cast(ssim_loss_rgb, tf.float32)
    p_loss_32 = tf.constant(0.0, dtype=tf.float32)
    
    # 4. Cómputo Perceptual con VGG (Si está encendido)
    if VGG_ON:
        # Preprocesamos las imágenes RGB en escala 0-255 para la VGG
        features_true = extractor_caracteristicas(preprocess_input(y_true_rgb * 255.0))
        features_pred = extractor_caracteristicas(preprocess_input(y_pred_rgb * 255.0))
        p_loss_32 = tf.reduce_mean(tf.square(tf.cast(features_true, tf.float32) - tf.cast(features_pred, tf.float32)))
        
        # Balance Perceptual: 50% píxel puro (MSE), 50% formas (SSIM) + empuje de VGG
        # Nota: He puesto 1e-4 para el VGG, si ves que la métrica de VGG es muy pequeña puedes subirlo a 1e-3
        total_loss = (0.50 * mse_32) + (0.50 * ssim_loss_32) + (1e-4 * p_loss_32)
    else:
        # Si entrenas sin VGG, equilibramos al 50/50 para que el MSE tire fuerte del PSNR hacia arriba
        total_loss = (0.50 * mse_32) + (0.50 * ssim_loss_32)
        
    return total_loss, p_loss_32

def psnr_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.psnr(y_true, y_pred, max_val=1.0))

def ssim_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

def calcular_bpp_hyperprior(z, scales, zh, num_pixels=(1088 * 1920)):
    """Cálculo cross-entropy Bayesiano matemático y completamente diferenciable"""
    z = tf.cast(z, tf.float32)
    scales = tf.cast(scales, tf.float32)
    zh = tf.cast(zh, tf.float32)
    
    # 1. Bits del Latente Principal usando su Gaussiana local asignada por el Hyperprior
    log_2_pi = tf.math.log(2.0 * np.pi) / tf.math.log(2.0)
    term1 = tf.square(z) / (2.0 * tf.square(scales) * tf.math.log(2.0))
    term2 = tf.math.log(scales) / tf.math.log(2.0)
    term3 = 0.5 * log_2_pi
    bits_z = tf.reduce_sum(term1 + term2 + term3)
    
    # 2. Bits del Hyperprior zh (asumiendo distribución estándar Gaussiana base para el factorizado)
    bits_zh = tf.reduce_sum(tf.square(zh) / (2.0 * tf.math.log(2.0)) + 0.5 * log_2_pi)
    
    # Total de bits por píxel de la imagen de entrada
    total_bpp = (bits_z + bits_zh) / (tf.cast(tf.shape(z)[0], tf.float32) * float(num_pixels))
    return total_bpp

# ==========================================
# 4. INSTANCIAR MODELO Y OPTIMIZADOR
# ==========================================
print("Instanciando el nuevo modelo Hyperprior...", flush=True)
model = HyperpriorAutoencoder(
    input_channels=3, 
    spatial_bottleneck_channels=LATENT_CHANNELS, 
    hyper_channels=HYPER_CHANNELS
)

print("Inicializando arquitectura (Pase Fantasma)...", flush=True)
imagen_fantasma = tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 3))
_ = model(imagen_fantasma, training=False)

if GET_WEIGHTS == 1:
    try:
        model.load_weights(f"{CHECKPOINT_DIR}/model_hyperprior_best.keras")
        print("Pesos previos cargados correctamente.", flush=True)
    except:
        print("No se encontraron pesos previos. Iniciando desde cero.", flush=True)

base_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
optimizer = mixed_precision.LossScaleOptimizer(base_optimizer)

# ==========================================
# 5. PASOS DE ENTRENAMIENTO (Conectados a la Red Corregida)
# ==========================================
@tf.function
def train_step(x_batch, y_batch):
    with tf.GradientTape() as tape:
        # Ejecutamos el modelo usando la nueva interfaz unificada
        outputs = model(x_batch, training=True)
        
        predictions = outputs["reconstruction"]
        z_quantized = outputs["z_quantized"]
        zh_quantized = outputs["zh_quantized"]
        scales = outputs["scales"]
        
        # Pérdida de Distorsión
        distorsion_loss, p_loss = ultimate_loss(y_batch, predictions)
        
        # Pérdida de Rate matemática real
        bpp_loss = calcular_bpp_hyperprior(z_quantized, scales, zh_quantized)
        
        # Balance Rate-Distortion con la regularización beta objetivo
        beta = 0.005  
        total_loss = distorsion_loss + (beta * bpp_loss)
        
        scaled_loss = optimizer.scale_loss(total_loss)

    scaled_gradients = tape.gradient(scaled_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(scaled_gradients, model.trainable_variables))
    
    return distorsion_loss, p_loss, bpp_loss

@tf.function
def val_step(x_batch, y_batch):
    outputs = model(x_batch, training=False)
    
    reconstructions = outputs["reconstruction"]
    z_quantized = outputs["z_quantized"]
    zh_quantized = outputs["zh_quantized"]
    scales = outputs["scales"]
    
    # La pérdida ya se encarga ella sola de pasar a RGB internamente
    loss, p_loss = ultimate_loss(y_batch, reconstructions)
    
    # Pasamos a RGB para que los logs de la consola sean honestos y exactos al test
    y_batch_rgb = ycbcr_to_rgb(y_batch)
    reconstructions_rgb = ycbcr_to_rgb(reconstructions)
    
    ssim = ssim_metric(y_batch_rgb, reconstructions_rgb)
    psnr = psnr_metric(y_batch_rgb, reconstructions_rgb)
    bpp = calcular_bpp_hyperprior(z_quantized, scales, zh_quantized)
    
    return loss, p_loss, ssim, psnr, bpp

# ==========================================
# 6. BUCLE DE ENTRENAMIENTO PERSONALIZADO
# ==========================================
print("\n🚀 Iniciando entrenamiento con optimización Rate-Distortion en L40S...", flush=True)

csv_path = f"{CHECKPOINT_DIR}/training_log_hyperprior_v5_beta002_v2.csv"
csv_exists = os.path.isfile(csv_path)
csv_file = open(csv_path, 'a', newline='')
csv_writer = csv.writer(csv_file)

if not csv_exists:
    csv_writer.writerow(['epoch', 'train_loss', 'train_p_loss', 'val_loss', 'val_p_loss', 'val_ssim', 'val_psnr', 'val_bpp', 'lr'])

best_val_loss = float('inf')
patience_es_counter = 0
patience_lr_counter = 0

train_loss_tracker = tf.keras.metrics.Mean()
train_p_loss_tracker = tf.keras.metrics.Mean()
train_bpp_tracker = tf.keras.metrics.Mean()
val_loss_tracker = tf.keras.metrics.Mean()
val_p_loss_tracker = tf.keras.metrics.Mean()
val_ssim_tracker = tf.keras.metrics.Mean()
val_psnr_tracker = tf.keras.metrics.Mean()
val_bpp_tracker = tf.keras.metrics.Mean()

for epoch in range(EPOCHS):
    print(f"\nÉpoca {epoch+1}/{EPOCHS}", flush=True)
    start_time = time.time()
    
    train_loss_tracker.reset_state()
    train_p_loss_tracker.reset_state()
    train_bpp_tracker.reset_state()
    val_loss_tracker.reset_state()
    val_p_loss_tracker.reset_state()
    val_ssim_tracker.reset_state()
    val_psnr_tracker.reset_state()
    val_bpp_tracker.reset_state()

    # --- FASE DE ENTRENAMIENTO ---
    for step, (x_batch, y_batch) in enumerate(train_ds):
        loss, p_loss, bpp_l = train_step(x_batch, y_batch)
        train_loss_tracker.update_state(loss)
        train_p_loss_tracker.update_state(p_loss)
        train_bpp_tracker.update_state(bpp_l)
        
        if step % 100 == 0:
            print(f"  Lote {step} - DistLoss: {train_loss_tracker.result():.4f} - TrainBPP: {train_bpp_tracker.result():.4f}", flush=True)

    # --- FASE DE VALIDACIÓN ---
    for x_batch_val, y_batch_val in val_ds:
        v_loss, v_p_loss, v_ssim, v_psnr, v_bpp = val_step(x_batch_val, y_batch_val)
        val_loss_tracker.update_state(v_loss)
        val_p_loss_tracker.update_state(v_p_loss)
        val_ssim_tracker.update_state(v_ssim)
        val_psnr_tracker.update_state(v_psnr)
        val_bpp_tracker.update_state(v_bpp)

    # --- CONSOLIDACIÓN DE MÉTRICAS ---
    t_loss = train_loss_tracker.result().numpy()
    t_p_loss = train_p_loss_tracker.result().numpy()
    v_loss = val_loss_tracker.result().numpy()
    v_p_loss = val_p_loss_tracker.result().numpy()
    v_ssim = val_ssim_tracker.result().numpy()
    v_psnr = val_psnr_tracker.result().numpy()
    v_bpp = val_bpp_tracker.result().numpy()
    current_lr = base_optimizer.learning_rate.numpy()
    
    print(f"  Tiempo: {time.time() - start_time:.0f}s | t_loss: {t_loss:.4f} | v_loss: {v_loss:.4f} | v_ssim: {v_ssim:.4f} | v_psnr: {v_psnr:.2f} | val_bpp: {v_bpp:.4f}", flush=True)

    csv_writer.writerow([epoch+1, t_loss, t_p_loss, v_loss, v_p_loss, v_ssim, v_psnr, v_bpp, current_lr])
    csv_file.flush()

    # --- CALLBACKS MANUALES BASADOS EN EXCELENCIA DE CALIDAD (SSIM) ---
    if v_loss < best_val_loss:
        print(f"  [+] Loss mejoró de {best_val_loss:.4f} a {v_loss:.4f}. Guardando modelo...", flush=True)
        best_val_loss = v_loss
        model.save_weights(f"{CHECKPOINT_DIR}/model_hyperprior_best_beta002_v2.weights.h5")
        patience_es_counter = 0
        patience_lr_counter = 0
    else:
        patience_es_counter += 1
        patience_lr_counter += 1
        
    if patience_lr_counter >= 6: 
        new_lr = max(current_lr * 0.1, 1e-7)
        if new_lr < current_lr:
            print(f"  [-] Reduciendo Learning Rate a {new_lr:.1e}", flush=True)
            base_optimizer.learning_rate.assign(new_lr)
            patience_lr_counter = 0 
            
    if patience_es_counter >= 10:
        print(f"  [!] EarlyStopping activado. Sin mejoras en la función loss durante 10 épocas.", flush=True)
        break

csv_file.close()
print("Entrenamiento finalizado exitosamente bajo la nueva directiva de Ballé.", flush=True)