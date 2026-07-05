import os
import time
import csv

os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['XLA_FLAGS'] = '--xla_gpu_strict_conv_algorithm_picker=false'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['PYTHONUNBUFFERED'] = '1'

import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from modelv5 import ConvolutionalAutoencoder

# ==========================================
# 0. CONFIGURACIÓN DE HARDWARE Y PARÁMETROS
# ==========================================
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

IMG_HEIGHT = 1088
IMG_WIDTH = 1920
BATCH_SIZE = 12  
EPOCHS = 100
LATENT_CHANNELS = 128
GET_WEIGHTS = 0
VGG_ON = 0
TFRECORDS_DIR = "/remote-repositorio/afrodita/repo-ultra/lpetidier_tfg/data/tfrecords/"
CHECKPOINT_DIR = "checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==========================================
# 1. PREPARACIÓN DE DATOS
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
    # CRÍTICO PARA XLA: Declarar dimensiones estáticas
    img.set_shape([IMG_HEIGHT, IMG_WIDTH, 3])
    return img, img

train_files = tf.io.gfile.glob(os.path.join(TFRECORDS_DIR, "train_*.tfrecord"))
train_ds = tf.data.TFRecordDataset(train_files, num_parallel_reads=tf.data.AUTOTUNE)
train_ds = train_ds.shuffle(2000).map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_files = tf.io.gfile.glob(os.path.join(TFRECORDS_DIR, "val_*.tfrecord"))
val_ds = tf.data.TFRecordDataset(val_files, num_parallel_reads=tf.data.AUTOTUNE)
val_ds = val_ds.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ==========================================
# 2. EL JUEZ SUPREMO (VGG16)
# ==========================================
if VGG_ON:
    print("Cargando la red VGG16 para la Perceptual Loss...", flush=True)
    vgg = VGG16(include_top=False, weights='imagenet', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    vgg.trainable = False 
    capa_juez = vgg.get_layer('block3_conv3').output
    extractor_caracteristicas = Model(inputs=vgg.input, outputs=capa_juez)
    extractor_caracteristicas.trainable = False
else:
    print("No toca vgg")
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
# 3. FUNCIONES DE PÉRDIDA Y MÉTRICAS
# ==========================================
def perceptual_loss_fn(y_true, y_pred):
    y_true_rgb = ycbcr_to_rgb(y_true)
    y_pred_rgb = ycbcr_to_rgb(y_pred)
    y_true_255 = y_true_rgb * 255.0
    y_pred_255 = y_pred_rgb * 255.0
    y_true_vgg = preprocess_input(y_true_255)
    y_pred_vgg = preprocess_input(y_pred_255)
    features_true = extractor_caracteristicas(y_true_vgg)
    features_pred = extractor_caracteristicas(y_pred_vgg)
    features_true_32 = tf.cast(features_true, tf.float32)
    features_pred_32 = tf.cast(features_pred, tf.float32)
    return tf.reduce_mean(tf.square(features_true_32 - features_pred_32))

def ultimate_loss(y_true, y_pred):
    mae = tf.reduce_mean(tf.abs(y_true - y_pred))
    ssim_loss = 1 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    
    mae_32 = tf.cast(mae, tf.float32)
    ssim_loss_32 = tf.cast(ssim_loss, tf.float32)
    
    # Inicializamos p_loss a 0 por defecto
    p_loss_32 = tf.constant(0.0, dtype=tf.float32)
    
    if VGG_ON:
        p_loss = perceptual_loss_fn(y_true, y_pred)
        p_loss_32 = tf.cast(p_loss, tf.float32)
        total_loss = (0.15 * mae_32) + (0.85 * ssim_loss_32) + (1e-6 * p_loss_32)
    else:
        total_loss = (0.20 * mae_32) + (0.80 * ssim_loss_32)
        
    return total_loss, p_loss_32

def psnr_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.psnr(y_true, y_pred, max_val=1.0))

def ssim_metric(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))

# ==========================================
# 4. INSTANCIAR MODELO Y OPTIMIZADOR
# ==========================================
print("Instanciando el modelo...", flush=True)
model = ConvolutionalAutoencoder(input_channels=3, spatial_bottleneck_channels=LATENT_CHANNELS)

print("Inicializando arquitectura (Pase Fantasma)...", flush=True)
imagen_fantasma = tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 3))
_ = model(imagen_fantasma)

if GET_WEIGHTS == 1:
    try:
        model.load_weights(f"{CHECKPOINT_DIR}/model_perceptual_best_v5_128ch.keras")
        print("Pesos previos cargados correctamente.", flush=True)
    except:
        print("No se encontraron pesos previos. Iniciando desde cero.", flush=True)

# Configuración del optimizador con LossScale (esencial para mixed_float16)
base_optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
optimizer = mixed_precision.LossScaleOptimizer(base_optimizer)

# ==========================================
# 5. PASOS DE ENTRENAMIENTO (XLA COMPILADOS)
# ==========================================
@tf.function
def train_step(x_batch, y_batch):
    with tf.GradientTape() as tape:
        predictions = model(x_batch, training=True)
        loss, p_loss = ultimate_loss(y_batch, predictions)
        scaled_loss = optimizer.scale_loss(loss)

    # Calculamos gradientes de la pérdida ESCALADA
    scaled_gradients = tape.gradient(scaled_loss, model.trainable_variables)
    
    # Aplicamos gradientes
    optimizer.apply_gradients(zip(scaled_gradients, model.trainable_variables))
    
    return loss, p_loss

# Se retira jit_compile=True porque la red VGG16 de la perceptual_loss suele dar error en XLA
@tf.function
def val_step(x_batch, y_batch):
    reconstructions = model(x_batch, training=False)
    loss, p_loss = ultimate_loss(y_batch, reconstructions)
    ssim = ssim_metric(y_batch, reconstructions)
    psnr = psnr_metric(y_batch, reconstructions)
    return loss, p_loss, ssim, psnr

# ==========================================
# 6. BUCLE DE ENTRENAMIENTO PERSONALIZADO
# ==========================================
print("\n🚀 Iniciando entrenamiento puro en L40S...", flush=True)

# Preparar archivo CSV
csv_path = f"{CHECKPOINT_DIR}/training_log_perceptual_v5_128ch.csv"
csv_exists = os.path.isfile(csv_path)
csv_file = open(csv_path, 'a', newline='')
csv_writer = csv.writer(csv_file)
if not csv_exists:
    csv_writer.writerow(['epoch', 'train_loss', 'train_p_loss', 'val_loss', 'val_p_loss', 'val_ssim', 'val_psnr', 'lr'])

# Variables para Callbacks manuales
best_val_loss = float('inf')
best_val_ssim = -1.0
patience_es_counter = 0
patience_lr_counter = 0

# Seguimiento de métricas por época
train_loss_tracker = tf.keras.metrics.Mean()
train_p_loss_tracker = tf.keras.metrics.Mean()
val_loss_tracker = tf.keras.metrics.Mean()
val_p_loss_tracker = tf.keras.metrics.Mean()
val_ssim_tracker = tf.keras.metrics.Mean()
val_psnr_tracker = tf.keras.metrics.Mean()

for epoch in range(EPOCHS):
    print(f"\nÉpoca {epoch+1}/{EPOCHS}", flush=True)
    start_time = time.time()
    
    # Reiniciar trackers
    train_loss_tracker.reset_state()
    train_p_loss_tracker.reset_state()
    val_loss_tracker.reset_state()
    val_p_loss_tracker.reset_state()
    val_ssim_tracker.reset_state()
    val_psnr_tracker.reset_state()

    # --- FASE DE ENTRENAMIENTO ---
    for step, (x_batch, y_batch) in enumerate(train_ds):
        loss, p_loss = train_step(x_batch, y_batch)
        train_loss_tracker.update_state(loss)
        train_p_loss_tracker.update_state(p_loss)
        
        # Eliminado el end='\r' y espaciado el print para no inundar el .out
        if step % 100 == 0:
            print(f"  Lote {step} - loss: {train_loss_tracker.result():.4f} - p_loss: {train_p_loss_tracker.result():.4f}", flush=True)

    # --- FASE DE VALIDACIÓN ---
    for x_batch_val, y_batch_val in val_ds:
        v_loss, v_p_loss, v_ssim, v_psnr = val_step(x_batch_val, y_batch_val)
        val_loss_tracker.update_state(v_loss)
        val_p_loss_tracker.update_state(v_p_loss)
        val_ssim_tracker.update_state(v_ssim)
        val_psnr_tracker.update_state(v_psnr)

    # --- RESULTADOS Y CONSOLA ---
    t_loss = train_loss_tracker.result().numpy()
    t_p_loss = train_p_loss_tracker.result().numpy()
    v_loss = val_loss_tracker.result().numpy()
    v_p_loss = val_p_loss_tracker.result().numpy()
    v_ssim = val_ssim_tracker.result().numpy()
    v_psnr = val_psnr_tracker.result().numpy()
    current_lr = base_optimizer.learning_rate.numpy()
    
    print(f"  Tiempo: {time.time() - start_time:.0f}s | t_loss: {t_loss:.4f} | v_loss: {v_loss:.4f} | v_p_loss: {v_p_loss:.4f} | v_ssim: {v_ssim:.4f} | v_psnr: {v_psnr:.2f}", flush=True)

    # Escribir CSV
    csv_writer.writerow([epoch+1, t_loss, t_p_loss, v_loss, v_p_loss, v_ssim, v_psnr, current_lr])
    csv_file.flush()

    # --- LOGICA DE CALLBACKS ---
    # Model Checkpoint (Prioriza SSIM alto)
    if v_ssim > best_val_ssim:
        print(f"  [+] SSIM mejoró de {best_val_ssim:.4f} a {v_ssim:.4f}. Guardando modelo...", flush=True)
        best_val_ssim = v_ssim
        model.save(f"{CHECKPOINT_DIR}/model_perceptual_best_v5_65ch_pl.keras")
        
    # ReduceLROnPlateau y Early Stopping (Monitorizan val_loss baja)
    if v_loss < best_val_loss - 0.0002: # min_delta
        best_val_loss = v_loss
        patience_es_counter = 0
        patience_lr_counter = 0
    else:
        patience_es_counter += 1
        patience_lr_counter += 1
        
    if patience_lr_counter >= 6: # factor=0.1, min_lr=1e-7
        new_lr = max(current_lr * 0.1, 1e-7)
        if new_lr < current_lr:
            print(f"  [-] Reduciendo Learning Rate a {new_lr:.1e}", flush=True)
            base_optimizer.learning_rate.assign(new_lr)
            patience_lr_counter = 0 # reset
            
    if patience_es_counter >= 10:
        print(f"  [!] EarlyStopping activado. Sin mejoras en 10 épocas.", flush=True)
        break

csv_file.close()
print("Entrenamiento finalizado.", flush=True)