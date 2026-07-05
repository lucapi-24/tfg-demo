import tensorflow as tf
from tensorflow.keras import layers, Model

@tf.keras.utils.register_keras_serializable()
class HyperpriorAutoencoder(Model):
    def __init__(self, input_channels=3, spatial_bottleneck_channels=32, hyper_channels=16, **kwargs):
        super().__init__(**kwargs) 
        self.input_channels = input_channels
        self.spatial_bottleneck_channels = spatial_bottleneck_channels 
        self.hyper_channels = hyper_channels
        
        # Dimensiones base: 1088x1920
        # Latente Principal (z): 68x120 (Factor 16)
        # Latente Hyper (zh): 17x30 (Factor 4 respecto a z, Factor 64 total)

        # =====================================================================
        # 1. ENCODER PRINCIPAL (Imagen x -> Latente z)
        # =====================================================================
        self.enc_main = [
            layers.Conv2D(32, 3, strides=2, padding='same'),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2D(64, 3, strides=2, padding='same'),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2D(128, 3, strides=2, padding='same'),
            layers.LeakyReLU(negative_slope=0.2),
            layers.Conv2D(256, 3, strides=2, padding='same'),
            layers.LeakyReLU(negative_slope=0.2),
            # Cuello de botella principal (68, 120, 32)
            layers.Conv2D(spatial_bottleneck_channels, 1, strides=1, padding='same'),
            layers.LeakyReLU(negative_slope=0.2)
        ]

        # =====================================================================
        # 2. ENCODER HYPERPRIOR (Latente z -> Latente Hyper zh)
        # =====================================================================
        self.enc_hyper = [
            # Analizamos las características absolutas de z (la magnitud de la información)
            layers.Lambda(lambda x: tf.abs(x)),
            layers.Conv2D(32, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            # Reducimos a un espacio hiper-comprimido (17, 30, 16)
            layers.Conv2D(hyper_channels, 3, strides=2, padding='same'),
        ]

        # =====================================================================
        # 3. DECODER HYPERPRIOR (Latente Hyper zh -> Estimación de Escalas \sigma)
        # =====================================================================
        self.dec_hyper = [
            layers.Conv2DTranspose(32, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            # Reconstruimos a las dimensiones de z (68, 120, 32)
            layers.Conv2DTranspose(spatial_bottleneck_channels, 3, strides=2, padding='same'),
            # Activación Relu/Softplus: Las desviaciones estándar (\sigma) DEBEN ser positivas y mayores que cero
            layers.Activation('softplus') 
        ]

        # =====================================================================
        # 4. DECODER PRINCIPAL (Latente z cuantizado -> Reconstrucción \hat{x})
        # =====================================================================
        self.dec_main = [
            # Expansión inicial
            layers.Conv2D(256, 3, strides=1, padding='same'),
            layers.LeakyReLU(negative_slope=0.2),
            
            # Sub-Pixel Conv 1: (68, 120) -> (136, 240, 128)
            layers.Conv2D(128 * 4, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.LeakyReLU(negative_slope=0.2),
            
            # Sub-Pixel Conv 2: (136, 240) -> (272, 480, 64)
            layers.Conv2D(64 * 4, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.LeakyReLU(negative_slope=0.2),
            
            # Sub-Pixel Conv 3: (272, 480) -> (544, 960, 32)
            layers.Conv2D(32 * 4, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.LeakyReLU(negative_slope=0.2),
            
            # Sub-Pixel Conv 4: (544, 960) -> (1088, 1920, 3)
            layers.Conv2D(3 * 4, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.Activation("sigmoid", dtype='float32')
        ]

    # --- Funciones de flujo interno ---
    def encode_main(self, x):
        for layer in self.enc_main: x = layer(x)
        return x

    def encode_hyper(self, z):
        for layer in self.enc_hyper: z = layer(z)
        return z

    def decode_hyper(self, zh):
        for layer in self.dec_hyper: zh = layer(zh)
        return zh

    def decode_main(self, z_quantized):
        for layer in self.dec_main: z_quantized = layer(z_quantized)
        return z_quantized

    def call(self, x, training=False):
        # 1. Extraer latente principal
        z = self.encode_main(x)
        
        # 2. El Hyperprior analiza el latente principal
        zh = self.encode_hyper(z)
        
        # 3. Cuantización dependiente del contexto
        if training:
            # En entrenamiento sumamos ruido uniforme para permitir el paso del gradiente
            noise_z = tf.random.uniform(tf.shape(z), -0.5, 0.5, dtype=z.dtype)
            z_quantized = z + noise_z
            
            noise_zh = tf.random.uniform(tf.shape(zh), -0.5, 0.5, dtype=z.dtype)
            zh_quantized = zh + noise_zh
        else:
            # En test/inferencia cuantizamos a enteros de forma estricta
            z_quantized = tf.round(z)
            zh_quantized = tf.round(zh)

        # 4. Generar el mapa de escalas usando el hyper-latente cuantizado
        scales = self.decode_hyper(zh_quantized)
            
        # 5. El Decoder Principal usa el latente corregido para reconstruir con máxima calidad
        reconstruction = self.decode_main(z_quantized)
        
        return {
            "reconstruction": reconstruction,
            "z_quantized": z_quantized,
            "zh_quantized": zh_quantized,
            "scales": scales
        }

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_channels": self.input_channels,
            "spatial_bottleneck_channels": self.spatial_bottleneck_channels,
            "hyper_channels": self.hyper_channels
        })
        return config
    
def load_model_instance(model_path):
    # Cargar el modelo desde un archivo .keras
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"HyperpriorAutoencoder": HyperpriorAutoencoder}, 
        compile=False)