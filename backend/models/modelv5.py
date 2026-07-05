import tensorflow as tf
from tensorflow.keras import layers, Model

@tf.keras.utils.register_keras_serializable()
class ConvolutionalAutoencoder(Model):
    def __init__(self, input_channels=3, spatial_bottleneck_channels=32, **kwargs):
        super().__init__(**kwargs) 
        self.input_channels = input_channels
        # Guardamos esta variable para que get_config funcione correctamente luego
        self.spatial_bottleneck_channels = spatial_bottleneck_channels 
        
        # Dimensiones para 1088x1920 tras 4 reducciones espaciales (factor 16)
        self.last_h, self.last_w = 68, 120 

        # --- BLOQUE ENCODER (Queda intacto) ---
        self.enc_layers = [
            layers.Conv2D(32, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Conv2D(64, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Conv2D(128, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Conv2D(256, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            # Cuello de botella espacial (68, 120)
            layers.Conv2D(spatial_bottleneck_channels, 1, strides=1, padding='same'),
            layers.LeakyReLU(alpha=0.2)
        ]

        # --- BLOQUE DECODER (V4: PixelShuffle / Sub-Pixel Convolution) ---
        self.dec_layers = [
            # 0. EXPANSIÓN: Pasamos de 32 a 256 canales para recuperar contexto
            # (68, 120, 32) -> (68, 120, 256)
            layers.Conv2D(256, 3, strides=1, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            # 1. Subimos a (136, 240, 128)
            # Queremos 128 canales de salida -> Necesitamos 128 * 4 = 512 filtros
            layers.Conv2D(512, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.LeakyReLU(alpha=0.2),
            
            # 2. Subimos a (272, 480, 64)
            # Queremos 64 canales de salida -> Necesitamos 64 * 4 = 256 filtros
            layers.Conv2D(256, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.LeakyReLU(alpha=0.2),
            
            # 3. Subimos a (544, 960, 32)
            # Queremos 32 canales de salida -> Necesitamos 32 * 4 = 128 filtros
            layers.Conv2D(128, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            layers.LeakyReLU(alpha=0.2),
            
            # 4. Subimos a (1088, 1920, 3) -> Salida final
            # Queremos 3 canales RGB de salida -> Necesitamos 3 * 4 = 12 filtros
            layers.Conv2D(12, 3, strides=1, padding='same'),
            layers.Lambda(lambda x: tf.nn.depth_to_space(x, block_size=2)),
            # Usamos activación separada para asegurar que el cast a float32 actúe sobre la imagen final
            layers.Activation("sigmoid", dtype='float32')
        ]

    def encode(self, x):
        """Pasa de imagen a tensor comprimido espacialmente"""
        for layer in self.enc_layers:
            x = layer(x)
        return x

    def decode(self, z):
        """Pasa de tensor comprimido a imagen reconstruida"""
        for layer in self.dec_layers:
            z = layer(z)
        return z

    def call(self, x):
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction

    def get_config(self):
        config = super().get_config()
        config.update({
            "input_channels": self.input_channels,
            "spatial_bottleneck_channels": self.spatial_bottleneck_channels # ¡Corregido!
        })
        return config
def load_model_instance(model_path):
    # Cargar el modelo desde un archivo .keras
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"ConvolutionalAutoencoder": ConvolutionalAutoencoder}, 
        compile=False)
        