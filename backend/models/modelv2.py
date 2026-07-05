import tensorflow as tf
from tensorflow.keras import layers, Model

@tf.keras.utils.register_keras_serializable()
class ConvolutionalAutoencoder(Model):
    def __init__(self, input_channels=3, spatial_bottleneck_channels=32, **kwargs):
        # Repensamos latent_dim: En lugar de un vector plano de 512,
        # ahora usamos una rejilla espacial con X canales de profundidad.
        super().__init__(**kwargs) 
        self.input_channels = input_channels
        
        # Dimensiones para 1088x1920 tras 5 reducciones (factor 32)
        # 1088 / 32 = 34 | 1920 / 32 = 60
        self.last_h, self.last_w = 34, 60
        self.last_c = 256 # Profundidad tras las 5 convs del encoder

        # --- BLOQUE ENCODER ---
        self.enc_layers = [
            # Entrada: (1088, 1920, 3) -> LeakyReLU -> Strides
            layers.Conv2D(32, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Conv2D(64, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Conv2D(128, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Conv2D(256, 3, strides=2, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            # --- NUEVO CUELLO DE BOTELLA ESPACIAL ---
            # Usamos Conv2D 1x1 para cambiar la profundidad (filtros) sin afectar la rejilla espacial.
            # La dimensión espacial real aquí es (68, 120).
            layers.Conv2D(spatial_bottleneck_channels, 1, strides=1, padding='same'),
            layers.LeakyReLU(alpha=0.2)
            # Salida Latente Final: (None, 68, 120, spatial_bottleneck_channels)
        ]

        # --- BLOQUE DECODER (V2: Resize-Convolution para evitar Checkerboard) ---
        self.dec_layers = [
            # Subimos a (136, 240, 128)
            layers.UpSampling2D(size=(2, 2), interpolation='bilinear'),
            layers.Conv2D(128, 3, strides=1, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            # Subimos a (272, 480, 64)
            layers.UpSampling2D(size=(2, 2), interpolation='bilinear'),
            layers.Conv2D(64, 3, strides=1, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            # Subimos a (544, 960, 32)
            layers.UpSampling2D(size=(2, 2), interpolation='bilinear'),
            layers.Conv2D(32, 3, strides=1, padding='same'),
            layers.LeakyReLU(alpha=0.2),
            
            # Subimos a (1088, 1920, 3) -> Salida final
            layers.UpSampling2D(size=(2, 2), interpolation='bilinear'),
            # Mantenemos sigmoid y float32 en la última capa para la imagen final
            layers.Conv2D(3, 3, strides=1, padding='same', activation="sigmoid", dtype='float32')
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
            "spatial_bottleneck_channels": 256 # Valor por defecto
        })
        return config
    
def load_model_instance(model_path):
    # Cargar el modelo desde un archivo .keras
    return tf.keras.models.load_model(
        model_path,
        compile=False)