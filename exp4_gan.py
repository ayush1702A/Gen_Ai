# Experiment No. 4: Building GAN for Image Generation

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

latent_dim = 64

# 1. Build Generator Network
generator = models.Sequential([
    layers.Dense(128, activation='relu', input_dim=latent_dim),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dense(784, activation='tanh'),
    layers.Reshape((28, 28, 1))
], name="Generator")

# 2. Build Discriminator Network
discriminator = models.Sequential([
    layers.Flatten(input_shape=(28, 28, 1)),
    layers.Dense(256, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
], name="Discriminator")

discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Combined Adversarial Model
discriminator.trainable = False
gan_input = layers.Input(shape=(latent_dim,))
gan_output = discriminator(generator(gan_input))
gan = models.Model(gan_input, gan_output)
gan.compile(optimizer='adam', loss='binary_crossentropy')

# 4. Simulated Training Loop on MNIST
(x_train, _), _ = tf.keras.datasets.mnist.load_data()
x_train = (x_train.astype(np.float32) - 127.5) / 127.5
x_train = np.expand_dims(x_train, axis=-1)

batch_size = 128
for step in range(1, 501):
    idx = np.random.randint(0, x_train.shape[0], batch_size)
    real_imgs = x_train[idx]
    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    fake_imgs = generator.predict(noise, verbose=0)

    discriminator.trainable = True
    d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((batch_size, 1)))
    d_loss_fake = discriminator.train_on_batch(fake_imgs, np.zeros((batch_size, 1)))
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

    discriminator.trainable = False
    g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))
    if step % 100 == 0:
        print(f"Step {step:3d}/500 | D_Loss: {d_loss[0]:.4f} | D_Acc: {d_loss[1]*100:.1f}% | G_Loss: {g_loss:.4f}")
