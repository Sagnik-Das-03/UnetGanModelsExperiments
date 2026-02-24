# import tensorflow as tf

# def focal_loss(alpha=0.25, gamma=2.0):
#     def loss(y_true, y_pred):
#         y_pred = tf.keras.backend.clip(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
#         cross_entropy = -y_true * tf.keras.backend.log(y_pred)
#         weight = alpha * tf.keras.backend.pow(1 - y_pred, gamma)
#         return tf.keras.backend.sum(weight * cross_entropy, axis=-1)
#     return loss

# def dice_loss(y_true, y_pred):
#     smooth = tf.keras.backend.epsilon()
#     y_true_f = tf.keras.backend.flatten(y_true)
#     y_pred_f = tf.keras.backend.flatten(y_pred)
#     intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
#     return 1 - (2.0 * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

# def combined_loss(y_true, y_pred, alpha=0.5, beta=0.5):
#     focal = focal_loss()(y_true, y_pred)
#     dice = dice_loss(y_true, y_pred)
#     return alpha * focal + beta * dice

import tensorflow as tf

def focal_loss(alpha=0.25, gamma=2.0):
    """
    Focal loss for multiclass segmentation.
    Assumes y_true is one-hot encoded and y_pred is a softmax probability output.
    """
    def loss(y_true, y_pred):
        # Clip predictions to avoid log(0) issues
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        # Compute cross-entropy loss per class
        cross_entropy = -y_true * tf.math.log(y_pred)
        # Compute the focal weighting factor
        weight = alpha * tf.math.pow(1 - y_pred, gamma)
        # Sum over the class dimension (last axis)
        loss_value = tf.reduce_sum(weight * cross_entropy, axis=-1)
        return loss_value
    return loss

def dice_loss(y_true, y_pred):
    """
    Dice loss for multiclass segmentation.
    Assumes y_true is one-hot encoded and y_pred is a softmax probability output.
    """
    smooth = tf.keras.backend.epsilon()
    # y_true and y_pred shape: (batch, height, width, num_classes)
    # Compute intersection and sums for each class for each sample
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2])
    sums = tf.reduce_sum(y_true, axis=[1, 2]) + tf.reduce_sum(y_pred, axis=[1, 2])
    # Compute Dice for each class
    dice_per_class = (2.0 * intersection + smooth) / (sums + smooth)
    # Average dice over classes for each sample, then compute loss as (1 - dice)
    dice_loss_value = 1 - tf.reduce_mean(dice_per_class, axis=-1)
    return dice_loss_value

def combined_loss(y_true, y_pred, alpha=0.5, beta=0.5):
    """
    Combined loss that is a weighted sum of focal loss and dice loss.
    """
    focal = focal_loss()(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return alpha * focal + beta * dice



from tensorflow.keras.metrics import MeanIoU
print(tf.__version__)
import sys
print(sys.version)

# For binary segmentation

"""
Generator:
The encoder-decoder architecture consists of:
encoder:
C64-C128-C256-C512-C512-C512-C512-C512
decoder:
CD512-CD512-CD512-C512-C256-C128-C64


Discriminator
C64-C128-C256-C512
After the last layer, a convolution is applied to map to
a 1-dimensional output, followed by a Sigmoid function.
"""
import gc
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
import numpy as np
from scipy.linalg import sqrtm
import cv2
import pandas as pd
from numpy import zeros
from numpy import ones
import numpy as np
from numpy import cov, trace, iscomplexobj
from numpy.random import randint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.initializers import RandomNormal
from tensorflow.keras.initializers import GlorotUniform
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Conv2DTranspose
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import Concatenate
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import Multiply
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import UpSampling2D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import Dense, Reshape, Permute, Multiply, Lambda
import tensorflow.keras.backend as K
from matplotlib import pyplot as plt
from tensorflow.keras.regularizers import l2
# from tensorflow_addons.layers import InstanceNormalization
# from tensorflow.keras.utils import plot_model
import os
import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
warnings.filterwarnings("ignore", category=UserWarning, message="`lr` is deprecated in `keras` optimizer")
from skimage.metrics import structural_similarity as ssim
import numpy as np
from scipy.linalg import sqrtm
# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Suppress specific TensorFlow warnings
tf.get_logger().setLevel('ERROR')

# Optional: If you want to suppress warnings from other libraries as well
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

from datetime import datetime

# Get the current date and time
current_datetime = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
# RED = "\033[91m"
# GREEN = "\033[92m"
YELLOW = "\033[93m"
# BLUE = "\033[94m"
# CYAN = "\033[96m"
# RESET = "\033[0m"

# Define ANSI color codes for bold and bright colors
RED = "\033[1;91m"
GREEN = "\033[1;92m"
# YELLOW = "\033[93m"
BLUE = "\033[1;94m"
CYAN = "\033[1;96m"
RESET = "\033[0m"  # Reset color

#############################################################################
#Define generator, discriminator, gan and other helper functions
#We will use functional way of defining model and not sequential
#as we have multiple inputs; both images and corresponding labels.
########################################################################

#Since pix2pix is a conditional GAN, it takes 2 inputs - image and corresponding label
#For pix2pix the label will be another image.

# define the standalone discriminator model
#Given an input image, the Discriminator outputs the likelihood of the image being real.
    #Binary classification - true or false (1 or 0). So using sigmoid activation.
#Think of discriminator as a binary classifier that is classifying images as real/fake.

# From the paper C64-C128-C256-C512
#After the last layer, conv to 1-dimensional output, followed by a Sigmoid function.


# Define a discriminator block
def discriminator_block(layer_input, filters, kernel_size=(4,4), strides=(2, 2),regularizer=l2(1e-4), init=RandomNormal(stddev=0.02), use_spectral_norm = False):
    if use_spectral_norm:
        # d = tfa.layers.SpectralNormalization(Conv2D(filters, kernel_size, strides=strides, padding='same', kernel_initializer=init, kernel_regularizer = regularizer))(layer_input)
        d = Conv2D(filters, kernel_size, strides=strides, padding='same', kernel_initializer=init)(layer_input)
    else:
        d = Conv2D(filters, kernel_size, strides=strides, padding='same', kernel_initializer=init)(layer_input)
    """Discriminator block with Conv2D, BatchNormalization, and LeakyReLU."""
    # d = Conv2D(filters, kernel_size, strides=strides, padding='same', kernel_initializer=init)(layer_input)
    d = Dropout(rate = 0.5)(d)
    # d = tfa.layers.InstanceNormalization()(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)
    return d


# Define the discriminator model
def define_discriminator(image_shape, num_classes=4):
    print(f"{YELLOW}load/compile DISCRIMINATOR {image_shape}{RESET}")
    # weight initialization
    init = RandomNormal(stddev=0.02) # As described in the original paper
    # init = GlorotUniform() # As described in the original paper
    img_input = Input(shape=image_shape)  # (H, W, 3)
    mask_input = Input(shape=(image_shape[0], image_shape[1], num_classes)) 
    # source image input
    # in_src_image = Input(shape=image_shape)  # Image we want to convert to another image
    in_src_image = img_input  # Image we want to convert to another image

    # target image input
    # in_target_image = Input(shape=image_shape)  # Image we want to generate after training
    in_target_image = mask_input  # Image we want to generate after training
    
    # concatenate images, channel-wise
    merged = Concatenate()([in_src_image, in_target_image])
    print(merged.shape)
    # C64: 4x4 kernel Stride 2x2
    d = discriminator_block(merged, 64, strides=(2, 2), init=init)
    # C128: 4x4 kernel Stride 2x2
    d = discriminator_block(d, 64, strides=(2, 2), init=init)
    d = residual_block(d, 64)
    # C256: 4x4 kernel Stride 2x2
    d = discriminator_block(d, 128, strides=(2, 2), init=init)
    # C512: 4x4 kernel Stride 2x2 (Optional)
    d = discriminator_block(d, 128, strides=(2, 2), init=init)
    d = residual_block(d, 128)
    # d = discriminator_block(d, 128, strides=(2, 2), init=init)
    # d = discriminator_block(d, 128, strides=(2, 2), init=init)
    # d = residual_block(d, 128)
    d = discriminator_block(d, 256, strides=(2, 2), init=init)
    d = discriminator_block(d, 256, strides=(2, 2), init=init)
    d = residual_block(d, 256)

    # Second last output layer: 4x4 kernel but Stride 1x1
    d = Conv2D(512, (4,4), padding='same', kernel_initializer=init)(d)
    d = residual_block(d, 512)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)

    # Patch output
    d = Conv2D(1, (4,4), padding='same', kernel_initializer=init)(d)
    patch_out = Activation('sigmoid')(d)
    print(patch_out.shape)
    # Define model
    model = Model([in_src_image, in_target_image], patch_out, name= "Discriminator")

    # Compile model
    opt = Adam(learning_rate = 0.0001, beta_1=0.5)
    # opt = Adam(lr=0.0001, beta_1=0.5)
    # opt = AdamW(lr=0.0002, weight_decay = 1e-4)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])

    return model












##############################
#Now define the generator - in our case we will define a U-net
# define an encoder block to be used in generator
def encoder_block(layer_in, n_filters, batchnorm=True, dropout=False, use_residual=False):
    # Weight initialization
    init = RandomNormal(stddev=0.02)
    # init = GlorotUniform()
    # regularizer=l2(1e-4)
    g = multi_scale_block(layer_in, n_filters)
    # g = Conv2D(n_filters, kernel_size=(4,4), strides=(2,2), padding='same', kernel_initializer=init)(layer_in)
    # Add downsampling layer
    g = Conv2D(n_filters, kernel_size=(4,4), strides=(2,2), padding='same', kernel_initializer=init)(g)

    # Optionally add BatchNormalization
    if batchnorm:
        g = BatchNormalization()(g, training=True)
    # Add LeakyReLU activation
    g = LeakyReLU(alpha=0.2)(g)
    # Optionally add dropout
    if dropout:
        g = Dropout(0.2)(g, training=True)
    # Optionally add residual connection
    if use_residual:
        g = residual_block(g, n_filters)

    return g

def decoder_block(layer_in, skip_in, n_filters, dropout=True, use_residual=False):
    # Weight initialization with a normal distribution
    init = RandomNormal(stddev=0.02)
    # init = GlorotUniform()
    # regularizer=l2(1e-4)
    g = dilation_block(layer_in, n_filters)
    # g = Conv2DTranspose(n_filters, kernel_size=(4,4), strides=(2,2), padding='same', kernel_initializer=init)(layer_in)
    # Add upsampling layer with Conv2DTranspose
    g = Conv2DTranspose(n_filters, kernel_size=(4,4), strides=(2,2), padding='same', kernel_initializer=init)(g)
    # Add batch normalization
    g = BatchNormalization()(g, training=True)

    # Optionally add dropout
    if dropout:
        g = Dropout(0.2)(g, training=True)

    # Optional Dilated Convolution
    if use_residual:
        g = residual_block(g, n_filters)

    # Attention block
    attention = attention_block(g, skip_in, n_filters, bn=True)

    # Merge with skip connection
    merged = Concatenate()([attention, g])

    # Apply ReLU activation
    g = Activation('relu')(merged)

    return g

def residual_block(layer_in, n_filters):
    init = RandomNormal(stddev=0.02)

    # First convolution
    g = Conv2D(n_filters, kernel_size=(4,4), padding='same', kernel_initializer=init)(layer_in)
    g = BatchNormalization()(g, training=True)
    g = Activation('relu')(g)

    # Second convolution
    g = Conv2D(n_filters, kernel_size=(4,4), padding='same', kernel_initializer=init)(g)
    g = BatchNormalization()(g, training=True)

    # Add input to the convolutional block (residual connection)
    g = Add()([g, layer_in])
    g = Activation('relu')(g)

    return g

def multi_scale_block(layer_in, n_filters):
    # Original path
    path1 = Conv2D(n_filters, kernel_size=(4,4), padding='same', activation='relu')(layer_in)

    # Downsample and process
    path2 = MaxPooling2D(pool_size=(2,2))(layer_in)
    path2 = Conv2D(n_filters, kernel_size=(4,4), padding='same', activation='relu')(path2)
    path2 = UpSampling2D(size=(2,2))(path2)

    # Concatenate
    merged = Concatenate()([path1, path2])

    return merged

def dilation_block(input_tensor, filters, kernel_size=(4, 4), dilation_rates=[1, 2, 4, 8], activation='relu'):
    """
    Creates a dilation block with multiple dilated convolutions.

    Args:
    input_tensor -- Input tensor to the block
    filters -- Number of filters for each convolution layer
    kernel_size -- Size of the convolution kernel
    dilation_rates -- List of dilation rates for each convolution
    activation -- Activation function to use

    Returns:
    x -- Output tensor
    """

    # Apply multiple dilated convolutions
    convs = []
    for rate in dilation_rates:
        x = Conv2D(filters, kernel_size, padding='same', dilation_rate=rate)(input_tensor)
        x = BatchNormalization()(x)
        x = Activation(activation)(x)
        convs.append(x)

    # Concatenate the outputs
    x = Concatenate()(convs)

    return x

def attention_block(skip_in, layer_in, n_filters, bn=False):
    # Convolution on skip_in
    g = Conv2D(n_filters, kernel_size=(2,2), strides=(1,1), padding='same')(skip_in)
    if bn:
        g = BatchNormalization()(g, training=True)

    # Convolution on layer_in
    x = Conv2D(n_filters, kernel_size=(2,2), strides=(1,1), padding='same')(layer_in)
    if bn:
        x = BatchNormalization()(x, training=True)

    # Adding g and x, followed by ReLU activation
    psi = Add()([g, x])
    psi = Activation('relu')(psi)


    # Second convolution and sigmoid activation
    psi = Conv2D(n_filters, kernel_size=(1,1), strides=(1,1), padding='same')(psi)
    if bn:
        psi = BatchNormalization()(psi, training=True)
    psi = Activation('sigmoid')(psi)

    # Element-wise multiplication of layer_in and psi
    return Multiply()([layer_in, psi])





# define  standalone generator model - U-net
def define_generator(image_shape=(256,256,3), num_classes = 4):
    print(f"{YELLOW}load/compile GENERATOR {image_shape}{RESET}")
    # init = RandomNormal(stddev=0.02)
    init = GlorotUniform()
    in_image = Input(shape=image_shape)

    # Encoder with optional residual connections
    e1 = encoder_block(in_image, 64, batchnorm= False, dropout= False, use_residual=True)
    e2 = encoder_block(e1, 64, batchnorm= True, dropout= True, use_residual=False)
    e3 = encoder_block(e2, 128, batchnorm= True, dropout= False, use_residual=True)
    e4 = encoder_block(e3, 128, batchnorm= True, dropout= True, use_residual=False)
    e5 = encoder_block(e4, 256, batchnorm= True, dropout= False, use_residual=True)
    e6 = encoder_block(e5, 256,batchnorm= True, dropout= True, use_residual=False)
    e7 = encoder_block(e6, 512,batchnorm= True, dropout= False, use_residual=True)

    # Bottleneck with dilated convolutions
    b = Conv2D(512, (4,4), strides=(2,2), padding='same', kernel_initializer=init)(e7)
    # b = residual_block(b, 512)
    b = Activation('relu')(b)

    # Decoder with optional convolutions
    d1 = decoder_block(b, e7, 512, dropout=False, use_residual=False)
    d2 = decoder_block(d1, e6, 256, dropout=True, use_residual=False)
    d3 = decoder_block(d2, e5, 256, dropout=False, use_residual=False)
    d4 = decoder_block(d3, e4, 128, dropout=True, use_residual=False)
    d5 = decoder_block(d4, e3, 128, dropout=False, use_residual=False)
    d6 = decoder_block(d5, e2, 64, dropout=True,  use_residual=False)
    d7 = decoder_block(d6, e1, 64, dropout=False, use_residual=False)

    # Output layer
    g = Conv2DTranspose(num_classes, (3,3), strides=(2,2), padding='same', kernel_initializer=init)(d7)
    out_image = Activation('softmax')(g)

    # Define model
    model = Model(in_image, out_image, name='Generator')
    return model






# define the combined generator and discriminator model, for updating the generator
def define_gan(g_model, d_model, image_shape):
	# make weights in the discriminator not trainable
    
	print(f"{YELLOW}load/compile GAN {image_shape}{RESET}")
	for layer in d_model.layers:
		if not isinstance(layer, BatchNormalization):
			layer.trainable = False       #Descriminator layers set to untrainable in the combined GAN but
                                                #standalone descriminator will be trainable.

	# define the source image
	in_src = Input(shape=image_shape)
	# suppy the image as input to the generator
	gen_out = g_model(in_src)
	# supply the input image and generated image as inputs to the discriminator
	dis_out = d_model([in_src, gen_out])
	# src image as input, generated image and disc. output as outputs
	model = Model(in_src, [dis_out, gen_out], name='GAN')
	iou_metric = MeanIoU(num_classes=4)
	cat_acc = tf.keras.metrics.CategoricalAccuracy('class_accuracy')
    
	#Fixing indentation by adding 1 tab to opt
	opt = Adam(learning_rate=0.0001, beta_1=0.5)
	model.compile(loss=[combined_loss, 'mae'],
                  optimizer=opt,
                  loss_weights=[1, 20],
                  metrics=[['accuracy'], [cat_acc, iou_metric]])  # Provide a list of metrics for each output
	return model








# # select a batch of random samples, returns images and target
# def generate_real_samples(dataset, n_samples, patch_shape):
# 	# unpack dataset
# 	trainA, trainB = dataset
# 	# choose random instances
# 	ix = randint(0, trainA.shape[0], n_samples)
# 	# retrieve selected images
# 	X1, X2 = trainA[ix], trainB[ix]
# 	# generate 'real' class labels (1)
# 	y = ones((n_samples, patch_shape, patch_shape, 1))
# 	return [X1, X2], y

# # generate a batch of images, returns images and targets
# def generate_fake_samples(g_model, samples, patch_shape):
# 	# generate fake instance
# 	X = g_model.predict(samples)
# 	# create 'fake' class labels (0)
# 	y = zeros((len(X), patch_shape, patch_shape, 1))
# 	return X, y








import numpy as np
from numpy.random import randint

def generate_real_samples(dataset, n_samples, patch_shape):
    # Unpack dataset
    trainA, trainB = dataset  
    # Choose random instances
    ix = randint(0, trainA.shape[0], n_samples)
    # Retrieve selected images
    X1, X2 = trainA[ix], trainB[ix]
    
    # Generate 'real' class labels (one-hot encoded for softmax)
    y = np.ones((n_samples, patch_shape, patch_shape, 1))  # One-hot real labels

    return [X1, X2], y

def generate_fake_samples(g_model, samples, patch_shape):
    # Generate fake instance
    X = g_model.predict(samples)
    
    # Create 'fake' class labels (one-hot encoded for softmax)
    y = np.zeros((len(X), patch_shape, patch_shape, 1))  # One-hot fake labels

    return X, y


# generate samples and save as a plot and save the model
#GAN models do not converge, we just want to find a good balance between
#the generator and the discriminator. Therefore, it makes sense to periodically
#save the generator model and check how good the generated image looks.
# # Global list to store mean IoU values








def calculate_mae(mask1, mask2):
    """Calculate Mean Absolute Error (MAE)."""
    mask1 = (mask1 > 0.5).astype(np.float32)
    mask2 = (mask2 > 0.5).astype(np.float32)
    mae = np.mean(np.abs(mask1 - mask2))
    return mae

def calculate_mse(mask1, mask2):
    """Calculate Mean Squared Error (MSE)."""
    mask1 = (mask1 > 0.5).astype(np.float32)
    mask2 = (mask2 > 0.5).astype(np.float32)
    mse = np.mean(np.square(mask1 - mask2))
    return mse

def compute_psnr(y_true, y_pred):
    """Calculate Peak Signal-to-Noise Ratio (PSNR)."""
    y_true = np.clip(y_true, 0, 255).astype(np.uint8)
    y_pred = np.clip(y_pred, 0, 255).astype(np.uint8)
    psnr_value = cv2.PSNR(y_true, y_pred)
    return psnr_value

from skimage.metrics import structural_similarity as ssim
import numpy as np

def compute_ssim(y_true, y_pred, win_size=None, channel_axis=None):
    """Compute Structural Similarity Index (SSIM)."""
    # Ensure images have the same shape
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Input images must have the same shape, but got {y_true.shape} and {y_pred.shape}")

    # Set default win_size if not provided
    if win_size is None:
        min_side = min(y_true.shape[:2])
        win_size = min(7, min_side)  # Set win_size to 7 or smaller dimension of the image

    # Ensure win_size is valid
    if win_size % 2 == 0:
        raise ValueError("Window size must be odd.")
    min_side = min(y_true.shape[:2])
    if win_size > min_side:
        raise ValueError(f"win_size {win_size} exceeds image extent of {min_side}.")

    # Compute SSIM
    ssim_value = ssim(y_true, y_pred, win_size=win_size, channel_axis=channel_axis, data_range=y_true.max() - y_true.min())

    return ssim_value













import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

def postprocess_prediction(prediction):
    """Convert softmax output to class labels using argmax."""
    return np.argmax(prediction, axis=-1)

def plot_single_image_set(src_image, gen_image, tar_image, i, save_path=None):
    """
    Plots an input image, ground truth mask, and generated mask with overlays.
    
    Args:
        src_image: The original input image.
        gen_image: The generated segmentation mask.
        tar_image: The ground truth segmentation mask.
        i: Image index (for saving the figure).
        save_path: Directory to save the plot (optional).
    """
    # Rotate images if needed
    src_image = np.rot90(src_image, k=-1)
    gen_image = np.rot90(gen_image, k=-1)
    tar_image = np.rot90(tar_image, k=-1)

    print("Unique values in tar_image:", np.unique(tar_image))
    print("Unique values in gen_image:", np.unique(gen_image))

    plt.figure(figsize=(16, 4))

    # Input Image
    plt.subplot(1, 5, 1)
    plt.imshow((src_image + 1) / 2.0)
    plt.title('Input Image')
    plt.axis('off')

    # Ground Truth Mask
    plt.subplot(1, 5, 2)
    plt.imshow(tar_image, cmap='jet')  # Display categorical mask with a jet colormap
    plt.title('Ground Truth Mask')
    plt.axis('off')

    # Generated Mask
    plt.subplot(1, 5, 3)
    plt.imshow(gen_image, cmap='jet')
    plt.title('Generated Mask')
    plt.axis('off')

    alpha = 0.5  # Transparency for overlay

    # Overlay: Original Image + Ground Truth Mask
    plt.subplot(1, 5, 4)
    plt.imshow((src_image + 1) / 2.0, cmap='gray', alpha=0.7)
    plt.imshow(tar_image, cmap='jet', alpha=alpha)
    plt.title('Orig Image + GT Mask')
    plt.axis('off')

    # Overlay: Original Image + Generated Mask
    plt.subplot(1, 5, 5)
    plt.imshow((src_image + 1) / 2.0, cmap='gray', alpha=0.7)
    plt.imshow(gen_image, cmap='jet', alpha=alpha)
    plt.title('Orig Image + Gen Mask')
    plt.axis('off')

    plt.tight_layout()

    # Save figure if a save path is provided
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        plt.savefig(os.path.join(save_path, f"fig_{i}.png"), dpi=300)
    
    plt.show()












def summarize_performance(step, g_model, d_model, dataset, val_dataset, epoch, n_samples=0, val_n_samples=0):
    """
    Summarizes performance by generating plots for training and validation data,
    and saving model checkpoints periodically.
    """
    # Define directories for saving plots
    train_plot_dir = "/content/drive/MyDrive/UnetGan/GAN4Attention7/checkpoints/plots/train/"
    val_plot_dir = "/content/drive/MyDrive/UnetGan/GAN4Attention7/checkpoints/plots/val/"
    os.makedirs(train_plot_dir, exist_ok=True)
    os.makedirs(val_plot_dir, exist_ok=True)

    # Generate training samples
    [X_realA, X_realB], _ = generate_real_samples(dataset, n_samples, 1)
    X_fakeB, _ = generate_fake_samples(g_model, X_realA, 1)

    # Generate validation samples
    [X_realA_val, X_realB_val], _ = generate_real_samples(val_dataset, val_n_samples, 1)
    X_fakeB_val, _ = generate_fake_samples(g_model, X_realA_val, 1)

    # Normalize images from [-1, 1] to [0, 1]
    X_realA = (X_realA + 1) / 2.0
    X_realB = (X_realB + 1) / 2.0
    X_fakeB = (X_fakeB + 1) / 2.0

    X_realA_val = (X_realA_val + 1) / 2.0
    X_realB_val = (X_realB_val + 1)
    X_fakeB_val = (X_fakeB_val + 1)


    # For validation data, apply postprocessing (argmax) on the ground truth and generated masks
    for i in range(0,5):
        gt_mask = postprocess_prediction(X_realB_val[i])
        gen_mask = postprocess_prediction(X_fakeB_val[i])
        plot_single_image_set(X_realA_val[i], gen_mask, gt_mask, i, save_path=val_plot_dir)

    print(f'Saving at: epoch: {epoch+1}, step: {step+1}')
    os.makedirs("/content/drive/MyDrive/UnetGan/GAN4Attention7/checkpoints/model", exist_ok=True)
    if (epoch + 1) % 50 == 0:
        filename2 = f"/content/drive/MyDrive/UnetGan/GAN4Attention7/checkpoints/model/generator/model_{epoch+1:06d}.h5"
        # filename4 = f"/content/drive/MyDrive/UnetGan/GAN4Attention7/checkpoints/model/discriminator/model_{epoch+1:06d}.h5"
        g_model.save(filename2)
        print(f'>Saved: GENERATOR {filename2}')
    plt.close('all')


















def save_plot(plot, filename, directory):
    # Check if the directory exists, if not, create it
    if not os.path.exists(directory):
        os.makedirs(directory)
    # Save the plot
    plot.savefig(os.path.join(directory, filename))

def plot_mean_iou(mean_iou_values, filename, directory, label, color, title):
    # Create a figure
    plt.figure(figsize=(8, 6))

    # Plot Mean IoU values, with x-axis values multiplied by 5 to reflect the epochs
    epochs = [((i+1)) for i in range(len(mean_iou_values))]
    plt.plot(epochs, mean_iou_values, marker='o', linestyle='-', color=color, label= label)

    # Set plot title and labels
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel(label)
    plt.legend()
    plt.grid(True)

    # Save the plot if filename and directory are provided
    if filename and directory:
        save_plot(plt, filename, directory)

    # Show the plot
    plt.show()


import matplotlib.pyplot as plt

def plot_loss_epoch(losses, title, filename, directory):
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(losses) + 1)  # Adjust the epoch numbers to start from 1
    plt.plot(epochs, losses, label=title, marker='o', linestyle='-', color='c')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    if filename and directory:
        save_plot(plt, filename, directory)
    plt.show()

def plot_accuracy_epoch(accuracies, title, filename, directory):
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(accuracies) + 1)  # Adjust the epoch numbers to start from 1
    plt.plot(epochs, accuracies, label=title, marker='o', linestyle='-', color='m')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    if filename and directory:
        save_plot(plt, filename, directory)
    plt.show()

def plot_accuracy_vs_loss(accuracies, losses, title, filename, directory, label1 = "Accuracy", label2 = "Loss"):
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(accuracies) + 1)  # Adjust the epoch numbers to start from 1

    # Plot accuracy
    plt.plot(epochs, accuracies, label= label1, marker='o', linestyle='-', color='b')

    # Plot loss on the same graph
    plt.plot(epochs, losses, label= label2, marker='o', linestyle='-', color='g')

    # Add title and labels
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Value')

    # Add legend and grid
    plt.legend()
    plt.grid(True)

    # Save the plot if a filename and directory are provided
    if filename and directory:
        save_plot(plt, filename, directory)

    # Show the plot
    plt.show()










def plot_train_vs_val(train, val, title, filename, directory, train_label= "Train", val_label = "Val"):
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(train) + 1)  # Adjust the epoch numbers to start from 1

    # Plot accuracy
    plt.plot(epochs, train, label=train_label, marker='o', linestyle='-', color='m')

    # Plot loss on the same graph
    plt.plot(epochs, val, label= val_label, marker='o', linestyle='-', color='g')

    # Add title and labels
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Value')

    # Add legend and grid
    plt.legend()
    plt.grid(True)

    # Save the plot if a filename and directory are provided
    if filename and directory:
        save_plot(plt, filename, directory)

    # Show the plot
    plt.show()












def save_to_txt(df, filename):

    # Calculate the maximum width for each column
    col_widths = [max(len(str(val)) for val in df[col].values) for col in df.columns]
    col_widths = [max(len(col), width) for col, width in zip(df.columns, col_widths)]

    # Create a format string for each row with justified columns
    row_format = ' | '.join([f'{{:<{width}}}' for width in col_widths])
    row_separator = '-+-'.join(['-' * width for width in col_widths])

    with open(filename, 'w') as file:
        # Write the header
        file.write(row_format.format(*df.columns) + '\n')
        file.write(row_separator + '\n')

        # Write each row
        for index, row in df.iterrows():
            file.write(row_format.format(*map(str, row.values)) + '\n')
















def train(d_model, g_model, gan_model, train_dataset, val_dataset, n_epochs=100, n_batch=1, csv_filename="epoch_summary", txt_filename="epoch_summary"):
   
    txt_dir = f"/content/drive/MyDrive/UnetGan/GAN4Attention7/dataframe/{current_datetime}/text/"
    csv_dir = f"/content/drive/MyDrive/UnetGan/GAN4Attention7/dataframe/{current_datetime}/csv/"
    os.makedirs(txt_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)

    # Initialize an empty DataFrame to store epoch data
    epoch_summary_gan = pd.DataFrame(columns=[
        'Epoch', 'D_Loss', 'D_Accuracy', 'L1_Loss', 'G_Loss', 'G_Accuracy',
        'Val_D_Loss', 'Val_D_Accuracy', 'Val_L1_Loss', 'Val_G_Loss', 'Val_G_Accuracy',
        'Mean_IoU', 'Val_Mean_IoU'
    ])

    epoch_summary_disc = pd.DataFrame(columns= [
         'Epoch', 'D_loss_Real', 'D_accuracy_Real', 'D_loss_Fake', 'D_accuracy_Fake', 'D_avg_Loss','D_avg_Accuracy',
         'val_D_loss_Real', 'val_D_accuracy_Real', 'val_D_loss_Fake', 'val_D_accuracy_Fake', 'val_D_avg_Loss','val_D_avg_Accuracy'
    ])
    epoch_data_metrics = pd.DataFrame(columns=[
        'Epoch',
        'Mean_IoU',
        # 'Mean_SSIM',
        'Mean_PSNR',
        'FID',
        'Val_Mean_IoU',
        # 'Val_Mean_SSIM',
        'Val_Mean_PSNR',
        'Val_FID'
    ])

    # Determine the output square shape of the discriminator
    n_patch = d_model.output_shape[1]
    print(f"{GREEN}n_patch : {n_patch}{RESET}")
    # Unpack train and validation datasets
    trainA, trainB = train_dataset
    valA, valB = val_dataset
    train_img_num = len(trainA)
    val_img_num = len(valA)
    # Calculate the number of batches per training epoch
    bat_per_epo = int(len(trainA) / n_batch)
    val_bat_per_epo = int(len(valA)/n_batch)
    print(f"{GREEN}train (batch per epoch) {bat_per_epo} val (batch per epoch) {val_bat_per_epo}{RESET}")
    d_losses_epoch, g_losses_epoch, l1_losses_epoch = [], [], []

    d_accuracies_epoch, g_accuracies_epoch = [], []

    d_fake_loss_epoch, d_real_loss_epoch, d_fake_acc_epoch, d_real_acc_epoch = [], [], [], []

    val_l1_losses_epoch, val_d_losses_epoch, val_g_losses_epoch, val_d_accuracies_epoch, val_g_accuracies_epoch = [], [], [], [], []

    d_val_loss_real_epoch, d_val_acc_real_epoch, d_val_loss_fake_epoch, d_val_acc_fake_epoch = [], [], [], []

    d_avg_loss_epoch, d_avg_acc_epoch = [], []
    d_val_avg_loss_epoch, d_val_avg_acc_epoch = [], []
    mean_iou_epoch, val_mean_iou_epoch = [], []  # Global list to store validation IoU  
    # Manually enumerate epochs
    for epoch in range(n_epochs):
        # Print current epoch
        print(f'{YELLOW}\nEpoch {epoch + 1}/{n_epochs}:{RESET}')

        d_fake_loss, d_real_loss, d_fake_acc, d_real_acc = [], [], [], []
        d_losses, g_losses, l1_losses = [], [], []
        d_accuracies = []
        g_accuracies = []
        mean_iou, val_mean_iou = [], []

        val_l1_losses, val_d_losses, val_g_losses, val_d_accuracies, val_g_accuracies = [], [], [], [], []
        d_val_loss_real, d_val_acc_real, d_val_loss_fake, d_val_acc_fake = [], [], [], []
        d_avg_loss, d_avg_acc = [], []
        d_val_avg_loss, d_val_avg_acc = [], []

        # Manually enumerate batches
        print(f"{GREEN}TRAINING STATUS{RESET}")
        print()
        for i in range(bat_per_epo - 1):
            # Select a batch of real samples
            [X_realA, X_realB], y_real = generate_real_samples(train_dataset, n_batch, n_patch)
            # print(f"X_realA shape: {X_realA.shape}")
            # print(f"y_real shape: {y_real.shape}")
            # print(f"X_realB shape: {X_realB.shape}")

            # Generate a batch of fake samples
            X_fakeB, y_fake = generate_fake_samples(g_model, X_realA, n_patch)
            # print(f"Y_fakeB shape: {X_realA.shape}")
            # print(f"y_fake shape: {y_real.shape}")
            # Update discriminator for real samples
            print(f"{YELLOW}training DISCRIMINATOR on real samples{RESET}")
            print()
            d_loss1 = d_model.train_on_batch([X_realA, X_realB], y_real)
            # Update discriminator for generated samples
            print(f"{YELLOW}training DISCRIMINATOR on fake samples{RESET}")
            print()
            d_loss2 = d_model.train_on_batch([X_realA, X_fakeB], y_fake)


            d_avg_loss.append( (d_loss1[0] + d_loss2[0]) /2 )
            d_avg_acc.append( (d_loss1[1] + d_loss2[1]) /2 )

            # Update the generator
            print(f"{YELLOW}training GENERATOR in combined GAN{RESET}")
            print()
            hybrid_model = gan_model.train_on_batch(X_realA, [y_real, X_realB])

            # Append parameters for plotting
            l1_losses.append(hybrid_model[0])
            d_losses.append(hybrid_model[1])
            g_losses.append(hybrid_model[2])
            d_accuracies.append(hybrid_model[3])
            g_accuracies.append(hybrid_model[4])
            mean_iou.append(hybrid_model[5])

            d_real_loss.append(d_loss1[0])
            d_real_acc.append(d_loss1[1])
            d_fake_loss.append(d_loss2[0])
            d_fake_acc.append(d_loss2[1])

            # print(gan_model.metrics_names)
            # print(hybrid_model)
            # # Print current status
            # print()
            # print(f"{BLUE}Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[ real loss: {d_loss1[0]:.3f}  real accuracy: {d_loss1[1]*100:.2f}% ]  d[ fake loss: {d_loss2[0]:.3f}  fake accuracy: {d_loss2[1]*100:.2f}% ]   avg[ loss: {((d_loss1[0] + d_loss2[0])/2):.3f}  accuracy: {(((d_loss1[1] + d_loss2[1]) / 2))*100:.2f}% ] {RESET}")
            # print()
            # print(f'{BLUE}Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[ loss: {hybrid_model[1]:.3f}  accuracy: {hybrid_model[3] * 100:.2f}% ]  L1[ loss: {hybrid_model[0]:.3f} ]   g[ loss: {hybrid_model[2]:.3f}  accuracy: {hybrid_model[4] * 100:.2f}%  iou: {hybrid_model[5]:.4f} ] {RESET}')
            # print()

        print(f"{GREEN}VALIDATION STATUS{RESET}")
        print()
        # Calculate validation metrics
        for j in range(val_bat_per_epo - 1):
            # Select a batch of validation samples
            [X_realA_val, X_realB_val], y_real_val = generate_real_samples(val_dataset, n_batch, n_patch)
            X_fakeB_val, y_fake_val = generate_fake_samples(g_model, X_realA_val, n_patch)
            print(f"{YELLOW}validating DISCRIMINATOR on real samples {RESET}")
            print()
            val_d_loss1 = d_model.evaluate([X_realA_val, X_realB_val], y_real_val, verbose=0, batch_size=n_batch)
            print(f"{YELLOW}validating DISCRIMINATOR on fake samples {RESET}")
            print()
            val_d_loss2 = d_model.evaluate([X_realA_val, X_fakeB_val], y_fake_val, verbose=0, batch_size=n_batch)
            print(f"{YELLOW}validating GENERATOR in combined GAN {RESET}")
            print()
            val_gan_loss = gan_model.evaluate(X_realA_val, [y_real_val, X_realB_val], verbose=0, batch_size=n_batch)

            d_val_loss_real.append(val_d_loss1[0])
            d_val_acc_real.append(val_d_loss1[1])
            d_val_loss_fake.append(val_d_loss2[0])
            d_val_acc_fake.append(val_d_loss2[1])

            val_l1_losses.append(val_gan_loss[0])
            val_d_losses.append(val_gan_loss[1])
            val_g_losses.append(val_gan_loss[2])
            val_d_accuracies.append(val_gan_loss[3])
            val_g_accuracies.append(val_gan_loss[4])
            val_mean_iou.append(val_gan_loss[5])

            d_val_avg_loss.append( (val_d_loss1[0] + val_d_loss2[0]) /2 )
            d_val_avg_acc.append( (val_d_loss1[1] + val_d_loss2[1]) /2 )

            print()
            print(f"{CYAN}Epoch {epoch+1}/{n_epochs} Step {j + 1}/{val_bat_per_epo - 1}: val_d[ real loss: {val_d_loss1[0]:.3f}  real accuracy: {val_d_loss1[1]*100:.2f}% ]  val_d[ fake loss: {val_d_loss2[0]:.3f}  fake accuracy: {val_d_loss2[1]*100:.2f}% ]   val_avg[ loss: {((val_d_loss1[0] + val_d_loss2[0]) / 2):.3f}  accuracy: {((val_d_loss1[1] + val_d_loss2[1]) / 2)*100:.2f}% ] {RESET}")
            print()
            print(f'{CYAN}Epoch {epoch+1}/{n_epochs} Step {j + 1}/{val_bat_per_epo - 1}: val_d[ loss: {val_gan_loss[1]:.3f}  accuracy: {val_gan_loss[3] * 100:.2f}% ]  val_L1[ loss: {val_gan_loss[0]:.3f} ]   val_g[ loss: {val_gan_loss[2]:.3f}  accuracy: {val_gan_loss[4] * 100:.2f}%  iou: {val_gan_loss[5]:.4f} ] {RESET}')
            print()
        # Summarize performance and calculate mean IoU
        if (epoch + 1) % 1 == 0 :
            summarize_performance(step=i, g_model=g_model,d_model=d_model, dataset=train_dataset, val_dataset=val_dataset, epoch=epoch, n_samples=train_img_num, val_n_samples=val_img_num)
            
        # Append losses and accuracies for this epoch
        d_losses_epoch.append(np.nanmean(d_losses))
        g_losses_epoch.append(np.nanmean(g_losses))
        l1_losses_epoch.append(np.nanmean(l1_losses))
        d_accuracies_epoch.append(np.nanmean(d_accuracies))
        g_accuracies_epoch.append(np.nanmean(g_accuracies))
        
        mean_iou_epoch.append(np.nanmean(mean_iou))

        d_real_loss_epoch.append(np.nanmean(d_real_loss))
        d_real_acc_epoch.append(np.nanmean(d_real_acc))

        d_fake_loss_epoch.append(np.nanmean(d_fake_loss))
        d_fake_acc_epoch.append(np.nanmean(d_fake_acc))

        d_avg_acc_epoch.append(np.nanmean(d_avg_acc))
        d_avg_loss_epoch.append(np.nanmean(d_avg_loss))

        # Append val losses and accuracies for this epoch
        val_d_losses_epoch.append(np.nanmean(val_d_losses))
        val_g_losses_epoch.append(np.nanmean(val_g_losses))
        val_l1_losses_epoch.append(np.nanmean(val_l1_losses))
        val_d_accuracies_epoch.append(np.nanmean(val_d_accuracies))
        val_g_accuracies_epoch.append(np.nanmean(val_g_accuracies))

        val_mean_iou_epoch.append(np.nanmean(val_mean_iou))


        d_val_loss_real_epoch.append(np.nanmean(d_val_loss_real))
        d_val_acc_real_epoch.append(np.nanmean(d_val_acc_real))

        d_val_loss_fake_epoch.append(np.nanmean(d_val_loss_fake))
        d_val_acc_fake_epoch.append(np.nanmean(d_val_acc_fake))

        d_val_avg_acc_epoch.append(np.nanmean(d_val_avg_acc))
        d_val_avg_loss_epoch.append(np.nanmean(d_val_avg_loss))


        # Create a new DataFrame for this epoch
        epoch_data_gan = pd.DataFrame([{
            'Epoch': epoch + 1,

            'D_Loss': d_losses_epoch[epoch],
            'D_Accuracy': d_accuracies_epoch[epoch],
            'L1_Loss': l1_losses_epoch[epoch],
            'G_Loss': g_losses_epoch[epoch],
            'G_Accuracy': g_accuracies_epoch[epoch],

            'Val_D_Loss': val_d_losses_epoch[epoch],
            'Val_D_Accuracy': val_d_accuracies_epoch[epoch],
            'Val_L1_Loss': val_l1_losses_epoch[epoch],
            'Val_G_Loss': val_g_losses_epoch[epoch],
            'Val_G_Accuracy': val_g_accuracies_epoch[epoch],

            'Mean_IoU': mean_iou_epoch[epoch],
            'Val_Mean_IoU': val_mean_iou_epoch[epoch]
        }])

        epoch_data_disc = pd.DataFrame([{
             'Epoch': epoch+1,

             'D_loss_Real': d_real_loss_epoch[epoch],
             'D_accuracy_Real': d_real_acc_epoch[epoch],

             'D_loss_Fake': d_fake_loss_epoch[epoch],
             'D_accuracy_Fake': d_fake_acc_epoch[epoch],

             'D_avg_Loss': d_avg_loss_epoch[epoch],
             'D_avg_Accuracy': d_avg_acc_epoch[epoch],

             'val_D_loss_Real': d_val_loss_real_epoch[epoch],
             'val_D_accuracy_Real': d_val_acc_real_epoch[epoch],

             'val_D_loss_Fake': d_val_loss_fake_epoch[epoch],
             'val_D_accuracy_Fake': d_val_acc_fake_epoch[epoch],

             'val_D_avg_Loss': d_val_avg_loss_epoch[epoch],
             'val_D_avg_Accuracy': d_val_avg_acc_epoch[epoch]
        }])



        # Append the new data to the existing DataFrame
        epoch_summary_gan = pd.concat([epoch_summary_gan, epoch_data_gan], ignore_index=True)
        epoch_summary_disc = pd.concat([epoch_summary_disc, epoch_data_disc], ignore_index=True)


        # Print epoch summary
        print(f'{YELLOW}\nEpoch {epoch + 1}/{n_epochs} Summary:{RESET}')
        print(f'{BLUE}GAN-> d[ loss: {d_losses_epoch[epoch]:.3f}  accuracy: {d_accuracies_epoch[epoch]:.2%} ]   L1[ loss: {l1_losses_epoch[epoch]:.3f} ]  g[ loss: {g_losses_epoch[epoch]:.3f}  accuracy: {g_accuracies_epoch[epoch]:.2%} ] {RESET}')
        print(f'{BLUE}Discriminator-> d[ loss_real: {d_real_loss_epoch[epoch]:.3f}  loss_fake: {d_fake_loss_epoch[epoch]:.3f} ]   d[ acc_real: {d_real_acc_epoch[epoch] * 100:.2f}%  acc_fake: {d_fake_acc_epoch[epoch] * 100:.2f}% ]   avg[ acc: {d_avg_acc_epoch[epoch] * 100:.2f}%  loss: {d_avg_loss_epoch[epoch]:.3f} ] {RESET}')
        print()
        print(f'{CYAN}VAL GAN-> d[loss: {val_d_losses_epoch[epoch]:.3f}  accuracy: {val_d_accuracies_epoch[epoch]:.2%}]  L1[loss: {val_l1_losses_epoch[epoch]:.3f}]  g[loss: {val_g_losses_epoch[epoch]:.3f}  accuracy: {val_g_accuracies_epoch[epoch]:.2%}] {RESET}')
        print(f'{CYAN}VAL Discriminator-> d[loss_real: {d_val_loss_real_epoch[epoch]:.3f}  loss_fake: {d_val_loss_fake_epoch[epoch]:.3f}]  d[acc_real: {d_val_acc_real_epoch[epoch] * 100:.2f}%  acc_fake: {d_val_acc_fake_epoch[epoch] * 100:.2f}%]  avg[ acc: {d_val_avg_acc_epoch[epoch] * 100:.2f}%  loss: {d_val_avg_loss_epoch[epoch]:.3f} ] {RESET}')
        
        print(f'{YELLOW}Epoch {epoch + 1} - {BLUE}IoU: {mean_iou_epoch[epoch]:.4f}  {CYAN}Val_IoU: {val_mean_iou_epoch[epoch]:.4f}')


        # Save the DataFrame to a CSV file
        epoch_summary_gan.to_csv(f"{csv_dir}/{csv_filename}_gan.csv", index=False)
        epoch_summary_disc.to_csv(f"{csv_dir}/{csv_filename}_disc.csv", index=False)


        # Save the DataFrame to a TXT file in SQL-like table format
        save_to_txt(epoch_summary_gan, f"{txt_dir}/{txt_filename}_gan.txt")
        save_to_txt(epoch_summary_disc, f"{txt_dir}/{txt_filename}_disc.txt")


    # Plot train vs val
    plot_train_vs_val(train=g_accuracies_epoch, val=val_g_accuracies_epoch, title='Generator Train vs Val Accuracy', filename="g_acc_train_vs_val.png", directory= f'/content/drive/MyDrive/UnetGan/GAN4Attention7/plots/train_vs_val')
    plot_train_vs_val(train=d_accuracies_epoch, val=val_d_accuracies_epoch, title='Discriminator Train vs Val Accuracy', filename="d_acc_train_vs_val.png", directory=f'/content/drive/MyDrive/UnetGan/GAN4Attention7/plots/train_vs_val')

    plot_train_vs_val(train=l1_losses_epoch, val=val_l1_losses_epoch, title='L1(MAE) Train vs Val Loss', filename="l1_acc_train_vs_val.png", directory= '/content/drive/MyDrive/UnetGan/GAN4Attention7/plots/train_vs_val')
    plot_train_vs_val(train=mean_iou_epoch, val=val_mean_iou_epoch, title=' Train vs Val IoU', filename="iou_train_vs_val.png", directory= '/content/drive/MyDrive/UnetGan/GAN4Attention7/plots/train_vs_val')

    plot_train_vs_val(train=d_avg_acc_epoch, val=d_val_avg_acc_epoch, title= "Discriminator Standalone Train vs Val Accuracy", filename="avg_d_standalone_acc_train_vs_val.png", directory= f'/content/drive/MyDrive/UnetGan/GAN4Attention7/plots/train_vs_val')
    plot_train_vs_val(train=d_avg_loss_epoch, val=d_val_avg_loss_epoch, title= "Discriminator Standalone Train vs Val Loss", filename="avg_d_standalone_loss_train_vs_val.png", directory= f'/content/drive/MyDrive/UnetGan/GAN4Attention7/plots/train_vs_val')

   

    print(f'{BLUE}\nModel Params TRAIN: d[loss: {max(d_losses_epoch):.3f}, accuracy: {max(d_accuracies_epoch):.2%}], L1[loss: {max(l1_losses_epoch):.3f}], g[loss: {max(g_losses_epoch):.3f}, accuracy: {max(g_accuracies_epoch):.2%}] {RESET}')
    print(f'{CYAN}\nModel Params VAL: d[loss: {max(val_d_losses_epoch):.3f}, accuracy: {max(val_d_accuracies_epoch):.2%}], L1[loss: {max(val_l1_losses_epoch):.3f}], g[loss: {max(val_g_losses_epoch):.3f}, accuracy: {max(val_g_accuracies_epoch):.2%}] {RESET}')

    print(f"{YELLOW}Training completed!{RESET}")
    tf.keras.backend.clear_session()
    gc.collect()

