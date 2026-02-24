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
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
import numpy as np
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from scipy.linalg import sqrtm
import cv2
import pandas as pd
from numpy import zeros
from numpy import ones
import numpy as np
from numpy.random import randint
from keras.optimizers import Adam
from keras.optimizers import AdamW
from keras.initializers import RandomNormal
from keras.models import Model
from keras.layers import Input
from keras.layers import Conv2D
from keras.layers import Conv2DTranspose
from keras.layers import LeakyReLU
from keras.layers import Activation
from keras.layers import Concatenate
from keras.layers import Add
from keras.layers import Multiply
from keras.layers import Dropout
from keras.layers import BatchNormalization
from keras.layers import MaxPooling2D
from keras.layers import UpSampling2D
from keras.layers import Dense
from keras.layers import Lambda
from keras.layers import Dense, Reshape, Permute, Multiply, Lambda
import keras.backend as K
from matplotlib import pyplot as plt
# from tensorflow_addons.layers import InstanceNormalization
# from tensorflow.keras.utils import plot_model
import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
warnings.filterwarnings("ignore", category=UserWarning, message="`lr` is deprecated in `keras` optimizer")
from skimage.metrics import structural_similarity as ssim
import numpy as np
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from scipy.linalg import sqrtm
# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ['KERAS_BACKEND'] = 'tensorflow' 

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

# def define_discriminator(image_shape):
    
# 	# weight initialization
# 	init = RandomNormal(stddev=0.02) #As described in the original paper
# 	print("load/compile Dicsriminator")
# 	# source image input
# 	in_src_image = Input(shape=image_shape)  #Image we want to convert to another image
# 	# target image input
# 	in_target_image = Input(shape=image_shape)  #Image we want to generate after training. 
    
# 	# concatenate images, channel-wise
# 	merged = Concatenate()([in_src_image, in_target_image])
    
# 	# C64: 4x4 kernel Stride 2x2
# 	d = Conv2D(64, (3,3), strides=(2,2), padding='same', kernel_initializer=init)(merged)
# 	d = LeakyReLU(alpha=0.2)(d)
# 	# C128: 4x4 kernel Stride 2x2
# 	d = Conv2D(128, (3,3), strides=(2,2), padding='same', kernel_initializer=init)(d)
# 	d = BatchNormalization()(d)
# 	d = BatchNormalization()(d)
# 	d = LeakyReLU(alpha=0.2)(d)
# 	# C256: 4x4 kernel Stride 2x2
# 	d = Conv2D(256, (3,3), strides=(2,2), padding='same', kernel_initializer=init)(d)
# 	d = BatchNormalization()(d)
# 	d = LeakyReLU(alpha=0.2)(d)
# 	# C512: 4x4 kernel Stride 2x2 
#     # Not in the original paper. Comment this block if you want.
# 	d = Conv2D(512, (3,3), strides=(2,2), padding='same', kernel_initializer=init)(d)
# 	d = BatchNormalization()(d)
# 	d = LeakyReLU(alpha=0.2)(d)
# 	# second last output layer : 4x4 kernel but Stride 1x1
# 	d = Conv2D(512, (3,3), padding='same', kernel_initializer=init)(d)
# 	d = BatchNormalization()(d)
# 	d = LeakyReLU(alpha=0.2)(d)
# 	# patch output
# 	d = Conv2D(1, (3,3), padding='same', kernel_initializer=init)(d)
# 	patch_out = Activation('sigmoid')(d)
# 	# define model
# 	model = Model([in_src_image, in_target_image], patch_out)
# 	# compile model
#     #The model is trained with a batch size of one image and Adam opt. 
#     #with a small learning rate and 0.5 beta. 
#     #The loss for the discriminator is weighted by 50% for each model update.
    
# 	opt = Adam(lr=0.0002, beta_1=0.5)
# 	model.compile(loss='binary_crossentropy', optimizer=opt, loss_weights=[0.5], metrics=['accuracy'])
# 	return model

# disc_model = define_discriminator((256,256,3))
# plot_model(disc_model, to_file='disc_model.png', show_shapes=True)


# Define a discriminator block
def discriminator_block(layer_input, filters, kernel_size=(4, 4), strides=(2, 2), init=RandomNormal(stddev=0.02)):
    """Discriminator block with Conv2D, BatchNormalization, and LeakyReLU."""
    d = Conv2D(filters, kernel_size, strides=strides, padding='same', kernel_initializer=init)(layer_input)
    d = Dropout(0.2)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)
    return d

# Define the discriminator model
def define_discriminator(image_shape):
    print(f"{YELLOW}load/compile DISCRIMINATOR {image_shape}{RESET}")
    # weight initialization
    init = RandomNormal(stddev=0.02) # As described in the original paper
    
    # source image input
    in_src_image = Input(shape=image_shape)  # Image we want to convert to another image
    
    # target image input
    in_target_image = Input(shape=image_shape)  # Image we want to generate after training
    
    # concatenate images, channel-wise
    merged = Concatenate()([in_src_image, in_target_image])
    
    # C64: 4x4 kernel Stride 2x2
    d = discriminator_block(merged, 64, strides=(2, 2), init=init)
    
    # C128: 4x4 kernel Stride 2x2
    d = discriminator_block(d, 128, strides=(2, 2), init=init)
    
    # C256: 4x4 kernel Stride 2x2
    d = discriminator_block(d, 256, strides=(2, 2), init=init)
    
    # C512: 4x4 kernel Stride 2x2 (Optional)
    d = discriminator_block(d, 512, strides=(2, 2), init=init)

    # d = discriminator_block(d, 512, strides=(2, 2), init=init)

    # d = discriminator_block(d, 512, strides=(2, 2), init=init)

    # d = discriminator_block(d, 512, strides=(2, 2), init=init)

    # d = discriminator_block(d, 512, strides=(2, 2), init=init)

    
    # Second last output layer: 4x4 kernel but Stride 1x1
    d = Conv2D(512, (4, 4), padding='same', kernel_initializer=init)(d)
    d = BatchNormalization()(d)
    d = LeakyReLU(alpha=0.2)(d)
    
    # Patch output
    d = Conv2D(1, (4, 4), padding='same', kernel_initializer=init)(d)
    patch_out = Activation('sigmoid')(d)
    
    # Define model
    model = Model([in_src_image, in_target_image], patch_out)
    
    # Compile model
    opt = Adam(lr=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
    
    return model


##############################
#Now define the generator - in our case we will define a U-net
# define an encoder block to be used in generator
def define_encoder_block(layer_in, n_filters, batchnorm=True):
	# weight initialization
	init = RandomNormal(stddev=0.02)
	# add downsampling layer
	g = Conv2D(n_filters, kernel_size=(4,4), strides=(2,2), padding='same', kernel_initializer=init)(layer_in)
	# conditionally add batch normalization
	if batchnorm:
		g = BatchNormalization()(g, training=True)
	# leaky relu activation
	g = LeakyReLU(alpha=0.2)(g)
	return g


def define_decoder_block(layer_in, skip_in, n_filters, dropout=True):
    # Weight initialization with a normal distribution
    init = RandomNormal(stddev=0.02)
    
    # Add upsampling layer with Conv2DTranspose
    g = Conv2DTranspose(n_filters, kernel_size=(4,4), strides=(2,2), padding='same', kernel_initializer=init)(layer_in)
    
    # Add batch normalization
    g = BatchNormalization()(g, training=True)
    
    # Conditionally add dropout
    if dropout:
        g = Dropout(0.2)(g, training=True)
    
    # Attention block
    attention = attention_block(g, skip_in, n_filters, bn=True)
    
    # Merge with skip connection
    merged = Concatenate()([attention, g])
    
    # Apply ReLU activation
    g = Activation('relu')(merged)
    
    return g


def attention_block(skip_in, layer_in, n_filters, bn=False):
    # Convolution on skip_in
    g = Conv2D(n_filters, kernel_size=(1,1), strides=(1,1), padding='same')(skip_in)
    if bn:
        g = BatchNormalization()(g)
    
    # Convolution on layer_in
    x = Conv2D(n_filters, kernel_size=(1,1), strides=(1,1), padding='same')(layer_in)
    if bn:
        x = BatchNormalization()(x)
    
    # Adding g and x, followed by ReLU activation
    psi = Add()([g, x])
    psi = Activation('relu')(psi)
    
    # Second convolution and sigmoid activation
    psi = Conv2D(n_filters, kernel_size=(1,1), strides=(1,1), padding='same')(psi)
    if bn:
        psi = BatchNormalization()(psi)
    psi = Activation('sigmoid')(psi)
    
    # Element-wise multiplication of layer_in and psi
    return Multiply()([layer_in, psi])


# define the standalone generator model - U-net
def define_generator(image_shape=(256,256,3)):
	# weight initialization
	print(f"{YELLOW}load/compile GENERATOR {image_shape}{RESET}")
	init = RandomNormal(stddev=0.02)
	# image input
	in_image = Input(shape=image_shape)
	# encoder model: C64-C128-C256-C512-C512-C512-C512-C512
	e1 = define_encoder_block(in_image, 64, batchnorm=False)
	e2 = define_encoder_block(e1, 128)
	e3 = define_encoder_block(e2, 256)
	e4 = define_encoder_block(e3, 512)
	e5 = define_encoder_block(e4, 512)
	e6 = define_encoder_block(e5, 512)
	e7 = define_encoder_block(e6, 512)
	# bottleneck, no batch norm and relu
	b = Conv2D(512, (4,4), strides=(2,2), padding='same', kernel_initializer=init)(e7)
	b = Activation('relu')(b)
	# decoder model: CD512-CD512-CD512-C512-C256-C128-C64
	d1 = define_decoder_block(b, e7, 512)
	d2 = define_decoder_block(d1, e6, 512)
	d3 = define_decoder_block(d2, e5, 512)
	d4 = define_decoder_block(d3, e4, 512, dropout=True)
	d5 = define_decoder_block(d4, e3, 256, dropout=False)
	d6 = define_decoder_block(d5, e2, 128, dropout=True)
	d7 = define_decoder_block(d6, e1, 64, dropout=False)
	# output
	g = Conv2DTranspose(image_shape[2], (4,4), strides=(2,2), padding='same', kernel_initializer=init)(d7) #Modified 
	out_image = Activation('tanh')(g)  #Generates images in the range -1 to 1. So change inputs also to -1 to 1
	# define model
	model = Model(in_image, out_image)
	return model


# gen_model = define_generator((256,256,3))
# plot_model(gen_model, to_file='gen_model.png', show_shapes=True)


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
	model = Model(in_src, [dis_out, gen_out])
	# compile model
	opt = Adam(lr=0.0002, beta_1=0.5)
    #Total loss is the weighted sum of adversarial loss (BCE) and L1 loss (MAE)
    #Authors suggested weighting BCE vs L1 as 1:100.
	model.compile(loss=['binary_crossentropy', 'mae'], 
               optimizer=opt, loss_weights=[1,100], metrics=['accuracy'])
	return model

# select a batch of random samples, returns images and target
def generate_real_samples(dataset, n_samples, patch_shape):
	# unpack dataset
	trainA, trainB = dataset
	# choose random instances
	ix = randint(0, trainA.shape[0], n_samples)
	# retrieve selected images
	X1, X2 = trainA[ix], trainB[ix]
	# generate 'real' class labels (1)
	y = ones((n_samples, patch_shape, patch_shape, 1))
	return [X1, X2], y

# generate a batch of images, returns images and targets
def generate_fake_samples(g_model, samples, patch_shape):
	# generate fake instance
	X = g_model.predict(samples)
	# create 'fake' class labels (0)
	y = zeros((len(X), patch_shape, patch_shape, 1))
	return X, y

# generate samples and save as a plot and save the model
#GAN models do not converge, we just want to find a good balance between
#the generator and the discriminator. Therefore, it makes sense to periodically
#save the generator model and check how good the generated image looks. 
# Global list to store mean IoU values
mean_iou_values = []
val_iou_values = []  # Global list to store validation IoU


def calculate_iou(mask1, mask2):
    """Calculate Intersection over Union (IoU)."""
    mask1 = (mask1 > 0.5).astype(np.int32)
    mask2 = (mask2 > 0.5).astype(np.int32)
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    iou = intersection / union if union != 0 else 0
    return iou

def calculate_dice_coefficient(mask1, mask2):
    """Calculate Dice Coefficient."""
    mask1 = (mask1 > 0.5).astype(np.int32)
    mask2 = (mask2 > 0.5).astype(np.int32)
    intersection = np.logical_and(mask1, mask2).sum()
    dice = 2. * intersection / (mask1.sum() + mask2.sum()) if (mask1.sum() + mask2.sum()) != 0 else 0
    return dice

def calculate_pixel_accuracy(mask1, mask2):
    """Calculate Pixel Accuracy."""
    mask1 = (mask1 > 0.5).astype(np.int32)
    mask2 = (mask2 > 0.5).astype(np.int32)
    correct_pixels = np.sum(mask1 == mask2)
    total_pixels = np.prod(mask1.shape)
    accuracy = correct_pixels / total_pixels
    return accuracy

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



def summarize_performance(step, g_model,d_model, dataset, val_dataset, epoch, n_samples=0, val_n_samples= 0):
    global mean_iou_values, val_iou_values
    # print(f"{GREEN}from Summarize Performance calculating IoU on train images : {n_samples} val_images : {val_n_samples}{RESET}")
    os.makedirs("checkpoints/plots/train/", exist_ok=True)
    os.makedirs("checkpoints/plots/val/", exist_ok=True)

    [X_realA, X_realB], _ = generate_real_samples(dataset, n_samples, 1)
    X_fakeB, _ = generate_fake_samples(g_model, X_realA, 1)
    
    [X_realA_val, X_realB_val], _ = generate_real_samples(val_dataset, val_n_samples, 1)
    X_fakeB_val, _ = generate_fake_samples(g_model, X_realA_val, 1)

    X_realA = (X_realA + 1) / 2.0
    X_realB = (X_realB + 1) / 2.0
    X_fakeB = (X_fakeB + 1) / 2.0
    
    X_realA_val = (X_realA_val + 1) / 2.0
    X_realB_val = (X_realB_val + 1) / 2.0
    X_fakeB_val = (X_fakeB_val + 1) / 2.0

    plt.ioff()
    plt.figure(figsize=(600, 12))

    for i in range(n_samples):
        plt.subplot(3, n_samples, 1 + i)
        plt.axis('off')
        plt.imshow(X_realA[i])
        if i == 0:
            plt.title('Real Source Images')

    for i in range(n_samples):
        plt.subplot(3, n_samples, 1 + n_samples + i)
        plt.axis('off')
        plt.imshow(X_fakeB[i])
        if i == 0:
            plt.title('Generated Target Images')
    iou_sum = 0
    for i in range(n_samples):
        plt.subplot(3, n_samples, 1 + n_samples*2 + i)
        plt.axis('off')
        plt.imshow(X_realB[i])
        if i == 0:
            plt.title('Real Target Images')

        iou = calculate_iou(X_realB[i], X_fakeB[i])
        iou_sum += iou
        plt.text(0.5, -0.1, f'IoU: {iou:.4f}', ha='center', va='center', transform=plt.gca().transAxes, fontsize=16, color='blue')
    
    mean_iou = iou_sum / n_samples
    mean_iou_values.append(mean_iou)

    # filename1 = 'checkpoints/plots/train/plot_%06d.png' % (epoch+1)
    # plt.savefig(filename1, bbox_inches='tight')
    plt.close()



    plt.ioff()
    plt.figure(figsize=(84, 12))

    for i in range(val_n_samples):
        plt.subplot(3, val_n_samples, 1 + i)
        plt.axis('off')
        plt.imshow(X_realA_val[i])
        if i == 0:
            plt.title('Val Real Source Images')

    for i in range(val_n_samples):
        plt.subplot(3, val_n_samples, 1 + val_n_samples + i)
        plt.axis('off')
        plt.imshow(X_fakeB_val[i])
        if i == 0:
            plt.title('Val Generated Target Images')
    val_iou_sum = 0
    for i in range(val_n_samples):
        plt.subplot(3, val_n_samples, 1 + val_n_samples*2 + i)
        plt.axis('off')
        plt.imshow(X_realB_val[i])
        if i == 0:
            plt.title('Val Real Target Images')

        val_iou = calculate_iou(X_realB_val[i], X_fakeB_val[i])
        val_iou_sum += val_iou
        plt.text(0.5, -0.1, f'IoU: {iou:.4f}', ha='center', va='center', transform=plt.gca().transAxes, fontsize=16, color='red')
    mean_val_iou = val_iou_sum / val_n_samples
    val_iou_values.append(mean_val_iou)

    filename3 = 'checkpoints/plots/val/plot_%06d.png' % (epoch+1)
    plt.savefig(filename3, bbox_inches='tight')
    plt.close()
        
    print(f'{GREEN}Epoch: {epoch+1}, Step: {step+1} - Mean IoU: {mean_iou:.4f}, Val IoU: {mean_val_iou:.4f}{RESET}')

    print('Saving At: epoch: %d, step: %d' % (epoch+1, step+1))
    os.makedirs("checkpoints/model", exist_ok=True)
    if (epoch + 1) % 5 == 0:
        # filename1 = 'checkpoints/plots/plot_%06d.png' % (epoch+1)
        # plt.savefig(filename1, bbox_inches='tight')
        # plt.close()

        filename2 = 'checkpoints/model/generator/model_%06d.h5' % (epoch+1)
        filename4 = 'checkpoints/model/discriminator/model_%06d.h5' % (epoch+1)
        g_model.save(filename2)
        d_model.save(filename4)
        print(f'>Saved: GENERATOR  %s and DISCRIMINATOR %s' % (filename2, filename4))

    plt.close('all')
    plt.ion()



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

# def train(d_model, g_model, gan_model, dataset, n_epochs=100, n_batch=1):
#     global mean_iou_values

#     # Determine the output square shape of the discriminator
#     n_patch = d_model.output_shape[1]
#     # Unpack dataset
#     trainA, trainB = dataset
#     # Calculate the number of batches per training epoch
#     bat_per_epo = int(len(trainA) / n_batch)

#     d_losses_epoch, g_losses_epoch, l1_losses_epoch = [], [], []

#     d_accuracies_epoch, g_accuracies_epoch = [], []

#     d_fake_loss_epoch, d_real_loss_epoch, d_fake_acc_epoch, d_real_acc_epoch = [], [], [], []

#     # Manually enumerate epochs
#     for epoch in range(n_epochs):
#         # Print current epoch
#         print(f'\nEpoch {epoch + 1}/{n_epochs}:')

#         d_fake_loss, d_real_loss, d_fake_acc, d_real_acc = [], [], [], []

#         d_losses, g_losses, l1_losses = [], [], []

#         d_accuracies = []
#         g_accuracies = []

#         # Manually enumerate batches
#         for i in range(bat_per_epo - 1):
#             # Select a batch of real samples
#             [X_realA, X_realB], y_real = generate_real_samples(dataset, n_batch, n_patch)
#             # Generate a batch of fake samples
#             X_fakeB, y_fake = generate_fake_samples(g_model, X_realA, n_patch)
#             # Update discriminator for real samples
#             d_loss1 = d_model.train_on_batch([X_realA, X_realB], y_real)
#             print()
#             print("trained Discriminator on real pairs")
#             print()
#             # Update discriminator for generated samples
#             d_loss2 = d_model.train_on_batch([X_realA, X_fakeB], y_fake)
#             print("trained Discriminator on fake pairs")
#             print()
#             print(f"Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[real loss: {d_loss1[0]:.3f} real accuracy: {d_loss1[1]*100:.2f}% ], d[fake loss: {d_loss2[0]:.3f} fake accuracy: {d_loss2[1]*100:.2f}% ]")
#             print()
#             # Update the generator
#             hybrid_model = gan_model.train_on_batch(X_realA, [y_real, X_realB])
#             print()
#             print("trained Generator in GAN")
#             print()
#             metric_names = gan_model.metrics_names
#             # print(hybrid_model, metric_names)
#             # Compute generator accuracy
#             # Append parameters for plotting
#             l1_losses.append(hybrid_model[0])

#             d_losses.append(hybrid_model[1])

#             g_losses.append(hybrid_model[2])

#             d_accuracies.append(hybrid_model[3])

#             g_accuracies.append(hybrid_model[4])

#             d_real_loss.append(d_loss1[0])
#             d_real_acc.append(d_loss1[1])

#             d_fake_loss.append(d_loss2[0])
#             d_fake_acc.append(d_loss2[1])

#             # Print current status
#             print(f'Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[loss: {hybrid_model[1]:.3f}, accuracy: {hybrid_model[3] * 100:.2f}% ] L1[loss: {hybrid_model[0]:.3f}] g[loss: {hybrid_model[2]:.3f}, accuracy: {hybrid_model[4] * 100:.2f}% ]')
#             print()
#             # Summarize performance and calculate mean IoU
#             if (epoch + 1) % 1 == 0 and (i + 1) == (bat_per_epo -1):
#                 summarize_performance(step=i, g_model=g_model, dataset=dataset, epoch=epoch)

#         # Append losses and accuracies for this epoch
#         d_losses_epoch.append(sum(d_losses) / len(d_losses))
#         g_losses_epoch.append(sum(g_losses) / len(g_losses))
#         l1_losses_epoch.append(sum(l1_losses) / len(l1_losses))
#         d_accuracies_epoch.append(sum(d_accuracies) / len(d_accuracies))
#         g_accuracies_epoch.append(sum(g_accuracies) / len(g_accuracies))

#         d_real_loss_epoch.append(sum(d_real_loss)/ len(d_real_loss))
#         d_real_acc_epoch.append(sum(d_real_acc)/ len(d_real_acc))

#         d_fake_loss_epoch.append(sum(d_fake_loss)/len(d_fake_loss))
#         d_fake_acc_epoch.append(sum(d_fake_acc)/len(d_fake_acc))

#         # Print epoch summary
#         print()
#         print(f'\nEpoch {epoch + 1}/{n_epochs} Summary:')
#         print(f'GAN-> d[loss: {d_losses_epoch[epoch]:.3f}, accuracy: {d_accuracies_epoch[epoch]:.2%}], L1[loss: {l1_losses_epoch[epoch]:.3f}], g[loss: {g_losses_epoch[epoch]:.3f}, accuracy: {g_accuracies_epoch[epoch]:.2%}]')
#         print()
#         print(f'Discriminator-> d[loss_real: {d_real_loss_epoch[epoch]:.3f}, loss_fake: {d_fake_loss_epoch[epoch]:.3f}], d[acc_real: {d_real_acc_epoch[epoch]*100:.2f}%, acc_fake: {d_fake_acc_epoch[epoch]*100:.2f}%]')
#         # Print mean IoU
#         if len(mean_iou_values) > epoch:
#             print(f'Epoch {epoch + 1} - Mean IoU: {mean_iou_values[epoch]:.4f}')
#             print()
#     # Plot the parameters
#     plot_loss_epoch(d_losses_epoch, 'Discriminator Loss vs Epoch', filename='d_loss_plot.png', directory='plots')
#     plot_loss_epoch(l1_losses_epoch, 'L1 Loss vs Epoch', filename='l1_loss_plot.png', directory='plots')
#     plot_loss_epoch(g_losses_epoch, 'G Loss vs Epoch', filename='g_loss_plot.png', directory='plots')
#     plot_accuracy_epoch(d_accuracies_epoch, 'Discriminator Accuracy vs Epoch', filename='d_acc_plot.png', directory='plots')
#     plot_accuracy_epoch(g_accuracies_epoch, 'Generator Accuracy vs Epoch', filename='g_acc_plot.png', directory='plots')

#     #Plot Discriminator Standalone Graphs
#     plot_accuracy_epoch(d_real_acc_epoch, "Disciminator Accuracy vs Epoch (Real)", filename='d_real_acc.png', directory='plots/real')
#     plot_accuracy_epoch(d_fake_acc_epoch, "Disciminator Accuracy vs Epoch (Fake)", filename='d_fake_acc.png', directory='plots/fake')
    
#     plot_loss_epoch(d_real_loss_epoch, "Discriminator Loss vs Epoch (Real)", filename= 'd_real_loss.png', directory='plots/real')
#     plot_loss_epoch(d_fake_loss_epoch, "Discriminator Loss vs Epoch (Fake)", filename= 'd_fake_loss.png', directory='plots/fake')

#     #Plot Combined GAN Graphs
#     plot_accuracy_vs_loss(accuracies= d_accuracies_epoch, losses = d_losses_epoch, title="Discriminator Accuracy and Loss vs Epochs", filename="d_acc_loss_epoch.png", directory= 'plots/combined')
#     plot_accuracy_vs_loss(accuracies= g_accuracies_epoch, losses = g_losses_epoch, title="Generator Accuracy and Loss vs Epochs", filename="g_acc_loss_epoch.png", directory= 'plots/combined')

#     # Plot Discriminator Standalone Combined Graphs
#     plot_accuracy_vs_loss(accuracies= d_real_acc_epoch, losses = d_real_loss_epoch, title="Discriminator Accuracy and Loss vs Epochs(Real)", filename="real_d_acc_loss_epoch.png", directory= 'plots/combined')
#     plot_accuracy_vs_loss(accuracies= d_fake_acc_epoch, losses = d_fake_loss_epoch, title="Discriminator Accuracy and Loss vs Epochs(Fake)", filename="fake_d_acc_loss_epoch.png", directory= 'plots/combined')

#     # Plot mean IoU values
#     plot_mean_iou(mean_iou_values, filename='mean_iou_plot.png', directory='plots')
#     for i in range (0, len(mean_iou_values)):
#          print(f"epoch: {(i+1)} iou: {mean_iou_values[i]:.4f}")
#     print(f'\nModel Params:  d[loss: {max(d_losses_epoch):.3f}, accuracy: {max(d_accuracies_epoch):.2%}], L1[loss: {max(l1_losses_epoch):.3f}], g[loss: {max(g_losses_epoch):.3f}, accuracy: {max(g_accuracies_epoch):.2%}]')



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
    global mean_iou_values, val_iou_values
    txt_dir = f"dataframe/{current_datetime}/text"
    csv_dir = f"dataframe/{current_datetime}/csv"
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

    # Manually enumerate epochs
    for epoch in range(n_epochs):
        # Print current epoch
        print(f'{YELLOW}\nEpoch {epoch + 1}/{n_epochs}:{RESET}')

        d_fake_loss, d_real_loss, d_fake_acc, d_real_acc = [], [], [], []
        d_losses, g_losses, l1_losses = [], [], []
        d_accuracies = []
        g_accuracies = []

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
            # Generate a batch of fake samples
            X_fakeB, y_fake = generate_fake_samples(g_model, X_realA, n_patch)
            # Update discriminator for real samples
            print(f"{YELLOW}training DISCRIMINATOR on real samples{RESET}")
            print()
            d_loss1 = d_model.train_on_batch([X_realA, X_realB], y_real)
            # Update discriminator for generated samples
            print(f"{YELLOW}training DISCRIMINATOR on fake samples{RESET}")
            print()
            d_loss2 = d_model.train_on_batch([X_realA, X_fakeB], y_fake)
            d_avg_loss.append( (d_loss1[0] + d_loss2[0]) / 2 )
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

            d_real_loss.append(d_loss1[0])
            d_real_acc.append(d_loss1[1])
            d_fake_loss.append(d_loss2[0])
            d_fake_acc.append(d_loss2[1])

           
            # Print current status
            print()
            print(f"{BLUE}Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[ real loss: {d_loss1[0]:.3f}  real accuracy: {d_loss1[1]*100:.2f}% ]  d[ fake loss: {d_loss2[0]:.3f}  fake accuracy: {d_loss2[1]*100:.2f}% ]   avg[ loss: {((d_loss1[0] + d_loss2[0])/2):.3f}  accuracy: {(((d_loss1[1] + d_loss2[1]) / 2))*100:.2f}% ] {RESET}")
            print()
            print(f'{BLUE}Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[ loss: {hybrid_model[1]:.3f}  accuracy: {hybrid_model[3] * 100:.2f}% ]  L1[ loss: {hybrid_model[0]:.3f} ]   g[ loss: {hybrid_model[2]:.3f}  accuracy: {hybrid_model[4] * 100:.2f}% ] {RESET}')
            print()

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

            d_val_avg_loss.append( (val_d_loss1[0] + val_d_loss2[0]) / 2 )
            d_val_avg_acc.append( (val_d_loss1[1] + val_d_loss2[1]) /2 )
            
            print()
            print(f"{CYAN}Epoch {epoch+1}/{n_epochs} Step {j + 1}/{val_bat_per_epo - 1}: val_d[ real loss: {val_d_loss1[0]:.3f}  real accuracy: {val_d_loss1[1]*100:.2f}% ]  val_d[ fake loss: {val_d_loss2[0]:.3f}  fake accuracy: {val_d_loss2[1]*100:.2f}% ]   val_avg[ loss: {((val_d_loss1[0] + val_d_loss2[0]) / 2):.3f}  accuracy: {((val_d_loss1[1] + val_d_loss2[1]) / 2)*100:.2f}% ] {RESET}")
            print()
            print(f'{CYAN}Epoch {epoch+1}/{n_epochs} Step {j + 1}/{val_bat_per_epo - 1}: val_d[ loss: {val_gan_loss[1]:.3f}  accuracy: {val_gan_loss[3] * 100:.2f}% ]  val_L1[ loss: {val_gan_loss[0]:.3f} ]   val_g[ loss: {val_gan_loss[2]:.3f}  accuracy: {val_gan_loss[4] * 100:.2f}% ] {RESET}')
            print()
        # Summarize performance and calculate mean IoU
        if (epoch + 1) % 1 == 0 and (i + 1) == (bat_per_epo - 1) and (j + 1) == (val_bat_per_epo - 1):
            summarize_performance(step=i, g_model=g_model,d_model=d_model, dataset=train_dataset, val_dataset=val_dataset, epoch=epoch, n_samples=train_img_num, val_n_samples=val_img_num)
            evaluate_discriminator_with_cm(d_model, train_dataset, g_model, bat_per_epo, n_patch, "train", epoch+1)
            evaluate_discriminator_with_cmpx(d_model, train_dataset, g_model, bat_per_epo, n_patch, "train", epoch+1)
            evaluate_discriminator_with_cm(d_model, val_dataset, g_model, val_bat_per_epo, n_patch, "val", epoch+1)
            evaluate_discriminator_with_cmpx(d_model, val_dataset, g_model, val_bat_per_epo, n_patch, "val", epoch+1)
            
        # Append losses and accuracies for this epoch
        d_losses_epoch.append(np.nanmean(d_losses))
        g_losses_epoch.append(np.nanmean(g_losses))
        l1_losses_epoch.append(np.nanmean(l1_losses))
        d_accuracies_epoch.append(np.nanmean(d_accuracies))
        g_accuracies_epoch.append(np.nanmean(g_accuracies))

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

        d_val_loss_real_epoch.append(np.nanmean(d_val_loss_real))
        d_val_acc_real_epoch.append(np.nanmean(d_val_acc_real))

        d_val_loss_fake_epoch.append(np.nanmean(d_val_loss_fake))
        d_val_acc_fake_epoch.append(np.nanmean(d_val_acc_fake))

        d_val_avg_acc_epoch.append(np.nanmean(d_val_avg_acc))
        d_val_avg_loss_epoch.append(np.nanmean(d_val_avg_loss))


        mean_iou = mean_iou_values[epoch] if len(mean_iou_values) > epoch else None
        val_mean_iou = val_iou_values[epoch] if len(val_iou_values) > epoch else None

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

            'Mean_IoU': mean_iou,
            'Val_Mean_IoU': val_mean_iou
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
        if mean_iou is not None:
            print(f'{YELLOW}Epoch {epoch + 1} - {BLUE}IoU: {mean_iou:.4f}  {CYAN}val_IoU: {val_mean_iou:.4f}{RESET}')

    # Save the DataFrame to a CSV file
    epoch_summary_gan.to_csv(f"{csv_dir}/{csv_filename}_gan.csv", index=False)
    epoch_summary_disc.to_csv(f"{csv_dir}/{csv_filename}_disc.csv", index=False)
    # Save the DataFrame to a TXT file in SQL-like table format
    save_to_txt(epoch_summary_gan, f"{txt_dir}/{txt_filename}_gan.txt")
    save_to_txt(epoch_summary_disc, f"{txt_dir}/{txt_filename}_disc.txt")

    # Plotting graphs 
    plot_loss_epoch(d_losses_epoch, 'Discriminator Loss vs Epoch', filename='d_loss_plot.png', directory='plots/train')
    plot_loss_epoch(l1_losses_epoch, 'L1 Loss vs Epoch', filename='l1_loss_plot.png', directory='plots/train')
    plot_loss_epoch(g_losses_epoch, 'Generator Loss vs Epoch', filename='g_loss_plot.png', directory='plots/train')
    plot_accuracy_epoch(d_accuracies_epoch, 'Discriminator Accuracy vs Epoch', filename='d_acc_plot.png', directory='plots/train')
    plot_accuracy_epoch(g_accuracies_epoch, 'Generator Accuracy vs Epoch', filename='g_acc_plot.png', directory='plots/train')

    plot_accuracy_epoch(d_avg_acc_epoch, 'Discriminator Standalone Accuracy vs Epoch (Average)', filename='d_standalone_avg_acc_plot.png', directory='plots/train')
    plot_accuracy_epoch(d_avg_loss_epoch, 'Discriminator Standalone Loss vs Epoch (Average)', filename='d_standalone_avg_loss_plot.png', directory='plots/train')

    plot_mean_iou(mean_iou_values, filename='mean_iou_plot.png', directory='plots/train',label = "IoU", color = 'b', title = 'Iou vs Epochs')

    # Plotting Accuracy and Loss
    plot_accuracy_vs_loss(accuracies=d_accuracies_epoch, losses=d_losses_epoch, title="Discriminator Accuracy and Loss vs Epochs", filename="d_acc_loss_epoch.png", directory='plots/combined')
    plot_accuracy_vs_loss(accuracies=g_accuracies_epoch, losses=g_losses_epoch, title="Generator Accuracy and Loss vs Epochs", filename="g_acc_loss_epoch.png", directory='plots/combined')

    plot_accuracy_vs_loss(accuracies=val_d_accuracies_epoch, losses=val_d_losses_epoch, title="Validation Discriminator Accuracy and Loss vs Epochs", filename="val_d_acc_loss_epoch.png", directory='plots/combined')
    plot_accuracy_vs_loss(accuracies=val_g_accuracies_epoch, losses=val_g_losses_epoch, title="Validation Generator Accuracy and Loss vs Epochs", filename="val_g_acc_loss_epoch.png", directory='plots/combined')

    # Plot Discriminator Standalone Combined Graphs
    plot_accuracy_vs_loss(accuracies= d_real_acc_epoch, losses = d_real_loss_epoch, title="Discriminator Accuracy and Loss vs Epochs (Real)", filename="real_d_acc_loss_epoch.png", directory= 'plots/standalone')
    plot_accuracy_vs_loss(accuracies= d_fake_acc_epoch, losses = d_fake_loss_epoch, title="Discriminator Accuracy and Loss vs Epochs (Fake)", filename="fake_d_acc_loss_epoch.png", directory= 'plots/standalone')
    plot_accuracy_vs_loss(accuracies= d_avg_acc_epoch, losses=d_avg_loss_epoch, title="Discriminator Accuracy and Loss (Average)", filename="avg_d_acc_loss_epoch.png", directory= 'plots/standalone')

    plot_accuracy_vs_loss(accuracies= d_val_acc_real_epoch, losses = d_val_loss_real_epoch, label1="Val Accuracy ", label2= "Val Loss", title="Discriminator Validation Accuracy and Loss vs Epochs (Real)", filename="val_real_d_acc_loss_epoch.png", directory= 'plots/standalone')
    plot_accuracy_vs_loss(accuracies= d_val_acc_fake_epoch, losses = d_val_loss_fake_epoch, title="Discriminator Validation Accuracy and Loss vs Epochs (Fake)", filename="val_fake_d_acc_loss_epoch.png", directory= 'plots/standalone')
    plot_accuracy_vs_loss(accuracies= d_val_avg_acc_epoch, losses = d_val_avg_loss_epoch, title="Discriminator Validation Accuracy and Loss vs Epochs (Average)", filename="avg_fake_d_acc_loss_epoch.png", directory= 'plots/standalone')

    

    # Plot train vs val
    plot_train_vs_val(train=g_accuracies_epoch, val=val_g_accuracies_epoch, title='Generator Train vs Val Accuracy', filename="g_acc_train_vs_val.png", directory= 'plots/train_vs_val')
    plot_train_vs_val(train=d_accuracies_epoch, val=val_d_accuracies_epoch, title='Discriminator Train vs Val Accuracy', filename="d_acc_train_vs_val.png", directory='plots/train_vs_val')

    plot_train_vs_val(train=l1_losses_epoch, val=val_l1_losses_epoch, title='L1(MAE) Train vs Val Loss', filename="l1_acc_train_vs_val.png", directory= 'plots/train_vs_val')
    plot_train_vs_val(train=mean_iou_values, val=val_iou_values, title=' Train vs Val IoU', filename="iou_train_vs_val.png", directory= 'plots/train_vs_val')

    plot_train_vs_val(train=d_avg_acc_epoch, val=d_val_avg_acc_epoch, title= "Discriminator Standalone Train vs Val Accuracy", filename="avg_d_standalone_acc_train_vs_val.png", directory= 'plots/train_vs_val')
    plot_train_vs_val(train=d_avg_loss_epoch, val=d_val_avg_loss_epoch, title= "Discriminator Standalone Train vs Val Loss", filename="avg_d_standalone_loss_train_vs_val.png", directory= 'plots/train_vs_val')

    # Plot Val Params
    plot_loss_epoch(val_d_losses_epoch, 'Validation Discriminator Loss vs Epoch', filename='val_d_loss_plot.png', directory='plots/val')
    plot_loss_epoch(val_l1_losses_epoch, 'Validation L1 Loss vs Epoch', filename='val_l1_loss_plot.png', directory='plots/val')
    plot_loss_epoch(val_g_losses_epoch, 'Validation Generator Loss vs Epoch', filename='val_g_loss_plot.png', directory='plots/train')
    plot_accuracy_epoch(val_d_accuracies_epoch, 'Validation Discriminator Accuracy vs Epoch', filename='val_d_acc_plot.png', directory='plots/val')
    plot_accuracy_epoch(val_g_accuracies_epoch, 'Validation Generator Accuracy vs Epoch', filename='val_g_acc_plot.png', directory='plots/val')

    plot_accuracy_epoch(d_val_avg_acc_epoch, 'Valdidation Discriminator Standalone Accuracy vs Epoch (Average)', filename='val_d_standalone_avg_acc.png', directory='plots/val')
    plot_accuracy_epoch(d_val_avg_loss_epoch, 'Valdidation Discriminator Standalone Loss vs Epoch (Average)', filename='val_d_standalone_avg_loss.png', directory='plots/val')

    plot_mean_iou(val_iou_values, filename='val_iou_plot.png', directory='plots/val',label = "Val IoU", color = 'g', title = 'Validation Iou vs Epochs')

    print(f'{BLUE}\nModel Params TRAIN: d[loss: {max(d_losses_epoch):.3f}, accuracy: {max(d_accuracies_epoch):.2%}], L1[loss: {max(l1_losses_epoch):.3f}], g[loss: {max(g_losses_epoch):.3f}, accuracy: {max(g_accuracies_epoch):.2%}] {RESET}')
    print(f'{CYAN}\nModel Params VAL: d[loss: {max(val_d_losses_epoch):.3f}, accuracy: {max(val_d_accuracies_epoch):.2%}], L1[loss: {max(val_l1_losses_epoch):.3f}], g[loss: {max(val_g_losses_epoch):.3f}, accuracy: {max(val_g_accuracies_epoch):.2%}] {RESET}')

    print(f"{YELLOW}Training completed!{RESET}")




# Import necessary libraries
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def evaluate_discriminator_with_cm(d_model, dataset, g_model, n_samples, patch_shape, label, epoch, csv_file="confusion_matrix.csv", txt_file = "confusion_matrix.txt"):
    # Create directory for confusion matrices if it doesn't exist
    os.makedirs(f'checkpoints/confusion_matrix/{label}', exist_ok=True)

    [real_samples_A, real_samples_B], real_labels = generate_real_samples(dataset, n_samples, patch_shape)
    
    # Generate fake samples
    fake_samples_B, fake_labels = generate_fake_samples(g_model, real_samples_A, patch_shape)
    
    print(f"{RED}TP : {len(real_labels)} TN : {len(fake_labels)}")
    # Get predictions for real and fake samples
    real_preds = d_model.predict([real_samples_A, real_samples_B])
    fake_preds = d_model.predict([real_samples_A, fake_samples_B])
    
    # Convert predictions to binary values
    real_preds_binary = (real_preds > 0.5).astype(int)
    fake_preds_binary = (fake_preds > 0.5).astype(int)
    
    # Aggregate pixel-level predictions to image-level predictions
    real_preds_image_level = np.mean(real_preds_binary, axis=(1, 2, 3)) > 0.5
    fake_preds_image_level = np.mean(fake_preds_binary, axis=(1, 2, 3)) > 0.5
    
    # Create image-level labels
    real_labels_image_level = np.ones(len(real_preds_image_level), dtype=int)
    fake_labels_image_level = np.zeros(len(fake_preds_image_level), dtype=int)
    
    # Combine image-level predictions and true labels
    all_preds_image_level = np.concatenate([real_preds_image_level, fake_preds_image_level])
    all_labels_image_level = np.concatenate([real_labels_image_level, fake_labels_image_level])
    
    # Generate confusion matrix
    cm = confusion_matrix(all_labels_image_level, all_preds_image_level)
    print(f"{GREEN} {label.capitalize()} Confusion Matrix:\n{cm}")
    
    # Convert confusion matrix to DataFrame
    cm_df = pd.DataFrame(cm, index=["Real Negative", "Real Positive"], columns=["Predicted Negative", "Predicted Positive"])
    cm_df['Epoch'] = epoch  # Add epoch number as a column
    
    # Append to the CSV file or create it if it doesn't exist
    os.makedirs(f'dataframe/{current_datetime}/confusion_matrix/{label}/', exist_ok=True)
    csv_path = f'dataframe/{current_datetime}/confusion_matrix/{label}/{csv_file}'
    if not os.path.isfile(csv_path):
        cm_df.to_csv(csv_path, index=False)
        save_to_txt(cm_df, f"dataframe/{current_datetime}/confusion_matrix/{label}/{txt_file}")
    else:
        existing_df = pd.read_csv(csv_path)
        cm_df = pd.concat([existing_df, cm_df], ignore_index=True)
        cm_df.to_csv(csv_path, index=False)
        save_to_txt(cm_df, f"dataframe/{current_datetime}/confusion_matrix/{label}/{txt_file}")

    plot_confusion_matrix_with_annotations(cm, label, epoch)

    return cm

def plot_confusion_matrix_with_annotations(cm, label, epoch, file = "img"):
    plt.figure(figsize=(12, 8))
    
    # Plot the confusion matrix with borders
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 16}, linewidths=1, linecolor='black')
    # Add borders for TP, TN, FP, FN on axes
    plt.text(2.2, 0.5, f'TP: {cm[1, 1]}', color='blue', ha='center', va='center', fontsize=12, weight='bold', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
    plt.text(2.2, 1.5, f'FP: {cm[0, 1]}', color='red', ha='center', va='center', fontsize=12, weight='bold', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
    plt.text(-0.2, 0.5, f'TN: {cm[0, 0]}', color='green', ha='center', va='center', fontsize=12, weight='bold', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
    plt.text(-0.2, 1.5, f'FN: {cm[1, 0]}', color='red', ha='center', va='center', fontsize=12, weight='bold', bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix for Discriminator {label.capitalize()} {epoch}')
    
    filename = f'checkpoints/confusion_matrix/{label}/plot_{file}_%06d.png' % (epoch)
    plt.savefig(filename)
    plt.close() 

def evaluate_discriminator_with_cmpx(d_model, dataset, g_model, n_samples, patch_shape, label, epoch):
    csv_file="confusion_matrix_px.csv" 
    txt_file = "confusion_matrix_px.txt"
    # Generate real samples
    [real_samples_A, real_samples_B], real_labels = generate_real_samples(dataset, n_samples, patch_shape)
    
    # Generate fake samples
    fake_samples_B, fake_labels = generate_fake_samples(g_model, real_samples_A, patch_shape)
    
    # Get predictions for real and fake samples
    real_preds = d_model.predict([real_samples_A, real_samples_B])
    fake_preds = d_model.predict([real_samples_A, fake_samples_B])
    
    # Convert predictions to binary values
    real_preds = (real_preds > 0.5).astype(int)
    fake_preds = (fake_preds > 0.5).astype(int)
    
    # Combine predictions and true labels
    all_preds = np.vstack([real_preds, fake_preds])
    all_labels = np.vstack([real_labels, fake_labels])
    
    # Generate confusion matrix
    cmpx = confusion_matrix(all_labels.flatten(), all_preds.flatten())
    
    
    # Convert confusion matrix to DataFrame
    cm_df = pd.DataFrame(cmpx, index=["Real Negative", "Real Positive"], columns=["Predicted Negative", "Predicted Positive"])
    cm_df['Epoch'] = epoch  # Add epoch number as a column
    
    # Append to the CSV file or create it if it doesn't exist
    os.makedirs(f'dataframe/{current_datetime}/confusion_matrix/{label}/', exist_ok=True)
    csv_path = f'dataframe/{current_datetime}/confusion_matrix/{label}/{csv_file}'
    if not os.path.isfile(csv_path):
        cm_df.to_csv(csv_path, index=False)
        save_to_txt(cm_df, f"dataframe/{current_datetime}/confusion_matrix/{label}/{txt_file}")
    else:
        existing_df = pd.read_csv(csv_path)
        cm_df = pd.concat([existing_df, cm_df], ignore_index=True)
        cm_df.to_csv(csv_path, index=False)
        save_to_txt(cm_df, f"dataframe/{current_datetime}/confusion_matrix/{label}/{txt_file}")

    plot_confusion_matrix_with_annotations(cmpx, label, epoch, file="px")
    