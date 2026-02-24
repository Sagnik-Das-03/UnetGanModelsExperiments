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
# 
from numpy import zeros
from numpy import ones
from numpy.random import randint
from keras.optimizers import Adam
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
from matplotlib import pyplot as plt
# from tensorflow.keras.utils import plot_model
import os
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
warnings.filterwarnings("ignore", category=UserWarning, message="`lr` is deprecated in `keras` optimizer")

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

# Suppress specific TensorFlow warnings
tf.get_logger().setLevel('ERROR')

# Optional: If you want to suppress warnings from other libraries as well
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)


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

def define_discriminator(image_shape):
    
	# weight initialization
	init = RandomNormal(stddev=0.02) #As described in the original paper
	print("load/compile Dicsriminator")
	# source image input
	in_src_image = Input(shape=image_shape)  #Image we want to convert to another image
	# target image input
	in_target_image = Input(shape=image_shape)  #Image we want to generate after training. 
    
	# concatenate images, channel-wise
	merged = Concatenate()([in_src_image, in_target_image])
    
	# C64: 4x4 kernel Stride 2x2
	d = Conv2D(64, (4,4), strides=(2,2), padding='same', kernel_initializer=init)(merged)
	d = LeakyReLU(alpha=0.2)(d)
	# C128: 4x4 kernel Stride 2x2
	d = Conv2D(128, (4,4), strides=(2,2), padding='same', kernel_initializer=init)(d)
	d = BatchNormalization()(d)
	d = BatchNormalization()(d)
	d = LeakyReLU(alpha=0.2)(d)
	# C256: 4x4 kernel Stride 2x2
	d = Conv2D(256, (4,4), strides=(2,2), padding='same', kernel_initializer=init)(d)
	d = BatchNormalization()(d)
	d = LeakyReLU(alpha=0.2)(d)
	# C512: 4x4 kernel Stride 2x2 
    # Not in the original paper. Comment this block if you want.
	d = Conv2D(512, (4,4), strides=(2,2), padding='same', kernel_initializer=init)(d)
	d = BatchNormalization()(d)
	d = LeakyReLU(alpha=0.2)(d)
	# second last output layer : 4x4 kernel but Stride 1x1
	d = Conv2D(512, (4,4), padding='same', kernel_initializer=init)(d)
	d = BatchNormalization()(d)
	d = LeakyReLU(alpha=0.2)(d)
	# patch output
	d = Conv2D(1, (4,4), padding='same', kernel_initializer=init)(d)
	patch_out = Activation('sigmoid')(d)
	# define model
	model = Model([in_src_image, in_target_image], patch_out)
	# compile model
    #The model is trained with a batch size of one image and Adam opt. 
    #with a small learning rate and 0.5 beta. 
    #The loss for the discriminator is weighted by 50% for each model update.
    
	opt = Adam(lr=0.0002, beta_1=0.5)
	model.compile(loss='binary_crossentropy', optimizer=opt, loss_weights=[0.5], metrics=['accuracy'])
	return model

# disc_model = define_discriminator((256,256,3))
# plot_model(disc_model, to_file='disc_model.png', show_shapes=True)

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


def decoder_block(layer_in, skip_in, n_filters, dropout=True):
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
	print("load/compile Generator")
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
	d1 = decoder_block(b, e7, 512)
	d2 = decoder_block(d1, e6, 512)
	d3 = decoder_block(d2, e5, 512)
	d4 = decoder_block(d3, e4, 512, dropout=False)
	d5 = decoder_block(d4, e3, 256, dropout=False)
	d6 = decoder_block(d5, e2, 128, dropout=False)
	d7 = decoder_block(d6, e1, 64, dropout=False)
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
     
	print("load/compile GAN")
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

def calculate_iou(mask1, mask2):
    # Convert images to binary masks
    mask1 = (mask1 > 0.5).astype(np.int32)  # Assuming a threshold of 0.5 for binary mask
    mask2 = (mask2 > 0.5).astype(np.int32)

    # Compute intersection and union
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    # Calculate IoU
    iou = intersection / union if union != 0 else 0
    return iou

def summarize_performance(step, g_model, dataset, epoch, n_samples=60):
    global mean_iou_values

    # Select a sample of input images
    [X_realA, X_realB], _ = generate_real_samples(dataset, n_samples, 1)
    # Generate a batch of fake samples
    X_fakeB, _ = generate_fake_samples(g_model, X_realA, 1)

    # Scale all pixels from [-1,1] to [0,1]
    X_realA = (X_realA + 1) / 2.0
    X_realB = (X_realB + 1) / 2.0
    X_fakeB = (X_fakeB + 1) / 2.0

    # Turn off interactive plotting
    plt.ioff()

    # Create a figure for plotting
    plt.figure(figsize=(252, 15))  # Adjusted figure size for 40 images per row

    # Calculate IoU and plot real source images
    iou_sum = 0
    for i in range(n_samples):
        plt.subplot(3, n_samples, 1 + i)
        plt.axis('off')
        plt.imshow(X_realA[i])
        if i == 0:  # Add title only once
            plt.title('Real Source Images')

    # Calculate IoU and plot generated target images
    for i in range(n_samples):
        plt.subplot(3, n_samples, 1 + n_samples + i)
        plt.axis('off')
        plt.imshow(X_fakeB[i])
        if i == 0:  # Add title only once
            plt.title('Generated Target Images')

    # Calculate IoU and plot real target images with IoU annotations
    iou_details = []
    for i in range(n_samples):
        plt.subplot(3, n_samples, 1 + n_samples*2 + i)
        plt.axis('off')
        plt.imshow(X_realB[i])
        if i == 0:  # Add title only once
            plt.title('Real Target Images')

        # Calculate IoU between real and generated images
        iou = calculate_iou(X_realB[i], X_fakeB[i])
        iou_details.append(iou)
        iou_sum += iou
        
        # Add IoU value as text annotation
        plt.text(0.5, -0.1, f'IoU: {iou:.4f}', ha='center', va='center', transform=plt.gca().transAxes, fontsize=16, color='red')

    # Calculate mean IoU
    mean_iou = iou_sum / n_samples
    mean_iou_values.append(mean_iou)
    
    warnings.filterwarnings("ignore")
    print(f'Epoch: {epoch+1}, Step: {step+1} - Mean IoU: {mean_iou:.4f}')
    
    print('Saving At: epoch: %d, step: %d' % (epoch+1, step+1))
    os.makedirs("checkpoints/model", exist_ok=True)
    os.makedirs("checkpoints/plots", exist_ok=True)
    
    if (epoch + 1) % 5 == 0:
        # Save plot to file
        filename1 = 'checkpoints/plots/plot_%06d.png' % (epoch+1)
        plt.savefig(filename1, bbox_inches='tight')  # Use bbox_inches='tight' to ensure no clipping
        plt.close()

        # Save the generator model
        filename2 = 'checkpoints/model/model_%06d.h5' % (epoch+1)
        g_model.save(filename2)
        print('>Saved: %s and %s' % (filename1, filename2))

    # Close the figure to free up memory
    plt.close('all')

    # Turn interactive plotting back on (optional)
    plt.ion()

    # print("list : ",mean_iou_values)


def save_plot(plot, filename, directory):
    # Check if the directory exists, if not, create it
    if not os.path.exists(directory):
        os.makedirs(directory)
    # Save the plot
    plot.savefig(os.path.join(directory, filename))

def plot_mean_iou(mean_iou_values, filename, directory):
    # Create a figure
    plt.figure(figsize=(8, 6))
    
    # Plot Mean IoU values, with x-axis values multiplied by 5 to reflect the epochs
    epochs = [((i+1)) for i in range(len(mean_iou_values))]
    plt.plot(epochs, mean_iou_values, marker='o', linestyle='-', color='b', label='IoU')
    
    # Set plot title and labels
    plt.title('IoU vs Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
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

def plot_accuracy_vs_loss(accuracies, losses, title, filename, directory):
    plt.figure(figsize=(8, 6))
    epochs = range(1, len(accuracies) + 1)  # Adjust the epoch numbers to start from 1
    
    # Plot accuracy
    plt.plot(epochs, accuracies, label='Accuracy', marker='o', linestyle='-', color='m')
    
    # Plot loss on the same graph
    plt.plot(epochs, losses, label='Loss', marker='o', linestyle='-', color='c')
    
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

    
# def plot_loss_step(losses, title, filename, directory):
#     plt.figure(figsize=(8, 6))
#     plt.plot(losses, label=title,marker='o', linestyle='-', color = 'c')
#     plt.title(title)
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.grid(True)
#     if filename and directory:
#         save_plot(plt, filename, directory)
#     plt.show()

# def plot_accuracy_step(accuracies, title, filename, directory):
#     plt.figure(figsize=(8, 6))
#     plt.plot(accuracies, label=title,marker='o', linestyle='-', color = 'm')
#     plt.title(title)
#     plt.xlabel('Epoch')
#     plt.ylabel('Accuracy')
#     plt.legend()
#     plt.grid(True)
#     if filename and directory:
#         save_plot(plt, filename, directory)
#     plt.show()

def train(d_model, g_model, gan_model, dataset, n_epochs=100, n_batch=1):
    global mean_iou_values

    # Determine the output square shape of the discriminator
    n_patch = d_model.output_shape[1]
    # Unpack dataset
    trainA, trainB = dataset
    # Calculate the number of batches per training epoch
    bat_per_epo = int(len(trainA) / n_batch)

    d_losses_epoch, g_losses_epoch, l1_losses_epoch = [], [], []

    d_accuracies_epoch, g_accuracies_epoch = [], []

    d_fake_loss_epoch, d_real_loss_epoch, d_fake_acc_epoch, d_real_acc_epoch = [], [], [], []

    # Manually enumerate epochs
    for epoch in range(n_epochs):
        # Print current epoch
        print(f'\nEpoch {epoch + 1}/{n_epochs}:')

        d_fake_loss, d_real_loss, d_fake_acc, d_real_acc = [], [], [], []

        d_losses, g_losses, l1_losses = [], [], []

        d_accuracies = []
        g_accuracies = []

        # Manually enumerate batches
        for i in range(bat_per_epo - 1):
            # Select a batch of real samples
            [X_realA, X_realB], y_real = generate_real_samples(dataset, n_batch, n_patch)
            # Generate a batch of fake samples
            X_fakeB, y_fake = generate_fake_samples(g_model, X_realA, n_patch)
            # Update discriminator for real samples
            d_loss1 = d_model.train_on_batch([X_realA, X_realB], y_real)
            print()
            print("trained Discriminator on real pairs")
            print()
            # Update discriminator for generated samples
            d_loss2 = d_model.train_on_batch([X_realA, X_fakeB], y_fake)
            print("trained Discriminator on fake pairs")
            print()
            print(f"Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[real loss: {d_loss1[0]:.3f} real accuracy: {d_loss1[1]*100:.2f}% ], d[fake loss: {d_loss2[0]:.3f} fake accuracy: {d_loss2[1]*100:.2f}% ]")
            print()
            # Update the generator
            hybrid_model = gan_model.train_on_batch(X_realA, [y_real, X_realB])
            print()
            print("trained Generator in GAN")
            print()
            metric_names = gan_model.metrics_names
            # print(hybrid_model, metric_names)
            # Compute generator accuracy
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
            print(f'Epoch {epoch+1}/{n_epochs} Step {i + 1}/{bat_per_epo - 1}: d[loss: {hybrid_model[1]:.3f}, accuracy: {hybrid_model[3] * 100:.2f}% ] L1[loss: {hybrid_model[0]:.3f}] g[loss: {hybrid_model[2]:.3f}, accuracy: {hybrid_model[4] * 100:.2f}% ]')
            print()
            # Summarize performance and calculate mean IoU
            if (epoch + 1) % 1 == 0 and (i + 1) == (bat_per_epo -1):
                summarize_performance(step=i, g_model=g_model, dataset=dataset, epoch=epoch)

        # Append losses and accuracies for this epoch
        d_losses_epoch.append(sum(d_losses) / len(d_losses))
        g_losses_epoch.append(sum(g_losses) / len(g_losses))
        l1_losses_epoch.append(sum(l1_losses) / len(l1_losses))
        d_accuracies_epoch.append(sum(d_accuracies) / len(d_accuracies))
        g_accuracies_epoch.append(sum(g_accuracies) / len(g_accuracies))

        d_real_loss_epoch.append(sum(d_real_loss)/ len(d_real_loss))
        d_real_acc_epoch.append(sum(d_real_acc)/ len(d_real_acc))

        d_fake_loss_epoch.append(sum(d_fake_loss)/len(d_fake_loss))
        d_fake_acc_epoch.append(sum(d_fake_acc)/len(d_fake_acc))

        # Print epoch summary
        print()
        print(f'\nEpoch {epoch + 1}/{n_epochs} Summary:')
        print(f'GAN-> d[loss: {d_losses_epoch[epoch]:.3f}, accuracy: {d_accuracies_epoch[epoch]:.2%}], L1[loss: {l1_losses_epoch[epoch]:.3f}], g[loss: {g_losses_epoch[epoch]:.3f}, accuracy: {g_accuracies_epoch[epoch]:.2%}]')
        print()
        print(f'Discriminator-> d[loss_real: {d_real_loss_epoch[epoch]:.3f}, loss_fake: {d_fake_loss_epoch[epoch]:.3f}], d[acc_real: {d_real_acc_epoch[epoch]*100:.2f}%, acc_fake: {d_fake_acc_epoch[epoch]*100:.2f}%]')
        # Print mean IoU
        if len(mean_iou_values) > epoch:
            print(f'Epoch {epoch + 1} - Mean IoU: {mean_iou_values[epoch]:.4f}')
            print()
    # Plot the parameters
    plot_loss_epoch(d_losses_epoch, 'Discriminator Loss vs Epoch', filename='d_loss_plot.png', directory='plots')
    plot_loss_epoch(l1_losses_epoch, 'L1 Loss vs Epoch', filename='l1_loss_plot.png', directory='plots')
    plot_loss_epoch(g_losses_epoch, 'G Loss vs Epoch', filename='g_loss_plot.png', directory='plots')
    plot_accuracy_epoch(d_accuracies_epoch, 'Discriminator Accuracy vs Epoch', filename='d_acc_plot.png', directory='plots')
    plot_accuracy_epoch(g_accuracies_epoch, 'Generator Accuracy vs Epoch', filename='g_acc_plot.png', directory='plots')

    #Plot Discriminator Standalone Graphs
    plot_accuracy_epoch(d_real_acc_epoch, "Disciminator Accuracy vs Epoch (Real)", filename='d_real_acc.png', directory='plots/real')
    plot_accuracy_epoch(d_fake_acc_epoch, "Disciminator Accuracy vs Epoch (Fake)", filename='d_fake_acc.png', directory='plots/fake')
    
    plot_loss_epoch(d_real_loss_epoch, "Discriminator Loss vs Epoch (Real)", filename= 'd_real_loss.png', directory='plots/real')
    plot_loss_epoch(d_fake_loss_epoch, "Discriminator Loss vs Epoch (Fake)", filename= 'd_fake_loss.png', directory='plots/fake')

    #Plot Combined GAN Graphs
    plot_accuracy_vs_loss(accuracies= d_accuracies_epoch, losses = d_losses_epoch, title="Discriminator Accuracy and Loss vs Epochs", filename="d_acc_loss_epoch.png", directory= 'plots/combined')
    plot_accuracy_vs_loss(accuracies= g_accuracies_epoch, losses = g_losses_epoch, title="Generator Accuracy and Loss vs Epochs", filename="g_acc_loss_epoch.png", directory= 'plots/combined')

    # Plot Discriminator Standalone Combined Graphs
    plot_accuracy_vs_loss(accuracies= d_real_acc_epoch, losses = d_real_loss_epoch, title="Discriminator Accuracy and Loss vs Epochs(Real)", filename="real_d_acc_loss_epoch.png", directory= 'plots/combined')
    plot_accuracy_vs_loss(accuracies= d_fake_acc_epoch, losses = d_fake_loss_epoch, title="Discriminator Accuracy and Loss vs Epochs(Fake)", filename="fake_d_acc_loss_epoch.png", directory= 'plots/combined')

    # Plot mean IoU values
    plot_mean_iou(mean_iou_values, filename='mean_iou_plot.png', directory='plots')
    for i in range (0, len(mean_iou_values)):
         print(f"epoch: {(i+1)} iou: {mean_iou_values[i]:.4f}")
    print(f'\nModel Params:  d[loss: {max(d_losses_epoch):.3f}, accuracy: {max(d_accuracies_epoch):.2%}], L1[loss: {max(l1_losses_epoch):.3f}], g[loss: {max(g_losses_epoch):.3f}, accuracy: {max(g_accuracies_epoch):.2%}]')