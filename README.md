 GAN-UNET EXPERIMENTS FOR LUNG SEGMENTATION
====================

A repository of iteration and development of GANS each directory has a GAN Network which fetches data from a common data directory

Each iterations progressively improved visual and parameters for improved decision

### **UTILITY -> Has various utility functions for Augmentation and Others**

### **GAN1 -> Has Discriminator Loss and Generator Loss as Metrics but no validation and testing split**

### **GAN2 -> Has Epochs and Steps Separation, Accuracy and Loss as Parameters but no validation and testing split**

### **GAN3 -> Has Epochs and Steps Separation, Accuracy and Loss and as Parameters has testing split And IoU (Jaccard) Score as metric to assess performance , Unet Generator, Patch GAN Discriminator**

### **GAN5 -> Same as GAN3 for tinkering and modification**

### GAN4Attention -> Has Train Val and Test Split, Attention Unet as Generator and Patch GAN Discriminator has multi-coloured logs for training , saves Training and Validation data for Generator in Combined GAN and Standalone Discriminator in csv files and like SQL table as in txt files, Metrics : Accuracy and IoU Score,  **Plotted Graphs for visualization

### GAN4Attention2 -> Has Train Test Split, Used Data Augmentation on dataset (Size x 5) Attention Unet as Generator and Patch GAN Discriminator has multi-coloured logs for training , saves Training and Validation data for Generator in Combined GAN and Standalone Discriminator in csv files and like SQL table as in txt files, **Metrics : Accuracy and IoU Score,  **Plotted Graphs for visualization**

### **GAN4Attention3-> Same as GAN4Attention**

### **GAN4Attention4 -> Same as GAN4Attention**

### **GAN4Attention5 -> Same as GAN4Attention**