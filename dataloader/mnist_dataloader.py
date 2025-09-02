from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch, torchvision
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import os
import glob
import PIL
from PIL import Image

class MnistDataLoader:
    def __init__(self, split, im_path, im_ext='png'):
        self.split = split
        self.im_ext = im_ext
        self.images, self.labels = self.load_data(im_path)
        self.n_samples = len(self.images)
        
    def load_data(self, im_path):
        images = []
        labels = []
        for dir_name in os.listdir(im_path):
            for image in glob.glob(os.path.join(im_path, dir_name, f'*.{self.im_ext}')):
                images.append(image)
                labels.append(int(dir_name))
        
        return images, labels

    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        im_path = self.images[idx]
        labels = self.labels[idx]
        image = Image.open(im_path)
        im_tensor = transforms.ToTensor()(image)
        
        #normalize image tensor
        im_tensor = 2*im_tensor - 1 #scale to [-1, 1]
        return im_tensor, labels