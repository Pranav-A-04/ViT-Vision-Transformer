import torch
import csv
import numpy
import os
import PIL
from tqdm import tqdm

def extract_mnist_from_csv(data_path, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    for split in ['train', 'test']:
        csv_file = os.path.join(data_path, f'mnist_{split}.csv')
        if not os.path.isfile(csv_file):
            raise FileNotFoundError(f"CSV file {csv_file} not found.")
        
        with open(csv_file, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)  # Skip header
            
            for i, row in enumerate(tqdm(reader, desc=f"Extracting {split} data")):
                label = row[0]
                pixels = numpy.array(row[1:], dtype=numpy.uint8).reshape(28, 28)
                
                label_dir = os.path.join(save_path, split, label)
                if not os.path.exists(label_dir):
                    os.makedirs(label_dir)
                
                im_path = os.path.join(label_dir, f'{i:05d}.png')
                im = PIL.Image.fromarray(pixels, mode='L')
                im.save(im_path)
    
    print(f"Data extraction complete. Images saved to {save_path}")