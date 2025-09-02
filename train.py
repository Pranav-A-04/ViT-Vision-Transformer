import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model.transformer import ViT
import numpy as np
import torch.optim as optim
from dataloader.mnist_dataloader import MnistDataLoader
from tqdm import tqdm

# Load Config
import yaml
with open('config/train_cfg.yml', 'r') as f:
    training_config = yaml.safe_load(f)

with open('config/model_cfg.yml', 'r') as f:
    model_config = yaml.safe_load(f)

def train(dataloader, model, loss_fn, optimizer, device, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        losses = []
        for im_batch, batch_labels in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            im_batch = im_batch.float().to(device)
            labels = batch_labels.to(device)
            
            #fwd pass thru the model
            outputs = model(im_batch)
            
            #compute loss/cost
            loss = loss_fn(outputs, labels)
            
            #zero the accumulated gradients
            optimizer.zero_grad()
            
            #Backprop
            loss.backward()
            
            #use optimizer to update weights -> try and improve the loss => gradient descent
            optimizer.step()
            
            losses.append(loss.item())
            
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {np.mean(losses):.4f}")
    
    torch.save(model.state_dict(), 'ckpt/vit_mnist.pth')
    print("Training complete. Model saved to ckpt directory.")

def main():
    # Hyperparameters
    num_epochs = training_config['num_epochs']
    batch_size = training_config['batch_size']
    learning_rate = training_config['learning_rate']
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model, loss function, optimizer
    model = ViT(model_config).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Load data
    train_dataset = MnistDataLoader(split='train', im_path='data/mnist/train')
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Train the model
    train(train_loader, model, loss_fn, optimizer, device, num_epochs)
