from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm

def train_validation(device, train_loader , val_loader ,optimizer , criterion , epochs, model , save_path):
    train_losses, valid_losses, accuracies = [], [], []
    print(f"Using {device}")
    for epoch in tqdm(range(epochs), desc="Epoch Progress"):
        model.train()
        train_loss = 0
        for past_values, labels in tqdm(train_loader, desc="Training", leave=False):

            # print(past_values.dtype)
            # print(model.parameters().__next__().dtype)

            past_values, labels = past_values.float().to(device), labels.to(device)

            # Forward pass
            outputs = model(past_values=past_values)
            logits = outputs.prediction_logits

            # Compute loss
            loss = criterion(logits, labels)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation loop
        model.eval()
        valid_loss = 0
        correct = 0
        with torch.no_grad():
            for past_values, labels in tqdm(val_loader, desc="Validation", leave=False):
                past_values, labels = past_values.float().to(device), labels.to(device)

                outputs = model(past_values=past_values)
                logits = outputs.prediction_logits

                loss = criterion(logits, labels)
                valid_loss += loss.item()
                predictions = torch.argmax(logits, dim=1)
                correct += (predictions == labels).sum().item()

        train_loss /= len(train_loader)
        valid_loss /= len(val_loader)
        accuracy = correct / len(val_loader)
        valid_losses.append(valid_loss)
        accuracies.append(accuracy)

        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}, Validtion Accuracy: {accuracy:.4f}")
    torch.save(model.state_dict(), os.join(save_path , "patchtst_classification.pth"))

    return train_losses , valid_losses , accuracies , model.state_dict()

