from torchmetrics.classification import ConfusionMatrix
from tqdm import tqdm
import torch

def test_model(test_dataloader, model, criterion, device, num_classes):
    test_loss = 0
    correct = 0
    total_samples = 0

    # Initialize the ConfusionMatrix metric with the 'multiclass' task
    conf_matrix_metric = ConfusionMatrix(task='multiclass', num_classes=num_classes).to(device)

    model.eval()
    with torch.no_grad():
        for past_values, labels in tqdm(test_dataloader, desc="Testing"):
            past_values, labels = past_values.float().to(device), labels.to(device)

            # Forward pass
            outputs = model(past_values=past_values)
            logits = outputs.prediction_logits

            # Compute loss
            loss = criterion(logits, labels)
            test_loss += loss.item()

            # Get predictions
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

            # Update confusion matrix
            conf_matrix_metric.update(predictions, labels)

    # Calculate metrics
    test_loss /= len(test_dataloader)
    accuracy = correct / total_samples

    # Compute final confusion matrix
    conf_matrix = conf_matrix_metric.compute()

    # Print results
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {accuracy:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix.cpu().numpy()}")

    return test_loss, accuracy, conf_matrix
