import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch


def plot_loss(train_losses, valid_losses):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(valid_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.show()

def plot_accuracy(accuracies):
    plt.figure(figsize=(10, 6))
    plt.plot(accuracies, label='Validation Accuracy', color='green')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.show()
def plot_confusion_matrix(conf_matrix, class_names):
    plt.figure(figsize=(12, 8))
    sns.heatmap(conf_matrix.cpu().numpy(), annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.show()

# def plot_predicted_probabilities(test_dataloader, model, device, num_classes):
#
#     model.eval()
#     true_classes = []
#     predicted_probs = []
#
#     with torch.no_grad():
#         for past_values, labels in test_dataloader:
#             past_values, labels = past_values.float().to(device), labels.to(device)
#             outputs = model(past_values=past_values)
#             probs = torch.softmax(outputs.prediction_logits, dim=1).cpu().numpy()
#
#             true_classes.extend(labels.cpu().numpy())
#             predicted_probs.extend(probs)
#
#     true_classes = np.array(true_classes)
#     predicted_probs = np.array(predicted_probs)
#
#     plt.figure(figsize=(10, 8))
#     for class_idx in range(num_classes):
#         indices = np.where(true_classes == class_idx)
#         plt.scatter(predicted_probs[indices, class_idx], true_classes[indices], label=f'Class {class_idx}',
#                     alpha=0.6)
#
#     plt.xlabel('Predicted Probability')
#     plt.ylabel('True Class')
#     plt.title('Predicted Proba per True Class')
#     plt.legend()
#     plt.show()

def plot_predicted_probabilities(test_dataloader, model, device, num_classes):

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.cm import get_cmap

    model.eval()
    true_classes = []
    predicted_probs = []

    # Collect true classes and predicted probabilities
    with torch.no_grad():
        for past_values, labels in test_dataloader:
            past_values, labels = past_values.float().to(device), labels.to(device)
            outputs = model(past_values=past_values)
            probs = torch.softmax(outputs.prediction_logits, dim=1).cpu().numpy()

            true_classes.extend(labels.cpu().numpy())
            predicted_probs.extend(probs)

    true_classes = np.array(true_classes)
    predicted_probs = np.array(predicted_probs)

    # Use a colormap to assign a color for each class
    cmap = get_cmap('tab10')  # Use a colormap with 10 distinct colors
    colors = [cmap(i % 10) for i in range(num_classes)]

    plt.figure(figsize=(12, 8))

    # Add background shading for each class
    for class_idx in range(num_classes):
        plt.axhspan(class_idx - 0.5, class_idx + 0.5, color='lightgrey' if class_idx % 2 == 0 else 'white', alpha=0.3)

    # Plot predicted probabilities using the same marker but different colors
    for class_idx in range(num_classes):
        indices = np.where(true_classes == class_idx)
        plt.scatter(
            predicted_probs[indices, class_idx],
            true_classes[indices],
            label=f'Class {class_idx}',
            alpha=0.8,
            color=colors[class_idx],  # Assign color from the colormap
            marker='o'  # Use the same shape for all points
        )

    # Add axis labels, title, and legend
    plt.xlabel('Predicted Probability', fontsize=14)
    plt.ylabel('True Class', fontsize=14)
    plt.title('Predicted Probabilities per True Class', fontsize=16)
    plt.yticks(range(num_classes), [f'Class {i}' for i in range(num_classes)], fontsize=12)
    plt.grid(axis='y', linestyle='--', linewidth=0.5)  # Horizontal grid lines only
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)  # Legend outside the plot
    plt.tight_layout()
    plt.show()



# import matplotlib.pyplot as plt
# plt.plot(train_losses, label="Training Loss")
# plt.plot(valid_losses, label="Validation Loss")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.legend()
# plt.show()

#Example Usage
#Call this function after training:
# plot_loss(train_losses, valid_losses)
# plot_accuracy(accuracies)
# Call this function after testing:
# class_names = []  # Replace with your actual class names
# plot_confusion_matrix(conf_matrix, class_names)
# plot_predicted_probabilities(test_dataloader, model, device, num_classes)