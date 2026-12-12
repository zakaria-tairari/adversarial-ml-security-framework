
import torch
import torch.nn as nn
from art.estimators.classification import PyTorchClassifier

# 1. MLP Architecture
class NeuralNetwork(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
            x = self.linear_relu_stack(x)
            return x

# 2. ART-Compatible MLP Adapter
class ARTCompatibleMLP(nn.Module):
    def __init__(self, binary_model):
        super().__init__()
        self.binary_model = binary_model

    def forward(self, x):
        logits = self.binary_model(x)
        return torch.cat((torch.zeros_like(logits), logits), dim=1)

# 3. Load the Trained ML
def load_mlp(model_path, num_features, device="cpu"):
    device = torch.device(device)
    model = NeuralNetwork(num_features)
    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model

# 4. Configure the ART Classifier
def create_art_classifier(model, num_features, device="cpu"):
    device = torch.device(device)
    art_model = ARTCompatibleMLP(model)
    art_model.to(device)
    art_model.eval()

    classifier = PyTorchClassifier(
        model=art_model,
        loss=nn.CrossEntropyLoss(),
        input_shape=(num_features,),
        nb_classes=2,
        device_type=device.type
    )

    return classifier
