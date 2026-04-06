import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Configuración del dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transformaciones con aumento de datos
transform = transforms.Compose([
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Conjuntos de datos y cargadores
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Red neuronal
class ImprovedNN(nn.Module):
    def __init__(self):
        super(ImprovedNN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

# Inicialización del modelo, optimizador y función de pérdida
model = ImprovedNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

def train_model():
    print(f"Entrenando en: {device}")
    model.train()
    
    for epoch in range(10):  # 10 épocas (Pruebas)
        running_loss = 0.0
        for images, labels in train_loader:
            # Mover datos al dispositivo
            images, labels = images.to(device), labels.to(device)
            # Limpiar gradientes
            optimizer.zero_grad()
            # Forward pass (predicción)
            outputs = model(images)
            loss = criterion(outputs, labels)
            # Backward pass (cálculo de errores)
            loss.backward()
            # Optimización (ajuste de pesos)
            optimizer.step()
            running_loss += loss.item()
        print(f"Época {epoch+1}/10 - Error promedio: {running_loss/len(train_loader):.4f}")

    # Generacion del archivo .pth
    print("Guardando el modelo...")
    torch.save(model.state_dict(), "improved_mnist_model.pth")
    print("¡Archivo 'improved_mnist_model.pth' generado con éxito!")

# Ejecución del entrenamiento
if __name__ == "__main__":
    train_model()