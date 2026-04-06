import torch
print(f"Versión de Torch: {torch.__version__}")
print(f"¿CUDA disponible?: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Trabajando con: {torch.cuda.get_device_name(0)}")

from torchvision import transforms
from PIL import Image, ImageDraw
import tkinter as tk

# Configuración del dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transformación
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Definición de la Red Neuronal
class ImprovedNN(torch.nn.Module):
    def __init__(self):
        super(ImprovedNN, self).__init__()
        self.fc1 = torch.nn.Linear(28 * 28, 256)
        self.relu1 = torch.nn.ReLU()
        self.dropout1 = torch.nn.Dropout(0.5)
        self.fc2 = torch.nn.Linear(256, 128)
        self.relu2 = torch.nn.ReLU()
        self.dropout2 = torch.nn.Dropout(0.5)
        self.fc3 = torch.nn.Linear(128, 10)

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

# Inicializar y cargar el modelo
model = ImprovedNN().to(device)
model.load_state_dict(torch.load("improved_mnist_model.pth", map_location=device))
model.eval()

# Interfaz gráfica con Tkinter
class DrawingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Predictor de Números Interactivo")
        
        # Tamaño del canvas
        self.canvas_width = 560
        self.canvas_height = 560
        
        # Canvas de dibujo
        self.canvas = tk.Canvas(root, width=self.canvas_width, height=self.canvas_height, bg="black", cursor="pencil")
        self.canvas.pack(pady=10)
        
        # Imagen de fondo (PIL) para que el modelo la procese
        self.image_pil = Image.new("L", (self.canvas_width, self.canvas_height), "black")
        self.draw_pil = ImageDraw.Draw(self.image_pil)
        
        # Eventos del mouse
        self.canvas.bind("<B1-Motion>", self.paint)
        
        # Etiqueta de Texto
        self.label_prediction = tk.Label(root, text="Dibuja un número", font=("Helvetica", 24))
        self.label_prediction.pack(pady=10)
        
        # Botones
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)
        
        self.btn_predict = tk.Button(btn_frame, text="Analizar", command=self.predict, width=15, bg="#0077FF", fg="white")
        self.btn_predict.pack(side="left", padx=5)
        
        self.btn_clear = tk.Button(btn_frame, text="Limpiar Lienzo", command=self.clear_canvas, width=15)
        self.btn_clear.pack(side="left", padx=5)

    def paint(self, event):
        # Dibujar en el canvas visual y en la imagen PIL simultáneamente
        r = 10  # Grosor del pincel (En radio)
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        self.draw_pil.ellipse([x1, y1, x2, y2], fill="white")
        
        # DESCOMENTA LA SIGUIENTE LÍNEA SI QUIERES HACER PREDICCIONES EN TIEMPO REAL (PUEDE SER LENTO AL CONSUMIR MAS RECURSOS)
        # self.predict()

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image_pil = Image.new("L", (self.canvas_width, self.canvas_height), "black")
        self.draw_pil = ImageDraw.Draw(self.image_pil)
        self.label_prediction.config(text="Dibuja un número")

    def predict(self):
        # Redimensionar a 28x28 (formato MNIST)
        img_resized = self.image_pil.resize((28, 28))
        
        # Aplicar transformaciones y mover al dispositivo (CPU/GPU)
        img_tensor = transform(img_resized).unsqueeze(0).to(device)
        
        # Inferencia
        with torch.no_grad():
            output = model(img_tensor)
            prediction = output.argmax(dim=1).item()
            
        # Actualizar la prediccion
        self.label_prediction.config(text=f"Predicción: {prediction}")

if __name__ == "__main__":
    root = tk.Tk()
    app = DrawingApp(root)
    root.mainloop()