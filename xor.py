import numpy as np

class XORModel:
    def __init__(self):
        np.random.seed(42)
        
        # Giriş: 2, Gizli: 3, Çıkış: 1 nöron
        self.weights_input_hidden = np.random.uniform(size=(2, 3))
        self.weights_hidden_output = np.random.uniform(size=(3, 1))
        
        # Bias değerleri
        self.bias_hidden = np.random.uniform(size=(1, 3))
        self.bias_output = np.random.uniform(size=(1, 1))
        
        self.lr = 0.1 # Öğrenme oranı 

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def train(self, X, y, epochs=10000):
        for epoch in range(epochs):
            # 1. İleri Besleme 
            hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
            hidden_output = self.sigmoid(hidden_input)

            final_input = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
            predicted_output = self.sigmoid(final_input)

            # 2. Hata Hesaplama
            error = y - predicted_output
            
            # 3. Geri Yayılım 
            # Çıkış katmanı değişimi
            d_predicted_output = error * self.sigmoid_derivative(predicted_output)
            
            # Gizli katman hatası ve değişimi
            error_hidden_layer = d_predicted_output.dot(self.weights_hidden_output.T)
            d_hidden_layer = error_hidden_layer * self.sigmoid_derivative(hidden_output)

            # 4. Ağırlıkları ve Biasları Güncelleme
            self.weights_hidden_output += hidden_output.T.dot(d_predicted_output) * self.lr
            self.weights_input_hidden += X.T.dot(d_hidden_layer) * self.lr
            self.bias_output += np.sum(d_predicted_output, axis=0, keepdims=True) * self.lr
            self.bias_hidden += np.sum(d_hidden_layer, axis=0, keepdims=True) * self.lr

            if epoch % 2000 == 0:
                loss = np.mean(np.square(error))
                print(f"Epoch {epoch}, Kayıp (Loss): {loss:.4f}")

    def predict(self, X):
        hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        hidden_output = self.sigmoid(hidden_input)
        final_input = np.dot(hidden_output, self.weights_hidden_output) + self.bias_output
        return self.sigmoid(final_input)
    
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

nn = XORModel()
print("Eğitim başlıyor...")
nn.train(X, y)

print("\nEğitim Sonrası Tahminler:")
for i in range(len(X)):
    pred = nn.predict(X[i].reshape(1, 2))
    print(f"Giriş: {X[i]} -> Beklenen: {y[i][0]} -> Tahmin: {pred[0][0]:.4f} (Yuvarlanmış: {round(pred[0][0])})")