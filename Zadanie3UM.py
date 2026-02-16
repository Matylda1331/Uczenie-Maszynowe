import matplotlib.pyplot as plt
from keras.datasets import cifar10
from keras.utils import to_categorical, set_random_seed
from keras import layers, models

set_random_seed(123)

# Dane
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Normalizacja
X_train = X_train.astype("float32") / 255
X_test = X_test.astype("float32") / 255


y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Sieć bazowa
cnn_baza = models.Sequential([
    layers.Input((32, 32, 3)),  # Obrazy 32x32 piksele, 3 kanały
    # Blok 1
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),  # szukają krawędzi i kształtów na zdjęciach
    layers.MaxPooling2D((2,2)),                                   # zmniejszenie rozmiaru obrazu
    # Blok 2
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),  # bardziej złożone struktury
    layers.MaxPooling2D((2,2)),
    # Blok 3
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.Flatten(),
    # Gęste
    layers.Dense(128, activation='relu'),  
    layers.Dense(10, activation='softmax')
])

cnn_baza.compile(optimizer='adam',
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])

# Sieć z dropoutem
    # losowo wyłącza neurony w trakcie uczenia, zapobiega nadmiernemu dopasowaniu,
cnn_dropout = models.Sequential([
    layers.Input((32, 32, 3)),
    # Blok 1
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.Dropout(0.25),
    layers.MaxPooling2D((2,2)),
    # Blok 2
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.Dropout(0.25),
    layers.MaxPooling2D((2,2)),
    # Blok 3
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.Dropout(0.25),
    layers.Flatten(),
    # Gęste
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

cnn_dropout.compile(optimizer='adam',
                    loss='categorical_crossentropy',
                    metrics=['accuracy'])

# Sieć z batch normalization
cnn_bn = models.Sequential([
    # stabilizuje liczby wewnątrz sieci
    layers.Input((32, 32, 3)),
    # Blok 1
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    # Blok 2
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    # Blok 3
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Flatten(),
    # Gęste
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(10, activation='softmax')
])

cnn_bn.compile(optimizer='adam',
               loss='categorical_crossentropy',
               metrics=['accuracy'])

#Ustawiamy paramtery
epochs = 10
batch = 128

# Trenowanujemy nasz model
print("Model bazowy")
hist_baza = cnn_baza.fit(X_train, y_train_cat, validation_data=(X_test, y_test_cat), epochs=epochs, batch_size=batch)

print("Model z batch normalization")
hist_bn = cnn_bn.fit(X_train, y_train_cat, validation_data=(X_test, y_test_cat), epochs=epochs, batch_size=batch)

print("Model z dropoutem.")
hist_dropout = cnn_dropout.fit(X_train, y_train_cat, validation_data=(X_test, y_test_cat), epochs=epochs, batch_size=batch)

# Wykresy
fig, axs = plt.subplots(1, 3, figsize=(20, 5))
# Bazowy
axs[0].plot(hist_baza.history['accuracy'], label="Trening (Acc)")
axs[0].plot(hist_baza.history['val_accuracy'], label="Test (Val Acc)")
axs[0].set_title("Model BAZOWY")
axs[0].set_xlabel("Epoka")
axs[0].set_ylabel("Accuracy")
axs[0].legend()
axs[0].grid(True)
# Batch normalisation
axs[1].plot(hist_bn.history['accuracy'], label="Trening (Acc)")
axs[1].plot(hist_bn.history['val_accuracy'], label="Test (Val Acc)")
axs[1].set_title("Model BN")
axs[1].set_xlabel("Epoka")
axs[1].set_ylabel("Accuracy")
axs[1].legend()
axs[1].grid(True)
# Dropout
axs[2].plot(hist_dropout.history['accuracy'], label="Trening (Acc)")
axs[2].plot(hist_dropout.history['val_accuracy'], label="Test (Val Acc)")
axs[2].set_title("Model DROPOUT")
axs[2].set_xlabel("Epoka")
axs[2].set_ylabel("Accuracy")
axs[2].legend()
axs[2].grid(True)

plt.suptitle("Porównanie Accuracy vs Val_Accuracy", fontsize=16)
plt.tight_layout()
plt.show()

# Funckje straty
fig, axs = plt.subplots(1, 3, figsize=(20, 5))
# Bazowy
axs[0].plot(hist_baza.history['loss'], label='Trening (Loss)', color='blue')
axs[0].plot(hist_baza.history['val_loss'], label='Test (Val Loss)', color='darkblue')
axs[0].set_title('Model BAZOWY - Funkcja Strata')
axs[0].set_xlabel('Epoka')
axs[0].set_ylabel('Loss')
axs[0].legend()
axs[0].grid(True)
# Batch normalisation
axs[1].plot(hist_bn.history['loss'], label='Trening (Loss)', color='red')
axs[1].plot(hist_bn.history['val_loss'], label='Test (Val Loss)', color='darkred')
axs[1].set_title('Model BN - Funkcja Strata')
axs[1].set_xlabel('Epoka')
axs[1].set_ylabel('Loss')
axs[1].legend()
axs[1].grid(True)
# Dropout
axs[2].plot(hist_dropout.history['loss'], label='Trening (Loss)', color='green')
axs[2].plot(hist_dropout.history['val_loss'], label='Test (Val Loss)', color='darkgreen')
axs[2].set_title('Model DROPOUT - Funkcja Strata')
axs[2].set_xlabel('Epoka')
axs[2].set_ylabel('Loss')
axs[2].legend()
axs[2].grid(True)

plt.suptitle('Porównanie Loss vs Val_Loss', fontsize=16)
plt.tight_layout()
plt.show()
