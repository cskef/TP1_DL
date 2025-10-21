import tensorflow as tf
from tensorflow import keras
import numpy as np
import mlflow 
import mlflow.tensorflow  

# --- Variables pour les paramètres ---
# Variables pour les paramètres
EPOCHS = 5  
BATCH_SIZE = 128  
DROPOUT_RATE = 0.2  

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalisation
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Redimensionnement
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

# --- Lancement de la session de suivi MLflow ---
with mlflow.start_run():
    
    # 1. Enregistrement des paramètres
    print("Enregistrement des paramètres dans MLflow...")
    mlflow.log_param("epochs", EPOCHS) 
    mlflow.log_param("batch_size", BATCH_SIZE)  
    mlflow.log_param("dropout_rate", DROPOUT_RATE)  

    # 2. Construction du modèle

    model = keras.Sequential([
        keras.layers.Dense(512, activation='relu', input_shape=(784,)),
        keras.layers.Dropout(DROPOUT_RATE),  # Utilisation de la variable
        keras.layers.Dense(10, activation='softmax')
    ])

    # Compilation du modèle
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # 3. Entraînement du modèle

    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,  
        batch_size=BATCH_SIZE,  
        validation_split=0.1
    )

    # 4. Évaluation du modèle
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"Précision sur les données de test: {test_acc:.4f}")

    # 5. Enregistrement des métriques
    print("Enregistrement des métriques dans MLflow...")
    mlflow.log_metric("test_accuracy", test_acc) 
    # (On peut aussi logguer la perte)
    mlflow.log_metric("test_loss", test_loss)

    # 6. Enregistrement du modèle 
    print("Enregistrement du modèle dans MLflow...")
    mlflow.keras.log_model(model, "mnist-model")  
    
    print("\n--- Run MLflow terminé ---")

# Note: L'ancienne sauvegarde 'model.save("mnist_model.h5")' 
# est remplacée par 'mlflow.keras.log_model'
# qui gère la sauvegarde du modèle dans le cadre de l'expérimentation MLflow.