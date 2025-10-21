from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow import keras
import numpy as np

# Initialisation de l'application Flask
app = Flask(__name__)

# Chargement du modèle Keras
model = keras.models.load_model('mnist_model.h5')


@app.route('/predict', methods=['POST'])
def predict():
    # Récupération des données JSON de la requête
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({'erreur': 'problème avec le Corps du JSON'}), 400

    # Vérification des données
    if 'image' not in data:
        return jsonify({'erreur': 'Aucune image fournie'}), 400

    # Conversion des données d'entrée en tableau numpy
    try:
        image_data = np.array(data['image'])
    except Exception:
        return jsonify({'erreur': 'Image invalide'}), 400

    # Assurons nous du bon format et la normalisation
    try:
        image_data = image_data.reshape(1, -1)
    except Exception:
        return jsonify({'erreur': 'Mauvaise taille de l\'image'}), 400

    image_data = image_data.astype("float32") / 255.0

    # Prédiction du modèle
    prediction = model.predict(image_data)
    predicted_class = int(np.argmax(prediction, axis=1)[0])

    # Formatage de la réponse JSON
    return jsonify({
        'prediction': predicted_class,
        'probabilities': prediction.tolist()
    })

# Démarrage du serveur Flask
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)