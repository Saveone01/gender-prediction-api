from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Charger le modèle une seule fois au démarrage
model = joblib.load('model.joblib')

@app.route('/predict', methods=['GET'])
def predict():
    name = request.args.get('name')
    
    if not name:
        return jsonify({"error": "Veuillez fournir un paramètre 'name'"}), 400
    
    # Le pipeline s'occupe de la transformation (CountVectorizer) automatiquement
    prediction = model.predict([name.lower()])
    
    # On convertit le résultat (0 ou 1) en texte
    gender = "F" if prediction[0] == 1 else "M"
    
    return jsonify({
        "name": name,
        "gender": gender
    })

if __name__ == '__main__':
    # On écoute sur toutes les interfaces (important pour Docker plus tard)
    app.run(host='0.0.0.0', port=8080)
