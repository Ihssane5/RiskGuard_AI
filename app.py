from flask import Flask, request, jsonify
from flask_cors import CORS
from inference import get_portfolio_risk_analysis

app = Flask(__name__)
CORS(app)  # Permet les requêtes depuis React

@app.route('/api/analyze', methods=['POST'])
def analyze_portfolio():
    """
    Endpoint pour analyser le risque d'un portefeuille
    
    Body attendu:
    {
        "assets": [
            {"assetName": "AAPL", "percentage": 50},
            {"assetName": "NVDA", "percentage": 30},
            {"assetName": "BTC-USD", "percentage": 20}
        ]
    }
    """
    try:
        data = request.get_json()
        
        # Validation des données
        if not data or 'assets' not in data:
            return jsonify({
                "error": "Le champ 'assets' est requis"
            }), 400
        
        assets = data['assets']
        
        if not assets or len(assets) == 0:
            return jsonify({
                "error": "Au moins un asset est requis"
            }), 400
        
        # Convertir le format React vers le format du modèle
        # [{"assetName": "AAPL", "percentage": 50}] -> {"AAPL": 0.5}
        assets_dict = {}
        total_percentage = 0
        
        for asset in assets:
            if 'assetName' not in asset or 'percentage' not in asset:
                return jsonify({
                    "error": "Chaque asset doit avoir 'assetName' et 'percentage'"
                }), 400
            
            asset_name = asset['assetName']
            percentage = float(asset['percentage'])
            
            # Convertir pourcentage en décimal
            assets_dict[asset_name] = percentage / 100
            total_percentage += percentage
        
        # Vérifier que le total fait 100%
        if abs(total_percentage - 100) > 0.01:
            return jsonify({
                "error": f"Le total des pourcentages doit être 100% (actuellement {total_percentage}%)"
            }), 400
        
        # Appeler le modèle
        year = data.get('year', 2025)
        result = get_portfolio_risk_analysis(assets_dict, year)
        
        return jsonify({
            "success": True,
            "data": result
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Vérifier que l'API fonctionne"""
    return jsonify({
        "status": "OK",
        "message": "RiskGuard AI API is running"
    }), 200

if __name__ == '__main__':
    print("🚀 API RiskGuard AI démarrée sur http://localhost:5000")
    print("📊 Endpoint: POST http://localhost:5000/api/analyze")
    app.run(debug=True, host='0.0.0.0', port=5000)
