from flask import Flask, render_template, request, jsonify
from detector import detect

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    result = detect(data)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)