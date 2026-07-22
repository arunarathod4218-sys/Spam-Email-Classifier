from flask import Flask, render_template, request
from model import train_model

app = Flask(__name__)

model, vectorizer = train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = vectorizer.transform([message])
    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "🚨 Spam Email"
    else:
        result = "✅ Not Spam"

    return render_template("index.html", prediction=result, message=message)

if __name__ == '__main__':
    app.run(debug=True)