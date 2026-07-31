from flask import Flask
from flask_cors import CORS

app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)

@app.route("/")
def index_page():
    return app.send_static_file('index.html')

@app.route("/dashboard")
def dashboard_page():
    return app.send_static_file('dashboard.html')

@app.route("/auth")
def auth_page():
    return app.send_static_file('auth.html')

if __name__ == "__main__":
    print("Temporary Web Server ONLINE (Port 5000) - Serving Frontend Only")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
