from flask import Flask,request,url_for,render_template
import joblib 
import numpy as np

app = Flask(__name__)
model = joblib.load('loans.joblib')

@app.route('/')
def home():
	return render_template('index.html')

@app.route('/predictions', methods=['POST','GET'])
def predictions():
	if request.method == 'POST':
		try:
			income = int(request.form['income'])
			csore = int(request.form['csore'])
			amt = int(request.form['lamt'])
			inputs = np.array([[income,csore,amt]])
			prediction = model.predict(inputs)[0]
			return render_template('index.html', result =f'loan:{prediction}')
		except Exception as e:
			return render_template('index.html', result =f'{e}')
if __name__ == '__main__':
	app.run(debug=True)