from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load trained model
dtc_model = pickle.load(open('dtc_trained_model.pkl', 'rb'))

@app.route("/", methods=['GET', 'POST'])
def predict_loan_default():
    if request.method == 'GET':
        return render_template('loan_default.html')

    elif request.method == 'POST':
        try:
            # Get form input values
            gender = int(request.form['gender'])
            age = int(request.form['age'])
            income = int(request.form['income'])
            loan_amt = int(request.form['loan_amt'])
            loan_term = int(request.form['loan_term'])
            credit_score = int(request.form['credit_score'])
            emp_status = int(request.form['emp_status'])
            marital_status = int(request.form['marital_status'])
            prev_defaults = int(request.form['prev_defaults'])

            # Make prediction
            op_arr = dtc_model.predict([[gender, age, income, loan_amt, loan_term,
                                         credit_score, emp_status, marital_status, prev_defaults]])
            op_arr = op_arr[0]

            # Determine result
            if op_arr == 0:
                result = "The person is not likely to default on the loan."
            else:
                result = "The person is likely to default on the loan."

            return render_template("prediction_result.html", prediction=result)

        except Exception as e:
            return f"Error occurred: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
