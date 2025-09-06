Tyre Accident Risk Prediction Model
This project contains a Python script that builds and evaluates a machine learning model to predict the accident risk of vehicles based on their tyre characteristics. The model uses Logistic Regression to classify the risk as either "High Risk" or "Low Risk" based on a dataset of car tyres.

Features Used
The model uses the following features from the dataset to make predictions:

Brand: The brand of the car.

Model: The car model.

Submodel: The car submodel.

Tyre Brand: The brand of the tyre.

Type: The type of tyre (e.g., Tubeless, etc.).

Load Index: The tyre's load-carrying capacity.

Size: The dimensions of the tyre.

Selling Price: The selling price of the tyre.

Rating: The user-provided rating of the tyre, which is used to create the target variable.

Setup and Installation
Prerequisites
You need to have Python installed on your system. The script also requires several Python libraries.

Installation
Clone the repository or download the script to your local machine.

Install the required libraries using pip. You can do this by creating a requirements.txt file with the following content and then running the command below.

pandas
scikit-learn
matplotlib
seaborn

pip install -r requirements.txt

Place the dataset in the correct location. The script expects the dataset file named Car_Tyres_Dataset.csv to be located at D:\Datasets\Car_Tyres_Dataset.csv. Please adjust the file path in the script if your dataset is located elsewhere.

How to Run the Script
Once you have the dataset and all dependencies installed, you can run the script from your terminal:

python your_script_name.py

The script will perform the following actions:

Load the dataset and clean the data.

Preprocess the features and the target variable.

Split the data into training and testing sets.

Train the Logistic Regression model.

Print the model's accuracy and a detailed classification report.

Prompt you to enter new tyre details to get a live prediction.

Model Evaluation
The script provides a detailed classification report to show how well the model performed. The key metrics include:

Accuracy: The overall percentage of correct predictions.

Precision: The proportion of positive identifications that were actually correct.

Recall: The proportion of actual positives that were identified correctly.

F1-Score: The harmonic mean of precision and recall.

The class_weight='balanced' parameter is used during training to handle any potential class imbalance between "High Risk" and "Low Risk" categories, ensuring the model doesn't get biased towards the majority class.

User Prediction
After the model is trained and evaluated, the script will prompt you to enter the following information for a new tyre:

Tire Brand

Tire Type

Load Index

Tire Size

Selling Price

Based on your input, the model will output a prediction of "High Risk" or "Low Risk" along with the probability scores for each class.
