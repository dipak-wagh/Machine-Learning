import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

Border = "-"*40

#########################################################################################
# Step 1 : Load the dataset
#########################################################################################
DatasetPath = "iris.csv"

df = pd.read_csv(DatasetPath)

print(Border)
print("Step 1 : Load the dataset")
print(Border)

DatasetPath = "iris.csv"

df = pd.read_csv(DatasetPath)

print("Dataset gets loaded successfully...")
print("Initial entries from dataset : ")
print(df.head())

#########################################################################################
# Step 2 : Data Analysis (EDA)
#########################################################################################

print(Border)
print("Step 1 : Load the dataset")
print(Border)

print("Shape of dataset: ",df.shape)
print("Column names : ", list(df.columns))

print("Missing values (Per Column)")
print(df.isnull().sum())

print("class distribution (Species count)")
print(df["species"].value_counts())

print("Statistical Report of dataset")
print(df.describe())

#########################################################################################
# Step 3 : Decide Independent and Dependent Variable.
#########################################################################################

print(Border)
print("Step 1 : Decide Independent and Dependent Variable.")
print(Border)

# X : Independent Variables / Features
# Y : Dependent Variables / Labels

features_cols = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

X = df[features_cols]
Y = df["species"]

print("X shape :",X.shape)
print("Y shape :",Y.shape)



#########################################################################################
# Step 4 : Visualization of Dataset
#########################################################################################

print(Border)
print("Step 1 : Visualization of Dataset")
print(Border)

# Scatter Plot
plt.figure(figsize=(7,5))

for sp in df["species"].unique():
    temp = df[df["species"] == sp]
    plt.scatter(temp["petal length (cm)"],temp["petal width (cm)"], label = sp)

plt.title("Iris : Petal length vs Petal width")

plt.xlabel("petal length (cm)")
plt.ylabel("petal width (cm)")

plt.legend()
plt.grid(True)
plt.show()


#########################################################################################
# Step 5 : Split the Dataset for Training and Testing
#########################################################################################

print(Border)
print("Step 1 : Split the Dataset for Training and Testing")
print(Border)

# total dataset = 150,5
# X = 150.4
# Y = 150.4
# Test size = 20%
# Train size = 80%

X_train, X_test, Y_train , Y_test = train_test_split(
    X,
    Y,
    test_size=0.5,
    random_state=42
)

print("X - Independent : ",X.shape) # (150,4)
print("Y - Dependent :",Y.shape) # (150,)

print("Data splitting activity done : ")

print("X_train : ",X_train.shape)       # (120,4)
print("X_train : ",X_test.shape)        # (30,4)

print("X_train : ",Y_train.shape)       # (120,)
print("X_train : ",Y_test.shape)        # (30,)


#########################################################################################
# Step 6 : Build the model
#########################################################################################

print(Border)
print("Build the model")
print(Border)

print("We are going to use Decision tree classifier")

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

#########################################################################################
# Step 7 : Train the model
#########################################################################################

print(Border)
print("Train the model")
print(Border)


model.fit(X_train,Y_train)

print("Model Training Completed")

#########################################################################################
# Step 8 : Evaluate the model
#########################################################################################

print(Border)
print("Evalaute the model")
print(Border)

Y_pred = model.predict(X_test)

print("Model evaluation (testing) complete")

print(Y_pred.shape)

print("Expected answers : ")
print(Y_test)

print("Predicted answers : ")
print(Y_pred)

#########################################################################################
# Step 9 : Evaluate the model performance
#########################################################################################

print(Border)
print("Evalaute the model performance")
print(Border)

accuracy = accuracy_score(Y_test,Y_pred)
print("Accuracy of model is : ",accuracy*100)

cm = confusion_matrix(Y_test,Y_pred)
print("Confusion Matrix : ")
print(cm)


print("Classfication Report")
print(classification_report(Y_test,Y_pred))

#########################################################################################
# Step 10 : plot confusion matrix
#########################################################################################

print(Border)
print("plot confusion matrix")
print(Border)

data = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=model.classes_)
data.plot()

plt.title("Confusion matrix of Iris Dataset")
plt.show()








