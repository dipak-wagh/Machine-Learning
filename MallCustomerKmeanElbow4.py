import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import k_means

def main():
    #-------------------------------------------------------------------

    # Step 1 : Load the dataset

    #-------------------------------------------------------------------
    print("step 1 : Load the dataset")
    df = pd.read_csv("Mall_Customers.csv")

    print("First few records : ")
    print(df.head())

    print("Shape of dataset")
    print(df.shape)

    print(df.isnull().sum())

    #-------------------------------------------------------------------

    # Step 2 : Select Features (Independent)

    #-------------------------------------------------------------------

    print("Step 2 :  Select Features (Independent)")

    X = df[["AnnualIncome","SpendingScore"]]
    print(X.head())

    print("Shape of Selected Features : ")
    print(X.shape)    


#-------------------------------------------------------------------
    # Step 3 : Scale the dataset
#-------------------------------------------------------------------

    scalar = StandardScaler()
    X_scaled = scalar.fit_transform(X)

    print("Data after scaling : ")
    print(X_scaled[:5])

#-------------------------------------------------------------------
    # Step 4 : use elbow method
#-------------------------------------------------------------------

    WCSS = []

    for i in range(1,11):
        model = k_means(n_clusters=i, random_state=42, n_init=10)
        model.fit(X_scaled)
        WCSS.append(model.inertia_)

    plt.figure(figsize=(8,5))
    plt.plot(range(1,11), WCSS, marker = 'o')
    plt.xlabel("Number of clusters")
    plt.ylabel("WCSS")
    plt.title("Elbow method")
    plt.grid(True)
    plt.show()

#-------------------------------------------------------------------
    # Step 5 : Train the model
#-------------------------------------------------------------------

model = KMeans(n_clusters=4, random_state=42,n_init=10)
clusters=model.fit_predict(X_scaled)



if __name__ == "__main__":
    main()
