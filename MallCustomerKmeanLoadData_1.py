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
    
if __name__ == "__main__":
    main()