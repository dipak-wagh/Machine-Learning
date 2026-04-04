import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def MarvellousPredictor():
    # Load the data
    X = [1,2,3,4,5]
    Y = [3,4,2,4,5]


    print("Values of Independent Variables : X - ",X) # 3.0
    print("Values of Dependent Variables : Y - ",Y)   # 3.6

    mean_x = np.mean(X)
    mean_y = np.mean(Y)

    print("X_Mean is : ",mean_x)
    print("Y_Mean is : ",mean_y)

    n = len(X)  # 5

    # Y = mX + C  

    # m = (summ (x_X_bar) * (Y-Y_bar)) / (Summ (X - X_bar) ** 2)

    numerator = 0
    denominator = 0

    for i in range(n):
        numerator = numerator + ((X[i] - mean_x) * (Y[i] - mean_y))
        denominator = denominator + ((X[i] - mean_x)**2)

    m = numerator / denominator

    print("Slope of line is m : ",m)  # 0.4

    C = mean_y - (m * mean_x)

    print("Y intercept of line C : ",C)
    

def main():
    MarvellousPredictor()

if __name__ == "__main__":
    main()