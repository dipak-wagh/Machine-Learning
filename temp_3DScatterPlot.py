from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

def main():
    # Load dataset correctly
    iris = load_iris()
    
    x = iris.data      # Features
    y = iris.target    # Target labels
    
    # Create figure
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    
    # 3D Scatter Plot
    ax.scatter(x[:, 2], x[:, 3], x[:, 0], 
               c=y, cmap="viridis", edgecolor='k')
    
    # Axis labels
    ax.set_xlabel("Petal Length")
    ax.set_ylabel("Petal Width")
    ax.set_zlabel("Sepal Length")
    
    plt.title("Marvellous 3D Visualization - IRIS")
    plt.show()

if __name__ == "__main__":
    main()