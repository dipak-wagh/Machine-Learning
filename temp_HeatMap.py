import seaborn as sns
import matplotlib.pyplot as plt

corr = df.corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr,annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()