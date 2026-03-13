import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

data = pd.read_csv("housing.csv")

X = data[['Area','Bedrooms','Bathrooms']]

y = data['Price']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)
print("Model Accuracy:", score)

new_data = pd.DataFrame([[2000,3,2]], columns=['Area','Bedrooms','Bathrooms'])
prediction = model.predict(new_data)


print("Predicted House Price:", prediction)

plt.scatter(data['Area'], data['Price'])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price vs Area")
plt.show()