#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

df = pd.read_csv("gradient_data.csv")

x = df["X"].to_numpy(dtype=float)
y = df["Y"].to_numpy(dtype=float)

w0 = 0.0
w1 = 0.0
alpha = 0.1
iterations = 3
n = len(x)

plt.scatter(x,y,color="red",label="Actual data")

for i in range(iterations):
    y_pred = w0 + w1*x

    dw0 = np.sum(y_pred-y)/n
    dw1 = np.sum((y_pred-y)*x)/n

    w0 = w0-alpha*dw0
    w1 = w1-alpha*dw1

    print(f"Iteration {i+1}: w0={w0:.4f}, w1={w1:.4f}")

    plt.plot(x,w0+w1*x,marker="o",label=f"Iteration {i+1}")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression using Gradient Descent")
plt.legend()
plt.grid(True)
plt.show()

ypred = w0+w1*x

mae=mean_absolute_error(y,ypred)
mse=mean_squared_error(y,ypred)
rmse=np.sqrt(mse)
mape=np.mean(np.abs((y-ypred)/y))*100
r2=r2_score(y,ypred)

p=1

adj_r2=1-(1-r2)*(n-1)/(n-p-1)

print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("MAPE:",mape,"%")
print("R2 Score:",r2)
print("Adjusted R2:",adj_r2)


# In[ ]:




