#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

df=pd.read_csv("data.csv")

x1=df["x1"]
x2=df["x2"]
y=df["y"]

X=np.column_stack((x1,x2))

model=LinearRegression()
model.fit(X,y)

ypred=model.predict(X)

ax=plt.figure().add_subplot(111,projection='3d')

ax.scatter(x1,x2,y,color='red')
ax.plot_trisurf(x1,x2,ypred,alpha=0.5)

ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_zlabel("Y")

plt.show()

mae=mean_absolute_error(y,ypred)
mse=mean_squared_error(y,ypred)
rmse=np.sqrt(mse)
mape=np.mean(np.abs((y-ypred)/y))*100
r2=r2_score(y,ypred)

n=len(y)
p=2

adj_r2=1-(1-r2)*(n-1)/(n-p-1)

print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("MAPE:",mape,"%")
print("R2 Score:",r2)
print("Adjusted R2:",adj_r2)


# In[ ]:




