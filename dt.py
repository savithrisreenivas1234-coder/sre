import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from matplotlib.colors import ListedColormap

data=pd.read_csv(r"C:\\Users\\SRINIVAS\\OneDrive\\Desktop\\sHREYA\\User_Data.csv")


x=data.iloc[:,[2,3]].values
y=data.iloc[:,4].values
print(x)
print(y)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)

scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

classifier=DecisionTreeClassifier(criterion='entropy',random_state=0)
classifier.fit(x_train,y_train)

y_pred=classifier.predict(x_test)
print("confusion matrix\n",confusion_matrix(y_test,y_pred))

x1,x2= np.meshgrid(
    np.arange(x_train[:,0].min()-1,x_train[:,0].max()+1,0.01),
    np.arange(x_train[:,1].min()-1,x_train[:,1].max()+1,0.01)
)
    
plt.contourf(
    x1,x2,
    classifier.predict(np.array([x1.ravel(),x2.ravel()]).T).reshape(x1.shape),
    alpha=0.75,cmap=ListedColormap(('red','green','blue'))
    )
plt.xlim(x1.min(),x1.max())
plt.ylim(x2.min(),x2.max())

for i,j in enumerate(np.unique(y_train)):
    plt.scatter(x_train[y_train == j,0],
                x_train[y_train == j,1],
                color=ListedColormap(('red','green','blue'))(i),label=j)
plt.title("Decision tree classifier")
plt.xlabel("age")
plt.ylabel("salary")
plt.legend()
plt.show()
