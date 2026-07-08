import cv2 as cv
import numpy as np 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import os
import matplotlib.pyplot as plt

dataset_path='dataset'
x=[]
y=[]
for folder in os.listdir(dataset_path):
    folder_path=os.path.join(dataset_path,folder)
    for file in os.listdir(folder_path):
        file_path=os.path.join(folder_path,file)
        img=cv.imread(file_path)
        gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        resize=cv.resize(gray,(64,64))
        x.append(resize.flatten())
        if folder=='cats':
            y.append(0)
        else:
            y.append(1)

x=np.array(x)
y=np.array(y)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20)
scaling=StandardScaler()
x_train=scaling.fit_transform(x_train)
x_test=scaling.transform(x_test)

model=SVC()

model.fit(x_train, y_train)

print(model.score(x_test, y_test)*100)
print("Mean:", np.mean(x))
print("Std:", np.std(x))
cats = np.sum(y == 0)
dogs = np.sum(y == 1)

# plt.pie([cats, dogs],labels=['Cats','Dogs'])
# plt.title("Class Distribution")
# plt.show()


plt.hist(y_train, alpha=0.5, label='Train')
plt.hist(y_test, alpha=0.5, label='Test')
plt.legend()
plt.title("Train vs Test Distribution")
plt.show()
plt.hist(x.flatten(),bins=50)
plt.title("pixel intensity distribution")
plt.xlabel("pixel intensity")
plt.ylabel("frequency")
plt.show()
pred = model.predict(x_test[:6])

plt.figure(figsize=(8,8))

for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(x_test[i].reshape(64,64), cmap='gray')
    plt.title(f"P:{pred[i]} A:{y_test[i]}")
    plt.axis('off')

plt.tight_layout()
plt.show()