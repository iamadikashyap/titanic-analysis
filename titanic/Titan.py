import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#Load the dataset 
titanic_data =pd.read_csv('train.csv')
print(titanic_data.head())

#Shap and columns
print(titanic_data.shape)
print(titanic_data.info())

#summary stats
print(titanic_data.describe())

#missing values 
print(titanic_data.isnull().sum())

#Survival rate
titanic_data['Survived'].value_counts(normalize=True)
sns.countplot(x='Survived', data=titanic_data)
plt.title('Survival Distribution')
plt.show()


#Gender vs survival 
sns.countplot(x= 'Sex', hue='Survived', data =titanic_data)
plt.title("Survival by Gender")
plt.show()

#Passenger class vs Survival
sns.countplot(x="Pclass",hue="Survived",data=titanic_data)
plt.title("Survival by Passanger class")
plt.show()

#Age distribution
sns.histplot(titanic_data['Age'].dropna(),bins=30,kde=True)
plt.title("Age Distribution")
plt.show()


#Data cleaning
titanic_data['Age'].fillna(titanic_data['Age'].median(),inplace =True)
titanic_data['Embarked'].fillna(titanic_data['Embarked'].mode()[0],inplace=True)
titanic_data.drop('Cabin',axis=1, inplace=True)


#Feature Engineering 
titanic_data['Sex'] =titanic_data['Sex'].Map({'male':0, 'female': 1})
titanic_data ['AgeGruop']= pd.cut(titanic_data['Age'],bins=[0,12,18,40,60,100],labels =['child','Teen,''Adult','MiddleAge', 'Seniors'])


