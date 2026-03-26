import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')
df=pd.read_csv("bank.csv",sep=',')
df.rename(columns={'y':'deposit'},inplace=True)
if len(df)>0:
    print("dataset imported successfully")
else:
    print("No dataset found")

print(df.head())
print(df.info()) 
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.dtypes.value_counts())
print(df.duplicated().sum())
print(df.isna().sum())
print(df.describe())
print(df.describe(include='object'))

cat_cols=df.select_dtypes(include='object').columns
print(cat_cols)
num_cols=df.select_dtypes(exclude='object').columns
print(num_cols)
df.hist(figsize=(12,10),color="#310952",edgecolor='black',bins=20)
plt.suptitle("Distribution of numerical features",fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

num_plots=len(cat_cols)
num_row=(num_plots+1)//2
num_cols=2
plt.figure(figsize=(10,6))
for i, feature in enumerate(cat_cols,1):
    sns.countplot(x=feature,data=df,palette='Wistia')
    plt.title(f'Bar plot of {feature}')
    plt.xlabel(feature)
    plt.ylabel('count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

df.plot(kind='box',subplots=True,layout=(2,5),figsize=(20,10),color="#2d94c7")
plt.show()

column=df[['age','campaign','duration']]
q1=np.percentile(column,25)
q3=np.percentile(column,75)
iqr=q3-q1
lower_bound=q1-1.5*iqr
upper_bound=q3+1.5*iqr
df[['age','campaign','duration']]=column[(column>lower_bound)&(column<upper_bound)]
df.plot(kind='box',subplots=True,layout=(2,5),figsize=(10,20),color="#93146d")
plt.show()

numeric_df=df.drop(columns=cat_cols)
corr=numeric_df.corr()
print(corr)
corr=corr[abs(corr)>=0.90]
sns.heatmap(corr,annot=True,cmap='Set3',linewidths=0.2)
plt.show()

high_corr_cols=['emp.var.rate','euribor3m','nr.employed']
df1=df.copy()
print(df1.columns)
df1.drop(high_corr_cols,inplace=True,axis=1,errors='ignore')
print(df1.columns)
print(df.shape)

from sklearn.preprocessing import LabelEncoder
lb=LabelEncoder()
df_encoded=df1.apply(lb.fit_transform)
print(df_encoded)

print(df_encoded['deposit'].value_counts())
x=df_encoded.drop('deposit',axis=1)
y=df_encoded['deposit']
print(x.shape)
print(y.shape)
print(type(x))
print(type(y))

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=1)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

from sklearn.metrics import confusion_matrix,classification_report,accuracy_score
def eval_model(y_test,y_pred):
    acc=accuracy_score(y_test,y_pred)
    print('Accuracy score',acc)
    cm=confusion_matrix(y_test,y_pred)
    print('Confusion matrix/n',cm)
    print('Classification Report',classification_report(y_test,y_pred))

def mscore(model):
    train_score=model.score(x_train,y_train)
    test_score=model.score(x_test,y_test)
    print('Training Score',train_score)
    print('Testing Score',test_score)

from sklearn.tree import DecisionTreeClassifier
dt=DecisionTreeClassifier(criterion='gini',max_depth=5,min_samples_split=10)
print(dt.fit(x_train,y_train))

print(mscore)

ypred_dt=dt.predict(x_test)
print(ypred_dt)

print(eval_model(y_test,ypred_dt))

from sklearn.tree import plot_tree

cn=['no','yes']
fn=x_train.columns
print(fn)
print(cn)

plt.figure(figsize=(30,10))
plot_tree(dt,class_names=cn,filled=True)
plt.show()
dt1=DecisionTreeClassifier(criterion='entropy',max_depth=4,min_samples_split=15)
print(dt1.fit(x_train,y_train))
print(mscore(dt1))
ypred_dt1=dt1.predict(x_test)
print(eval_model(y_test,ypred_dt1))
plt.figure(figsize=(40,20))
plot_tree(dt1,class_names=cn,filled=True)
plt.show()


