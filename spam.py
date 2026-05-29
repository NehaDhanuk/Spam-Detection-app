import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

data = pd.read_csv("C:\\Users\\nehad\\Downloads\\spam.csv")
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham', 'spam'], ['not spam','spam'])

mess = data['Message']
cat = data['Category'] #catagorize data from input set vs outputset

mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2)

cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

#creating model

model = MultinomialNB()

#training
model.fit(features, cat_train)

#Testing the model

features_test = cv.transform(mess_test)
# print(model.score(features_test, cat_test))

#predict data

def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result
st.header('Spam Detection')

input_mess = st.text_input("Enter message here:")

if st.button("Validate"):
    output = predict(input_mess)
    st.write(output[0])
