#https://ollama.com/library/bge-m3 (ollama pull bge-m3)-- and also install ollama
#ollama local instance port 
import json
import os
import requests
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def create_embeding(text_list):
    r =requests.post("http://localhost:11434/api/embed",json={
        "model":"bge-m3",
        "input": text_list #these sentce is which you want to convert into vector form
    })

    embeddings =r.json()['embeddings']
    return embeddings   

# a = create_embeding(["hello how are you","harsh how are you"])
# print(a)
jsons = os.listdir("chunk")
 
my_dicts=[]
chunk_id = 0

for jsons_file in jsons:
    with open(f"chunk/{jsons_file}") as f:
        data = json.load(f)
    print(f"create embeding for {jsons_file}")
    embeddings = create_embeding([c['text'] for c in data['chunks']])

    for i, chunk in enumerate(data['chunks']):
       
        chunk['chunk_id'] = chunk_id
        chunk['embeddings']= embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)
       
     
        # print(chunk)
   
# print(my_dicts)
df = pd.DataFrame.from_records(my_dicts)
joblib.dump(df,'embeddings.joblib')
 
incoming_query = input("Ask Your Question :")
question_embedding = create_embeding([incoming_query])[0]
 

similarities = cosine_similarity(np.vstack(df['embeddings']),[question_embedding]).flatten()
print(similarities)

top_results = 3
max_similarities = similarities.argsort()[::-1][0:top_results] 
print(max_similarities)
new_df = df.iloc[max_similarities]
print(new_df[["title","text","number"]])