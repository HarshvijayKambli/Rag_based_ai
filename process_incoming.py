
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests

def create_embeding(text_list):
    r =requests.post("http://localhost:11434/api/embed",json={
        "model":"bge-m3",
        "input": text_list #these sentce is which you want to convert into vector form
    })

    embeddings =r.json()['embeddings']
    return embeddings   

def inference(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            # "model": "deepseek-r1",
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
        }
    )
    response = r.json()
    print(response)
    return response


df = joblib.load('embeddings.joblib')



incoming_query = input("Ask Your Question :")
question_embedding = create_embeding([incoming_query])[0]
 

similarities = cosine_similarity(np.vstack(df['embeddings']),[question_embedding]).flatten()
# print(similarities)

top_results = 5
max_similarities = similarities.argsort()[::-1][0:top_results] 
# print(max_similarities)

new_df = df.iloc[max_similarities]
# print(new_df[["title","text","number"]])

context = new_df[["title","number","start","end","text"]].to_json(orient="records")
prompt = f"""
I am teaching a beginner Python course. Here are some subtitle chunks containing:
- Video title
- Video number
- Start time (seconds)
- End time (seconds)
- Transcript text

Context:
{context}

------------------------------------------------------------------------
Question: {incoming_query}

Instruction: Answer in a human-friendly way. 
- Tell which video and timestamp explains the answer. 
- Guide the student where to go in the video. 
If the answer is not available in the context, simply reply: "I don't know".
"""

 
with open ('prompt.txt','w') as f:
    f.write(prompt) 

response = inference(prompt)["response"]
print(response)

with open ('response.txt','w') as f:
    f.write(response)

# for index, item in new_df.iterrows():
#      print(index, item['title'], item['number'], item['text'],item['start'],item['end'])