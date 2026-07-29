from huggingface_hub import InferenceClient, login
import pandas as pd
import json
import os
import re

def judge_mllm(ground_truth, prediction, client):
    """
    Function in which a LLM behaves as a judge in order to evaluate the prediction and the ground truth
    """
    print(f'>>> Checking predictions...')
    prompt_system = """
    You are an impartial judge which evaluate the prediction by comparing it to the ground truth. Ignore lenght, style or verbosity.

    You must return this in a JSON format:
    {
    "Correct Object": "True/ False",
    "Correct Direction": "True/ False",
    "Status": "Correct/ Partially Correct/ Incorrect"
    }
    
    """
    prompt_user = f"""
    Ground truth: {ground_truth}
    Prediction: {prediction}
    """
    response_raw = client.chat_completion(
       messages=[
                {'role': 'system', 'content': prompt_system},
                {'role': 'user', 'content': prompt_user}
            ],
       max_tokens=250,
    )
    reponse = response_raw.choices[0].message['content'].strip()
    try:
        final_response = extrat_json(reponse)
        return final_response
    except Exception as e:
        print('ERROR extracting the  data from the judge json')
        return {
            "Correct Object": "ERROR",
            "Correct Direction": "ERROR",
            "Status": "ERROR"
        }
def extrat_json(text):
    patrones = re.findall(r"\{[\s\S]*?\}", text)
    for p in patrones:
        try:
            return json.loads(p)
        except:
            pass

# Consulting the model
token = os.environ['HF_TOKEN']
model_id = 'Qwen/Qwen2.5-72B-Instruct'
client = InferenceClient(model = model_id, token = token)
# Columns and rows for the csv
columns = ['Index', 'Model', 'Correct Object', 'Correct Direction', 'Status']
rows = []
# Read the ground truth from the json file
with open('ground_truth.json') as file:
    gts = json.load(file)
dict_gt = {}
for dict in gts:
    index = dict['index']
    gt = dict['ans_gt']
    dict_gt[index] = gt
# Read the predictions of the csv 
df_predictions = pd.read_csv('eval_mllms_small_test.csv')
for _, row in df_predictions.iterrows():
    index = row['Index/ Prompt']
    model = row['Model']
    prediction = row['Prediction']
    if index not in dict_gt:
        print(f'INDEX {index} not found')
        continue
    gt = dict_gt[index]
    print(f'>>> Checking index {index} | model {model}')
    reponse_judge = judge_mllm(gt, prediction, client)
    rows.append([index, model, reponse_judge.get('Correct Object'), reponse_judge.get('Correct Direction'), reponse_judge.get('Status')])

pd.DataFrame(rows, columns = columns).to_csv('judge_mllms.csv', index = False)




