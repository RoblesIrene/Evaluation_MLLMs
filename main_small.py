from evaluation import Benckmark
import json 
import pandas as pd
from bert_score import BERTScorer

# Read the propmts from the json file
with open('prompts_small_test.json') as file:
    prompts = json.load(file)
# Read the ground truth from the json file
with open('ground_truth.json') as file:
    gts = json.load(file)
dict_gt = {}
for dict in gts:
    index = dict['index']
    gt = dict['ans_gt']
    dict_gt[index] = gt

# List with the models to test
models = [
    'mlx-community/deepseek-vl2-small-4bit',
    'mlx-community/gemma-3-4b-it-8bit',
    'mlx-community/Qwen2.5-VL-7B-Instruct-8bit',
    'mlx-community/MiniCPM-V-4.6-mxfp8',
    'mlx-community/llava-v1.6-mistral-7b-4bit'
]

# Load BERTScorer only once
bert_scorer = BERTScorer(model_type = 'roberta-large', lang = 'en')

# List to save all the metrics for each image 
total_metrics = []


for dict in prompts:
    index = dict['index']
    prompt = dict['question']
    image = f'/Users/robles/Desktop/practicas/evaluation_mllms/Evaluation_MLLMs/images_small_test/{index}.jpg'
    index_metrics = {}
    for model in models:
        print(f'>>> Index: {index} | Model: {model}')
        eval = Benckmark(model, prompt, 1000, image)
        mlx_model, mlx_processor  = eval.load_model() 
        prediction, time = eval.generate_answer(mlx_model, mlx_processor)
        R1, R2, RL = eval.rouge_metrics(dict_gt[index])
        bertScore = eval.bert_score(dict_gt[index], bert_scorer)
        print(f'---> Prediciton: {prediction}')
        index_metrics[model] = [prediction, time, R1, R2, RL, bertScore]
    total_metrics.append(index_metrics)

# Save all the metrics in a .csv format
columns = ['Index/ Prompt', 'Model', 'Prediction', 'Time of Response', 'R1', 'R2', 'RL', 'BERTScore']
rows = []

# total_metrics = [{model: [prediction , time], model_1, [prediction, time]...}, {model: [prediction , time], model_1, [prediction, time]...}]
#                   index_0                                                       index_1

cont_indexes = 0  
for i in total_metrics:
    # i = {model: [prediction , time], model_1, [prediction, time]...}
    for key, value in i.items():
        row = [cont_indexes, key, value[0], value[1], value[2], value[3], value[4], value[5]]
        rows.append(row)
    cont_indexes += 1

df_eval_mllms = pd.DataFrame(rows, columns = columns)
df_eval_mllms.to_csv('eval_mllms_small_test.csv', index = False)

def count_words(text):
    '''
    Function for counting the words of a prediction
    '''
    return len(str(text).split())
# Add a new column with thw number of words for the prediction
df_eval_mllms['Words Count'] = df_eval_mllms['Prediction'].apply(count_words)
# Calculate metrics for each model 
df_metrics_small = df_eval_mllms.groupby('Model').agg(Model_ID = ('Model', 'first' ), Mean_Time = ('Time of Response', 'mean'), Mean_Words = ('Words Count', 'mean'), R1 = ('R1', 'mean'), R2 = ('R2', 'mean'), RL = ('RL', 'mean'), BERTscore = ('BERTScore', 'mean'))
# Save all in a .csv format 
df_metrics_small.to_csv('metrics_small.csv', index = False)





    



    