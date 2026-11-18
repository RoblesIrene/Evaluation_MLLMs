from src.evaluation import Benckmark
import json 
import pandas as pd
from bert_score import BERTScorer
import torch

# Read the propmts from the json file
path_prompts = '/Users/robles/Desktop/TFG/practicas/evaluation_mllms/Evaluation_MLLMs/src/prompts/prompts_supermarket.json'
path_gt = '/Users/robles/Desktop/TFG/practicas/evaluation_mllms/Evaluation_MLLMs/data/ground_truth_supermarket.json'
with open(path_prompts) as file:
    prompts = json.load(file)
# Read the ground truth from the json file
with open(path_gt) as file:
    gts = json.load(file)
dict_gt = {}
for dict in gts:
    index = dict['index']
    gt = dict['ans_gt']
    dict_gt[index] = gt

# List with the models to test
models = [
    'google/gemma-3-4b-it',
    'xtuner/llava-phi-3-mini-hf',
    'openbmb/MiniCPM-V-4.6',
    'Qwen/Qwen2.5-VL-7B-Instruct'
]

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

# Load BERTScorer only once
bert_scorer = BERTScorer(model_type = 'roberta-large', lang = 'en')

# List to save all the metrics for each image 
total_metrics = []

prompts_small = prompts[:5]

for dict in prompts:
    index = dict['index']
    prompt = dict['question']
    image = f'/Users/robles/Desktop/TFG/practicas/evaluation_mllms/Evaluation_MLLMs/data/images_supermarket/{index}.jpg'
    index_metrics = {}
    for model in models:
        print(f'Index: {index} | Model: {model}')
        eval = Benckmark(model, prompt, 500, image, device)
        model, processor  = eval.load_model() 
        prediction, time = eval.generate_answer(model, processor)
        R1, R2, RL = eval.rouge_metrics(dict_gt[index])
        bertScore = eval.bert_score(dict_gt[index], bert_scorer)
        print(f'\tPrediciton: {prediction}')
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
path_results = '/Users/robles/Desktop/TFG/practicas/evaluation_mllms/Evaluation_MLLMs/results/small_metrics.csv'
df_metrics_small.to_csv(path_results, index = False)





    



    