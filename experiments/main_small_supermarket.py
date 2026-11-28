import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

print('Importando librerías...')
from src.evaluation import Benckmark
import json 
import pandas as pd
from bert_score import BERTScorer
import torch
import gc

print('Leyendo imágenes y prompts...')
# Read the propmts from the json file
path_prompts = 'src/prompts/prompts_supermarket.json'
path_gt = 'data/ground_truth_supermarket.json'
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

print(f'Device: {device}')
# Load BERTScorer only once and in the CPU 
bert_scorer = BERTScorer(model_type = 'roberta-large', lang = 'en', device = 'cpu')

# List to save all the metrics for each image 
total_metrics = []
prompts_small = prompts[:5]

print('Empezando pruebas con modelos...')

for model_path in models:
    first_prompt = prompts_small[0]['question']
    first_image = f'data/images_supermarket/0.jpg'
    loader = Benckmark(model_path, first_prompt, 500, first_image, device)
    model, processor  = loader.load_model() 
    index_metrics = {}

    for dict in prompts_small:
        index = dict['index']
        prompt = dict['question']
        image = f'data/images_supermarket/{index}.jpg'
        print(f'Index: {index} | Model: {model_path}')
        eval_obj = Benckmark(model_path, prompt, 500, image, device)
        prediction, time = eval_obj.generate_answer(model, processor)
        R1, R2, RL = eval_obj.rouge_metrics(dict_gt[index])
        bertScore = eval_obj.bert_score(dict_gt[index], bert_scorer)
        print(f'\tPrediciton: {prediction}')
        total_metrics.append([index, model_path, prediction, time, R1, R2, RL, bertScore])

        # Clean cache for each image
        if device.type == 'mps':
            torch.mps.empty_cache()
        else:
            torch.cuda.empty_cache()

    # Destroy the model before load the next one in order to avoid GPS backend out of memory
    del model, processor, loader, eval_obj
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    else:
        torch.cuda.empty_cache()

# Save all the metrics in a .csv format
columns = ['Index/ Prompt', 'Model', 'Prediction', 'Time of Response', 'R1', 'R2', 'RL', 'BERTScore']

df_eval_mllms = pd.DataFrame(total_metrics, columns = columns)
df_eval_mllms.to_csv('results/small_test_predictions.csv', index = False)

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
path_results = 'results/small_metrics.csv'
df_metrics_small.to_csv(path_results, index = False)





    



    