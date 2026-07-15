from evaluation import Benckmark
import json 
import pandas as pd

# Read the propmts from the json file
with open('prompts.json') as file:
    prompts = json.load(file)

# List with the models to test
models = [
    'mlx-community/Qwen2.5-VL-7B-Instruct-8bit',
    'mlx-community/Phi-3.5-vision-instruct-8bit',
    'mlx-community/MiniCPM-V-4.6-mxfp8',
    'mlx-community/llava-v1.6-mistral-7b-4bit',
    'mlx-community/Llama-3.2-11B-Vision-Instruct-8bit',
    'vikhyatk/moondream2'
]

# List to save all the metrics for each image 
total_metrics = []


for dict in prompts:
    index = dict['index']
    prompt = dict['question']
    image = f'/Users/robles/Desktop/practicas/evaluation_mllms/Evaluation_MLLMs/images_supermarket/{index}.jpg'
    index_metrics = {}
    for model in models:
        eval = Benckmark(model, prompt, 500, image)
        mlx_model, mlx_processor, config  = eval.load_model()
        prediction, time = eval.generate_answer(mlx_model, mlx_processor, config)
        index_metrics[model] = [prediction, time]
    total_metrics.append(index_metrics)

# Save all the metrics in a .csv format
columns = ['Index/ Prompt', 'Model', 'Prediction', 'Time of Response']
rows = []


# total_metrics = [{model: [prediction , time], model_1, [prediction, time]...}, {model: [prediction , time], model_1, [prediction, time]...}]
#                   index_0                                                       index_1

cont_indexes = 0  
for i in total_metrics:
    # i = {model: [prediction , time], model_1, [prediction, time]...}
    for key, value in i.items():
        row = [cont_indexes, key, value[0], value[1]]
        rows.append(row)
    cont_indexes += 1

df_eval_mllms = pd.DataFrame(rows, columns = columns)
df_eval_mllms.to_csv('eval_mllms', index = False)





    



    