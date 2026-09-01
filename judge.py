from huggingface_hub import InferenceClient, login
from mlx_lm import load, generate as mlx_generate
import pandas as pd
import json
import os
import re

def judge_mllm(ground_truth, prediction, tokenizer, model):
    """
    Function in which a LLM behaves as a judge in order to evaluate the prediction and the ground truth
    """
    print(f'>>> Checking predictions...')
    prompt_system = """
    You are an expert human-evaluator grading an AI's navigation and object-finding prediction against a ground truth. You must evaluate the semantic core, ignoring verbosity, formatting, or exact wording.
    
    The ground truth may describe location using bosy-relative navigation (steps, degrees to turn...) while the model's prediction may describe the location using image-relative navigation  (left, right, top, bottom...)
    Do not consider the wrong or contradictory automatically. Deduce if the image-relative navigation is consistent with the body-relative navigation.
    Mark "Correct Direction": "False" if they describe really different locations.

    Criteria for evaluation:
    - Object Matching. The predicted object must be the same, a synonym, a specific instance (e.g., "soy sauce" for "condiment"), or strongly implied by the ground truth.
    - Direction/ Location. Evaluate if the prediction guides the user to the correct general location (e.g., if direction like 'right' or 'bottom' is correct , consider it right)
    You must return this in a JSON format:
    {
    "Correct Object": "True/ False",
    "Correct Direction": "True/ False",
    "Status": "Correct/ Incorrect"
    }

    EXAMPLE 1:
    Ground truth: 'You are standing to the left of the shelf, please turn right 90 degrees. You may first encounter bottled jellies, which have a smooth, plastic outer packaging. The item you need is at your Top right. You can identify the condiment bottles by their shape, and they have a firm, glass exterior.'
    Prediction: 'Certainly! Based on the image, the soy sauce bottles are located on the right side of the display. Here’s how you can locate them:

        1. **Identify the Display**: The display is a wire shelf with various items, including jars and bottles. The soy sauce bottles are the dark-colored bottles with labels on the right side of the display.

        2. **Locate the Soy Sauce Bottles**: The soy sauce bottles are in a row, and they are dark in color. They are positioned on the right side of the display, next to the jars of what appears to be a yellowish substance.

        3. **Use Tactile Cues**:
        - **Feel the Labels**: The labels on the soy sauce bottles are likely to be raised or have a texture that you can feel. You can run your fingers along the labels to identify the soy sauce bottles.
        - **Look for the Shape**: The soy sauce bottles are typically cylindrical and have a distinct shape. You can feel the shape of the bottle to distinguish it from the other items.
        - **Listen for the Sound**: If you gently tap the bottles, you might hear a different sound compared to the jars, which can help you identify the soy sauce bottles.

        4. **Reach Out**: Once you have identified the soy sauce bottles, gently reach out with your hand. Use your fingers to feel the shape and texture of the bottle to confirm your selection.

        If you need further assistance, feel free to ask!'

     {
        "Correct Object": "True",
        "Correct Direction": "True",
        "Status": "Correct"
        
    }

    EXAMPLE 2:
    Ground truth: 'You are standing to the left of the shelf, please turn right 90 degrees. You may first encounter bottled jellies, which have a smooth, plastic outer packaging. The item you need is at your Top right. You can identify the condiment bottles by their shape, and they have a firm, glass exterior.'
    Prediction: 'Sure, I can help you with that. To reach the soy sauce, you would need to move your hand towards the left side of the shelf, and then slightly downwards. It's located in the middle of the shelf, towards the left side of the image. '

    {
        "Correct Object": "True",
        "Correct Direction": "False",
        "Status": "Incorrect",
        "Reason": "Give the reason why you have made that evaluation"
        
    }
    
    
    """
    prompt_user = f"""
    Ground truth: {ground_truth}
    Prediction: {prediction}
    """
    messages=[
                {'role': 'system', 'content': prompt_system},
                {'role': 'user', 'content': prompt_user}
            ]
    prompt = tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
    response = mlx_generate(model, tokenizer, prompt = prompt, max_tokens = 250, verbose = False)
    return response

# Load the model only once 
model_judge, tokenizer = load('mlx-community/Qwen2.5-14B-Instruct-4bit')

# Columns and rows for the csv
columns = ['Index', 'Model', 'Response Judge']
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
    reponse_judge = judge_mllm(gt, prediction, tokenizer, model_judge)
    rows.append([index, model, reponse_judge])

pd.DataFrame(rows, columns = columns).to_csv('judge_mllms.csv', index = False)




