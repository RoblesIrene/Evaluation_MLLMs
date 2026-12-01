from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
import time 
from rouge_score import rouge_scorer
import numpy as np
import torch 
from PIL import Image
import json 
from transformers import AutoProcessor, Gemma3ForConditionalGeneration, LlavaForConditionalGeneration, AutoModelForImageTextToText, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig


# Class for checking if the model sees the image
class ImageNotDetected(Exception):
    'The model is not receiving the image'
    pass


class Benckmark:


    def __init__(self, model, propmt, max_tokens, image, device):
        '''
        Args:
            model: The language model
            propmt: User request 
            max_tokens: Maximum tokens to generate
            image: Image's path that represents the current view of the user
            device: mps or cuda
            time: Model's response time
            prediction: Model's prediction to the propmt
        '''
        self.model = model
        self.prompt = propmt
        self.max_tokens = max_tokens
        self.image = image
        self.device = device 
        self.time = None
        self.prediction = None

    def load_model(self): 
        '''
        Load the model attending the device and the corresponding model
        '''
        MODEL_ID = self.model

        # Gemma 
        if MODEL_ID == 'google/gemma-3-4b-it':
            model = Gemma3ForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype = torch.bfloat16, device_map = self.device).eval()
            processor = AutoProcessor.from_pretrained(MODEL_ID)
        # Llava
        elif MODEL_ID == 'xtuner/llava-phi-3-mini-hf':
            model =  LlavaForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype = torch.float16, low_cpu_mem_usage = True).to(self.device)
            processor = AutoProcessor.from_pretrained(MODEL_ID, patch_size = model.config.vision_config.patch_size, vision_feature_select_strategy = model.config.vision_feature_select_strategy, num_additional_image_tokens = 1)
        # MiniCPM
        elif MODEL_ID == 'openbmb/MiniCPM-V-4.6':
            model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype = torch.bfloat16, device_map = self.device)
            processor = AutoProcessor.from_pretrained(MODEL_ID)
        # Qwen 2.5 (quantized 8 bits)
        else:
            if self.device.type == 'cuda':
                MODEL_ID = 'Qwen/Qwen2.5-VL-7B-Instruct'
                bnb_config = BitsAndBytesConfig(load_in_8bit = True)
                
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, quantization_congif = bnb_config, torch_type = 'auto', device_map = 'auto')
                processor = AutoProcessor.from_pretrained(MODEL_ID)

            elif self.device.type == 'mps':
                MODEL_ID = 'mlx-community/Qwen2.5-VL-7B-Instruct-8bit'
                model, processor = load(MODEL_ID)

            else:
                raise RuntimeError(f'Device not supported')
        

        return model, processor


    def generate_answer(self, model, processor): 
        '''
        Generate an answer given the prompt and the image

        Args:
            model: The model loaded 
            processor: The tokenizer
        
        '''
        # Read the propmts from the json file
        path_prompts = 'src/prompts/prompts_few_home.json'
        with open(path_prompts) as file:
            prompts = json.load(file)
        system = prompts[0]['instruction']
        img0 = prompts[0]['examples'][0]['image']
        prompt0 = prompts[0]['examples'][0]['user']
        gt0 = prompts[0]['examples'][0]['answer']
        img1 = prompts[0]['examples'][1]['image']
        prompt1 = prompts[0]['examples'][1]['user']
        gt1 = prompts[0]['examples'][1]['answer']
        img2 = prompts[0]['examples'][2]['image']
        prompt2 = prompts[0]['examples'][2]['user']
        gt2 = prompts[0]['examples'][2]['answer']

        #  Chat template for Gemma and MiniCPM
        if self.model == 'google/gemma-3-4b-it' or self.model == 'openbmb/MiniCPM-V-4.6':
            start_time = time.time()
            messages = [
                                {'role': 'system', 'content': 'You are a helpful AI assistant. ' + system},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': img0},
                                    {'type': 'text', 'text': prompt0}
                                ]
                                },
                                {'role': 'assistant', 'content': gt0},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': img1},
                                    {'type': 'text', 'text': prompt1}
                                ]
                                },
                                {'role': 'assistant', 'content': gt1},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': img2},
                                    {'type': 'text', 'text': prompt2}
                                ]
                                },
                                {'role': 'assistant', 'content': gt2},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': self.image},
                                    {'type': 'text', 'text': self.prompt}
                                ]
                                }
                            ]
            inputs = processor.apply_chat_template(messages, tokenize = True, add_generation_prompt = True, return_dict = True, return_tensors = 'pt').to(model.device, dtype = torch.bfloat16)
            input_len = inputs['input_ids'].shape[-1]
            with torch.inference_mode():
                response = model.generate(**inputs, max_new_tokens = self.max_tokens, do_sample = False)
                response = response[0][input_len:]
            prediction = processor.decode(response, skip_special_tokens = True)
            end_time = time.time()
            self.time = end_time - start_time
            self.prediction = prediction

        # Chat template for Qwen 2.5
        else:
            # Set min_pixels and max_pixels
            processor.image_processor.max_pixels = 1280*28*28
            processor.image_processor.min_pixels = 256*28*28
            messages = [
                                {'role': 'system', 'content': 'You are a helpful AI assistant. ' + system},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': img0},
                                    {'type': 'text', 'text': prompt0}
                                ]
                                },
                                {'role': 'assistant', 'content': gt0},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': img1},
                                    {'type': 'text', 'text': prompt1}
                                ]
                                },
                                {'role': 'assitant', 'content': gt1},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': img2},
                                    {'type': 'text', 'text': prompt2}
                                ]
                                },
                                {'role': 'assistant', 'content': gt2},
                                {'role': 'user', 'content':[
                                    {'type': 'image', 'image': self.image},
                                    {'type': 'text', 'text': self.prompt}
                                ]
                                }
                            ]
            if self.device.type == 'mps':
                start_time = time.time()
                formatted_prompt = processor.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
                response = generate(model, processor, prompt = formatted_prompt, image = [img0, img1, img2, self.image], max_tokens = self.max_tokens, verbose = False)
                end_time = time.time()
                self.time = end_time - start_time
                self.prediction = response.text

            else:
                start_time = time.time()
                formatted_prompt = processor.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
                inputs = processor(text = [formatted_prompt], images = [img0, img1, img2, self.image], padding = True, return_tensors = 'pt',)
                inputs = inputs.to(self.device)
                generated_ids = model.generate(**inputs, max_new_tokens = self.max_tokens)
                generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
                prediction = processor.batch_decode (generated_ids_trimmed, skip_special_tokens = True, clean_up_tokenization_spaces = False)
                end_time = time.time()
                self.time = end_time - start_time
                self.prediction = prediction
            
        return self.prediction, self.time

    def rouge_metrics(self, ans_gt):
        '''
        Calculate the ROUGE metric in order to measure strict ground truth against the model's prediction

        Returns:
            RG_1: Measures the number of the matching n_grams (1 gram) between the model's generated text and the ground truth
            RG_2: Measures the number of the matching n_grams (2 grams) between the model's generated text and the ground truth
            RG_L: Measures the longest common subsequence between the model's output and thr ground truth that both share
        '''
        candidate = self.prediction
        reference = ans_gt
        # Calculate the scores for rouge 1, 2 and L
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer = True)
        scores = scorer.score(reference, candidate)
        RG_1 = scores['rouge1'][2]
        RG_2 = scores['rouge2'][2]
        RG_L = scores['rougeL'][2]
        return RG_1, RG_2, RG_L

    def bert_score(self, ans_gt, scorer):
        '''
        Calculate the BERT score in order to measure semantic-level metrics betwen the ground truth and the model's prediction
        '''
        reference = ans_gt
        candidate = self.prediction
        precision, recall, f1 = scorer.score([candidate], [reference])
        return f1.item()

        
        