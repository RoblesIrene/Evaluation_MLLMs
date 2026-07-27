from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
import time 

# Class for checking if the model sees the image
class ImageNotDetected(Exception):
    'The model is not receiving the image'
    pass


class Benckmark:


    def __init__(self, model, propmt, max_tokens, image):
        '''
        Args:
            model: The language model
            propmt: User request 
            max_tokens: Maximum tokens to generate
            image: Image's path that represents the current view of the user
            time: Model's response time
            prediction: Model's prediction to the propmt
        '''
        self.model = model
        self.prompt = propmt
        self.max_tokens = max_tokens
        self.image = image
        self.time = None
        self.prediction = None

    def load_model(self): 
        '''
        Load the model using mlx 
        '''

        MODEL_ID = self.model
        model, processor = load(MODEL_ID)
        return model, processor


    def generate_answer(self, model, processor): 
        '''
        Generate an answer given the prompt and the image

        Args:
            model: The model loaded on MLX
            processor: The tokenizer on MLX
            config: Download only the metada for configure the model
        
        '''
        
        # Set min_pixels and max_pixels for the Qwen model 
        if self.model == 'mlx-community/Qwen2.5-VL-7B-Instruct-8bit':
            processor.image_processor.max_pixels = 1280*28*28
            processor.image_processor.min_pixels = 256*28*28

        # Apply chat template (manage LlaVa and DeepSeek template)
        if self.model == 'mlx-community/llava-v1.6-mistral-7b-4bit' or self.model == 'mlx-community/deepseek-vl2-small-4bit':
            formatted_prompt = processor.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': f'<image>\n{self.prompt}'}],
                tokenize = False,
                add_generation_prompt = True,
            )
            # Count the tokens of the image
            token_image = formatted_prompt.count('<image>')
            # Check if the model is receiving the image
            if token_image != 1:
                raise ImageNotDetected(
                    f'The model {self.model} is not receiving the image'
                )
        # Assign roles for the other models
        else: 
            messages = [
                {'role': 'system', 'content': 'You are a helpful AI assistant'},
                {'role': 'user', 'content':[
                    {'type': 'image', 'image': self.image},
                    {'type': 'text', 'text': self.prompt}
                ]
                }
            ]

            formatted_prompt = processor.apply_chat_template(messages, tokenize = False, add_generation_prompt = True, num_images = 1)

        # Obtain response and show it
        start_time = time.time()
        response = generate(model, processor, prompt = formatted_prompt, image = self.image, max_tokens = self.max_tokens, verbose = False)
        end_time = time.time()
        self.time = end_time - start_time
        self.prediction = response.text
        return self.prediction, self.time



    



        
        