# Evaluación de MLLMs pequeños

En este repositorio se ha evaluado la capacidad de diferentes modelos multimodales de código abierto entre 1 y 7 B de parámetros, con el objetivo de guiar a personas invidentes.

Los modelos que se han evaluado son los siguientes.
- **Gemma-3-4b-it** con 4B de parámetros: [enlace](https://huggingface.co/google/gemma-3-4b-it)
- **Llava-phi-3-mini-hf** con 4B de parámetros: [enlace](https://huggingface.co/xtuner/llava-phi-3-mini-hf)
- **MiniCPM-v-4.6** con 3B de parámetros: [enlace](https://huggingface.co/openbmb/MiniCPM-V-4.6)
- **Qwen2.5-VL-7B-Instruct** con 7B de parámetros: [enlace](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) y cuantizado a 8 bits

Para realizar la evaluación, se ha utilizado el benchmark [VIALM](https://github.com/YiyiyiZhao/VIALM) De ahí, se han extraído las imágenes, el ground truth de las respuestas para luego calcular las métricas como ROUGE o BERTScore, o a modo de ejemplo para el few shot prompting.


## Estructura del repositorio

El repositorio contiene cuatro carpetas principales:
- **data** donde se encuentran 100 imágenes de supermercados y 100 de diferentes hogares, más dos .json con las predicciones esperadas para cada imagen.
- **experiments** donde se encuentran los main.py para la ejecucción de diferentes pruebas.
- **results** contiene los .csv correspondientes a los experimentos que se han realizado.
- **src** que contiene los archivos .py donde se ha definido una clase para cargar el modelo, generar la respuesta y calcular las métricas de evaluación, que luego se llamará en el main.py. Además, hay dos carpetas:
    - **models** se divide a su vez en tres carpetas, las dos primeras son modelos que se han ido probando y se descartaron. La carpeta notebooks, contiene un notebook por modelo para comprobar si el modelo funcionaba correctamente antes de incorporarlo en la ejecucción principal.
    - **prompts** donde hay tres archivos .json con los prompts que se le hace al modelo utilizando técnicas de zero shot o few shot prompting.

## Requisitos

- Python 3.10.20
- Mínimo 16 GB de RAM
- GPU
- Algunos modelos requieren aceptar su licencia en Hugging Face

## Instalación

```bash
 git clone https://github.com/RoblesIrene/Evaluation_MLLMs.git
 cd Evaluation_MLLMs
 pip install -r requirements.txt
 ```

## Cómo usarlo

Para ejecutar una prueba siempre hay que hacerlo desde la raíz del proyecto, y se puede ejecutar de la siguiente forma:
```bash 
python -m experiments.main_small_supermarket
``` 
O para macOS usando uv:
```bash 
uv run python -m experiments.main_small_supermarket
```