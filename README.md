# Evaluación de MLLMs pequeños

En este repositorio se ha evaluado la capacidad de diferentes modelos multimodales de código abierto entre 1 y 7 B de parámetros, con el objetivo de guiar a personas invidentes.

Los modelos que se han evaluado son los siguientes.
- **Gemma-3-4b-it** con 4B de parámetros (https://huggingface.co/google/gemma-3-4b-it)
- **Llava-phi-3mini-hf** con 4B de parámetros (https://huggingface.co/xtuner/llava-phi-3-mini-hf)
- **MiniCPM-v-4.6** con 3B de parámetros (https://huggingface.co/openbmb/MiniCPM-V-4.6)
- **Qwen2.5-7B-Instruct** con 7B de parámetros (https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) y cuantizado a 8 bits

Para realizar la evaluación, se ha utilizado el benchmark VIALM (https://github.com/YiyiyiZhao/VIALM) De ahí, se han extraído las imágenes, el ground truth de las repsuestas para luego calcular las métricas como ROUGUE o BERTScore, o a modo de ejemplo para el few shot prompting.

