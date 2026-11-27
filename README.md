# LLM RLHF & Evaluation Harness

Framework modular en Python para la evaluación sistemática de Grandes Modelos de Lenguaje (LLMs), pruebas adversariales (*Red Teaming*) y curación de datasets para alineación mediante **SFT** y **DPO / RLHF**.

## Estructura del proyecto

- `data/red_teaming_prompts.jsonl`: Prompts adversariales y casos límite (ES/EN).
- `src/judge.py`: Evaluador LLM-as-a-Judge con validación Pydantic.
- `src/metrics.py`: Acuerdo entre anotadores (Cohen's Kappa) y exportador DPO.
- `tests/test_metrics.py`: Tests unitarios con pytest.

## Características principales

- **LLM-as-a-Judge:** Evaluación estructurada mediante rúbricas ponderadas (razonamiento *Chain-of-Thought*, seguimiento de instrucciones, seguridad y veracidad).
- **Red Teaming Suite:** Batería de prompts adversariales para detectar *prompt injections*, alucinaciones y fallos de razonamiento lógico.
- **Métricas de calidad de anotación:** Cálculo de acuerdo entre evaluadores (*Cohen's Kappa*) para auditorías de datasets RLHF.
- **Exportación DPO:** Filtrado por margen de calidad y formateo directo al estándar `prompt / chosen / rejected`.

## Instalación y uso rápido

    pip install -r requirements.txt
    export OPENAI_API_KEY="tu-api-key"
    python src/judge.py --dataset data/red_teaming_prompts.jsonl --model gpt-4o-mini
    python src/metrics.py
    pytest
