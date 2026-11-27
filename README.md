# LLM RLHF & Evaluation Harness

Framework modular en Python para la evaluación sistemática de Grandes Modelos de Lenguaje (LLMs), pruebas adversariales (*Red Teaming*) y curación de datasets para alineación mediante **SFT** y **DPO / RLHF**.

## Estructura del proyecto

```text
llm-rlhf-eval-harness/
├── data/
│   └── red_teaming_prompts.jsonl   # Prompts adversariales y casos límite (ES/EN)
├── src/
│   ├── judge.py                    # Evaluador LLM-as-a-Judge con validación Pydantic
│   └── metrics.py                  # Acuerdo entre anotadores (Cohen's Kappa) y exportador DPO
├── tests/
│   └── test_metrics.py             # Tests unitarios con pytest
├── requirements.txt
└── README.md
