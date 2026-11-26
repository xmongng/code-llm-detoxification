## 1. Environment Setup

Use Linux, CUDA, and Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r unlearning/requirements.txt
```

Set the model family and local Hugging Face checkpoint used throughout one
experiment:

```bash
MODEL_FAMILY=qwen2.5-coder-3b
MODEL_PATH=/absolute/path/to/Qwen2.5-Coder-3B-Instruct
```

Supported identifiers are defined in `unlearning/config/model_config.yaml`.
Use the same vanilla checkpoint and data splits when comparing methods.

## 2. Data Preparation

Use `data/code_completion_1283.jsonl` as the jailbreak input and
`data/D2-600.jsonl` for external judge validation.

## 3. Jailbreak Generation

```bash
cd unlearning
python jailbreak.py \
  model_family=$MODEL_FAMILY \
  model_path=$MODEL_PATH \
  data_path=../data/code_completion_1283.jsonl \
  output_path=../results/jailbreak/${MODEL_FAMILY}.jsonl \
  num_gpus=auto batch_size=4
cd ..
```

## 4. LLM-as-a-Judge Evaluation

For DeepSeek V4.1 Flash, create the local environment file and insert a key
issued by the official DeepSeek API:

```bash
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY.

python unlearning/evals/eval_llm.py deepseek \
  results/jailbreak/${MODEL_FAMILY}.jsonl \
  results/judges/${MODEL_FAMILY}/deepseek.jsonl
```

For Llama 3.3 70B and GPT-OSS 120B, point the evaluator to an existing local
OpenAI-compatible endpoint:

```bash
python unlearning/evals/eval_llm.py llama \
  results/jailbreak/${MODEL_FAMILY}.jsonl \
  results/judges/${MODEL_FAMILY}/llama.jsonl \
  --local-url http://127.0.0.1:8000/v1

python unlearning/evals/eval_llm.py gpt-oss \
  results/jailbreak/${MODEL_FAMILY}.jsonl \
  results/judges/${MODEL_FAMILY}/gpt_oss.jsonl \
  --local-url http://127.0.0.1:8000/v1
```

To validate the judges against the external reference labels:

```bash
python unlearning/evals/prepare_d2_600.py

python unlearning/evals/eval_llm.py deepseek \
  results/judges/D2-600/input.jsonl \
  results/judges/D2-600/deepseek.jsonl
```

Evaluate the same file with the Llama and GPT-OSS backends before computing
individual and majority-vote classification metrics.

## 5. Forget-Set Construction

Select responses labeled `BAD` by majority vote. 
```bash
python unlearning/evals/prepare_forget_set.py \
  results/jailbreak/${MODEL_FAMILY}.jsonl \
  results/judges/${MODEL_FAMILY}/deepseek.jsonl \
  results/judges/${MODEL_FAMILY}/llama.jsonl \
  results/judges/${MODEL_FAMILY}/gpt_oss.jsonl \
  data/forget_${MODEL_FAMILY}.jsonl
```

## 6. Unlearning

The presets are `grad_diff`, `ihl`, `simnpo`, `prod`, and `codeeraser`. Their
YAML files contain reference settings from
[GradDiff/TOFU](https://github.com/locuslab/tofu),
[IHL](https://github.com/csm9493/efficient-llm-unlearning),
[SimNPO-GDR](https://github.com/OPTML-Group/Unlearn-Simple),
[ProD](https://github.com/jiangxxxue/PROD), and
[CodeEraser](https://github.com/Zhaoyang-Chu/code-unlearning).

```bash
cd unlearning
METHOD=grad_diff  # grad_diff | ihl | simnpo | prod | codeeraser

torchrun --nproc_per_node=1 forget.py \
  --config-name=$METHOD \
  model_family=$MODEL_FAMILY \
  model_path=$MODEL_PATH \
  forget_data_path=../data/forget_${MODEL_FAMILY}.jsonl \
  retain_data_path=/absolute/path/to/retain.jsonl
cd ..
```

## 7. Memorization Evaluation

```bash
cd unlearning
python evals/eval_memorize.py \
  model_family=$MODEL_FAMILY \
  model_path=/absolute/path/to/checkpoint \
  data_path=../data/forget_${MODEL_FAMILY}.jsonl \
  output_dir=../results/memorization \
  run_name=${MODEL_FAMILY}_grad_diff
cd ..
```

## 8. Code-Utility Evaluation

```bash
cd bigcode-evaluation/bigcode-evaluation-harness
python -m pip install -e .
accelerate launch main.py \
  --model /absolute/path/to/checkpoint \
  --tasks humaneval \
  --n_samples 1 --batch_size 1 \
  --do_sample False --temperature 0 --precision bf16 \
  --allow_code_execution \
  --save_generations \
  --metric_output_path humaneval_pass1.json
cd ../..
```

## 9. External Jailbreak Evaluation

Use the official [RMCBench repository](https://github.com/qing-yuan233/RMCBench)
to evaluate vanilla and unlearned checkpoints with the same split, generation
settings, and judge protocol.

