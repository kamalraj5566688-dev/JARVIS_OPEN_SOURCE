"""
train_jarvis.py
================
OpenJarvis Local Training & Fine-Tuning Pipeline for J.A.R.V.I.S.
Supports:
  1. Synthetic + Trace Dataset Generation (--generate)
  2. QLoRA / PEFT 4-bit Adapter Fine-Tuning for RTX 3050 4GB GPU (--train)
  3. Ollama Modelfile Compilation & Deployment (--deploy)

Usage:
  python train_jarvis.py --generate     # Creates training dataset from traces + Jarvis corpus
  python train_jarvis.py --train        # Runs LoRA training on the dataset
  python train_jarvis.py --deploy       # Compiles trained model into Ollama
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from jarvis.paths import root
from jarvis.trace_logger import TraceLogger

DATASET_FILE = root('dataset_jarvis_sft.json')
OUTPUT_DIR = root('jarvis_lora_adapter')

# ----------------- Curated JARVIS Instruction Corpus -----------------
BOOTSTRAP_JARVIS_CORPUS = [
    # System Diagnostics
    {
        'input': 'Jarvis, what is our current system status?',
        'tool': 'system_status',
        'args': {},
        'response': 'Pulling telemetry now, sir. All core diagnostics incoming.',
    },
    {
        'input': 'Check CPU, RAM and battery health.',
        'tool': 'system_status',
        'args': {},
        'response': 'Reading hardware sensors now, sir.',
    },
    {
        'input': 'How much battery is remaining?',
        'tool': 'system_status',
        'args': {},
        'response': 'Checking current power reserves, sir.',
    },
    # App Launches
    {
        'input': 'Jarvis, launch VS Code.',
        'tool': 'launch_app',
        'args': {'app_target': 'vscode'},
        'response': 'Right away, sir. Launching Visual Studio Code.',
    },
    {
        'input': 'Open the terminal.',
        'tool': 'launch_app',
        'args': {'app_target': 'terminal'},
        'response': 'Opening Windows Terminal immediately, sir.',
    },
    {
        'input': 'Open Google Chrome.',
        'tool': 'launch_app',
        'args': {'app_target': 'chrome'},
        'response': 'Opening Chrome browser for you now, sir.',
    },
    {
        'input': 'Start Spotify.',
        'tool': 'launch_app',
        'args': {'app_target': 'spotify'},
        'response': 'Starting Spotify, sir.',
    },
    {
        'input': 'Open Task Manager.',
        'tool': 'launch_app',
        'args': {'app_target': 'task manager'},
        'response': 'Bringing up the Task Manager, sir.',
    },
    # Window & System Controls
    {
        'input': 'Jarvis, minimize all windows.',
        'tool': 'window_management',
        'args': {'action': 'desktop'},
        'response': 'Clearing the desktop view immediately, sir.',
    },
    {
        'input': 'Lock the workstation.',
        'tool': 'window_management',
        'args': {'action': 'lock'},
        'response': 'Locking workstation protocols now, sir. Have a safe journey.',
    },
    {
        'input': 'Close this window.',
        'tool': 'window_management',
        'args': {'action': 'close'},
        'response': 'Terminating the active window, sir.',
    },
    {
        'input': 'Switch windows.',
        'tool': 'window_management',
        'args': {'action': 'switch'},
        'response': 'Switching window context, sir.',
    },
    # Audio & Media Controls
    {
        'input': 'Jarvis, turn up the volume.',
        'tool': 'media_control',
        'args': {'action': 'up'},
        'response': 'Increasing audio master volume, sir.',
    },
    {
        'input': 'Mute the audio.',
        'tool': 'media_control',
        'args': {'action': 'mute'},
        'response': 'Audio output muted, sir.',
    },
    {
        'input': 'Pause the music.',
        'tool': 'media_control',
        'args': {'action': 'play/pause'},
        'response': 'Media playback paused, sir.',
    },
    # Web & Information
    {
        'input': 'Jarvis, search for latest developments in artificial intelligence.',
        'tool': 'search_web',
        'args': {'query': 'latest developments in artificial intelligence'},
        'response': 'Initiating search query on artificial intelligence, sir.',
    },
    {
        'input': 'Open YouTube.',
        'tool': 'open_site',
        'args': {'target': 'youtube'},
        'response': 'Opening YouTube right away, sir.',
    },
    {
        'input': 'Open GitHub.',
        'tool': 'open_site',
        'args': {'target': 'github'},
        'response': 'Navigating to GitHub repository dashboard, sir.',
    },
    # Memory Management
    {
        'input': 'Jarvis, remember that my main codebase is in D drive VOICE ASS.',
        'tool': 'remember_fact',
        'args': {'fact_key': 'main_project', 'fact_value': 'D:/VOICE ASS'},
        'response': 'Committed to permanent long-term memory, sir.',
    },
    # Work Presets / Macros
    {
        'input': 'Activate coding mode.',
        'tool': 'run_macro',
        'args': {'mode_name': 'coding'},
        'response': 'Coding mode initiated, sir. Visual Studio Code, Terminal, and GitHub are ready.',
    },
    {
        'input': 'Take a screenshot of the screen.',
        'tool': 'take_screenshot',
        'args': {},
        'response': 'Capturing display buffer to desktop now, sir.',
    },
    # General Jarvis Personality & Banter
    {
        'input': 'Jarvis, are you online?',
        'tool': None,
        'args': {},
        'response': 'Online and fully operational, sir. Standing by for your instructions.',
    },
    {
        'input': 'Good morning, Jarvis.',
        'tool': None,
        'args': {},
        'response': 'Good morning, sir. All core subsystems are operating within nominal parameters.',
    },
    {
        'input': 'Who are you?',
        'tool': None,
        'args': {},
        'response': 'I am J.A.R.V.I.S., your dedicated personal desktop intelligence, sir.',
    },
    {
        'input': 'Thank you, Jarvis.',
        'tool': None,
        'args': {},
        'response': 'Always a pleasure to be of service, sir.',
    },
]


def generate_training_dataset(output_path: str = DATASET_FILE) -> int:
    """
    Combines the curated JARVIS corpus with live interaction traces
    to build the unified training dataset.
    """
    print('[1/3] Gathering real interaction traces...')
    logger = TraceLogger()
    real_traces = logger.load_traces()
    print(f'      Found {len(real_traces)} live interaction traces.')

    system_instruction = (
        'You are J.A.R.V.I.S., a hyper-competent British desktop AI assistant. '
        'Trigger matching tools when instructed and speak in crisp, 1-2 sentence spoken answers.'
    )

    dataset: list[dict[str, str]] = []

    # 1. Add curated bootstrap corpus
    for item in BOOTSTRAP_JARVIS_CORPUS:
        if item.get('tool'):
            output = f"<tool_call>\n{{\"name\": \"{item['tool']}\", \"arguments\": {json.dumps(item['args'])}}}\n</tool_call>"
        else:
            output = item['response']

        dataset.append(
            {'instruction': system_instruction, 'input': item['input'], 'output': output}
        )

    # 2. Add live user interaction traces
    for t in real_traces:
        if not t.get('user_query') or not t.get('success', True):
            continue
        tool = t.get('tool_called')
        if tool:
            output = f"<tool_call>\n{{\"name\": \"{tool}\", \"arguments\": {json.dumps(t.get('tool_args', {}))}}}\n</tool_call>"
        else:
            output = t.get('assistant_response', '')

        dataset.append(
            {'instruction': system_instruction, 'input': t['user_query'], 'output': output}
        )

    # Write dataset to disk
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"[2/3] Successfully compiled {len(dataset)} training examples into '{output_path}'.")
    return len(dataset)


def train_qlora_adapter(
    dataset_path: str = DATASET_FILE,
    base_model_name: str = 'Qwen/Qwen2.5-1.5B-Instruct',
    output_dir: str = OUTPUT_DIR,
    epochs: int = 3,
    batch_size: int = 1,
    learning_rate: float = 2e-4,
):
    """
    Fine-tunes a LoRA adapter using PyTorch and HuggingFace PEFT.
    Optimized for NVIDIA RTX 3050 Laptop GPU (4 GB VRAM).
    """
    print('\n=======================================================')
    print(' J.A.R.V.I.S. QLoRA Training Pipeline (OpenJarvis Engine)')
    print(' Target Hardware: NVIDIA RTX 3050 (4GB VRAM)')
    print(f' Base Model: {base_model_name}')
    print(' NOTE: fp16 precision (~3 GB VRAM for base model). On a 4 GB VRAM card,')
    print('       ensure no other GPU-heavy applications are running to avoid OOM.')
    print('=======================================================\n')

    if not os.path.exists(dataset_path):
        print(f"[!] Dataset '{dataset_path}' not found. Generating now...")
        generate_training_dataset(dataset_path)

    try:
        import torch  # type: ignore
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as e:
        print(f'\n[!] Missing fine-tuning dependencies: {e}')
        print('[!] To install training packages for your environment, run:')
        print('    pip install peft transformers datasets accelerate bitsandbytes\n')
        print(
            '[*] Note: In the meantime, your assistant is fully powered by Ollama + Modelfile + Persistent Memory!'
        )
        return False

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[+] Compute Device: {device.upper()}')
    if device == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f'[+] GPU Detected: {gpu_name} ({gpu_vram:.1f} GB VRAM)')

    # Clean stale locks from previous interrupted downloads to allow seamless resume
    try:
        lock_dir = os.path.expanduser('~/.cache/huggingface/hub/.locks')
        if os.path.exists(lock_dir):
            for root, _, files in os.walk(lock_dir):
                for f in files:
                    if 'Qwen' in root or 'Qwen' in f:
                        try:
                            os.remove(os.path.join(root, f))
                        except Exception:
                            pass
    except Exception:
        pass

    print(f'[+] Loading Tokenizer & Model: {base_model_name} (checking local cache first)...')
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, trust_remote_code=True, local_files_only=True
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load in 4-bit / fp16 for RTX 3050 4GB memory safety
    torch_dtype = torch.float16 if device == 'cuda' else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            device_map='auto' if device == 'cuda' else None,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch_dtype,
            device_map='auto' if device == 'cuda' else None,
            trust_remote_code=True,
        )

    # Continual Learning: Load existing adapter if available, otherwise initialize new LoRA
    existing_adapter_file = os.path.join(output_dir, 'adapter_model.safetensors')
    if os.path.exists(existing_adapter_file):
        print(f"[+] Found existing trained adapter in '{output_dir}'.")
        print('[+] Loading existing adapter for incremental continual learning...')
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(model, output_dir, is_trainable=True)
    else:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=['q_proj', 'v_proj', 'k_proj', 'o_proj'],
        )
        model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Load and format dataset
    with open(dataset_path, encoding='utf-8') as f:
        raw_data = json.load(f)

    def format_sample(item):
        prompt = f"<|im_start|>system\n{item['instruction']}<|im_end|>\n<|im_start|>user\n{item['input']}<|im_end|>\n<|im_start|>assistant\n{item['output']}<|im_end|>"
        return tokenizer(prompt, truncation=True, max_length=512, padding='max_length')

    # Simple tokenized dataset
    tokenized_samples = [format_sample(item) for item in raw_data]

    class DictDataset(torch.utils.data.Dataset):
        def __init__(self, samples):
            self.samples = samples

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            item = self.samples[idx]
            return {
                'input_ids': torch.tensor(item['input_ids'], dtype=torch.long),
                'attention_mask': torch.tensor(item['attention_mask'], dtype=torch.long),
                'labels': torch.tensor(item['input_ids'], dtype=torch.long),
            }

    train_dataset = DictDataset(tokenized_samples)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        fp16=(device == 'cuda'),
        logging_steps=5,
        save_strategy='epoch',
        report_to='none',
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)

    print('\n[+] Commencing LoRA adapter training...')
    trainer.train()

    print(f"\n[+] Training complete! Saving adapter to '{output_dir}'...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[+] J.A.R.V.I.S. adapter successfully created in '{output_dir}'!")
    return True


def build_modelfile_with_adapter(base_text: str, adapter_path: str) -> str:
    """
    Returns modelfile text with an ADAPTER directive inserted after the FROM line.

    Ollama resolves relative paths against the process working directory, so the
    adapter path is normalised to an absolute POSIX path to stay valid on Windows.
    """
    lines = base_text.splitlines()
    out: list[str] = []
    inserted = False
    for line in lines:
        out.append(line)
        if not inserted and line.strip().upper().startswith('FROM '):
            out.append(f'ADAPTER {Path(adapter_path).resolve().as_posix()}')
            inserted = True
    if not inserted:
        raise ValueError('Modelfile contains no FROM directive; cannot attach an adapter.')
    return '\n'.join(out) + '\n'


def _verify_adapter_in_model(model_name: str) -> bool:
    """Confirms Ollama stored the adapter by inspecting the compiled modelfile."""
    try:
        res = subprocess.run(
            ['ollama', 'show', model_name, '--modelfile'],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return False
    return res.returncode == 0 and 'ADAPTER' in (res.stdout or '').upper()


def deploy_to_ollama(model_name: str = 'jarvis', adapter_dir: str = OUTPUT_DIR) -> bool:
    """
    Compiles the trained adapter into Ollama.

    Fails loudly when the adapter is missing, so a training cycle can never
    report success while deploying an unchanged base model.
    """
    base_modelfile = root('jarvis.modelfile')
    if not os.path.exists(base_modelfile):
        print(f"[!] Modelfile '{base_modelfile}' does not exist.")
        return False

    adapter_file = os.path.join(adapter_dir, 'adapter_model.safetensors')
    if not os.path.exists(adapter_file):
        print(f"[!] No trained adapter found at '{adapter_file}'.")
        print('[!] Refusing to deploy an unchanged base model as a successful cycle.')
        return False

    with open(base_modelfile, encoding='utf-8') as f:
        base_text = f.read()

    try:
        modelfile_text = build_modelfile_with_adapter(base_text, adapter_dir)
    except ValueError as e:
        print(f'[!] {e}')
        return False

    tmp_path = ''
    try:
        with tempfile.NamedTemporaryFile(
            'w', suffix='.modelfile', delete=False, encoding='utf-8'
        ) as tmp:
            tmp.write(modelfile_text)
            tmp_path = tmp.name

        print(f"[Ollama] Compiling model '{model_name}' with adapter '{adapter_dir}'...")
        res = subprocess.run(
            ['ollama', 'create', model_name, '-f', tmp_path],
            capture_output=True,
            text=True,
            timeout=180,
        )

        if res.returncode != 0:
            err = res.stderr.strip() or res.stdout.strip()
            print(f'[!] Failed to compile model in Ollama (exit code {res.returncode}): {err}')
            return False

        if not _verify_adapter_in_model(model_name):
            print(
                '[!] Ollama accepted the build, but the adapter is absent from the compiled model.'
            )
            return False

        print(
            f"\n[+] Success! J.A.R.V.I.S. with adapter is now deployed in Ollama as '{model_name}'."
        )
        return True
    except subprocess.TimeoutExpired:
        print('[!] Ollama compilation timed out after 180 seconds.')
        return False
    except Exception as e:
        print(f'[!] Error running ollama create: {e}')
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description='J.A.R.V.I.S. Training & OpenJarvis Pipeline')
    parser.add_argument('--generate', action='store_true', help='Generate SFT training dataset')
    parser.add_argument('--train', action='store_true', help='Run LoRA fine-tuning on RTX 3050')
    parser.add_argument('--deploy', action='store_true', help='Compile and deploy model in Ollama')
    parser.add_argument(
        '--all', action='store_true', help='Run full pipeline: generate, train, and deploy'
    )

    args = parser.parse_args()

    if args.all or args.generate:
        generate_training_dataset()

    if args.all or args.train:
        ok = train_qlora_adapter()
        if not ok:
            sys.exit(1)

    if args.all or args.deploy:
        ok = deploy_to_ollama()
        if not ok:
            sys.exit(1)

    if not (args.generate or args.train or args.deploy or args.all):
        parser.print_help()


if __name__ == '__main__':
    main()
