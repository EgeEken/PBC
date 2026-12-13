import os
import subprocess
import threading
from pathlib import Path

import gradio as gr


ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "training_space" / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
process = None
process_lock = threading.Lock()


def run_command(command, log_path):
    global process
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        process.wait()


def start_training(presets, epochs, init_path, output_name, rate_weight, speed_weight):
    global process
    with process_lock:
        if process is not None and process.poll() is None:
            return "A training process is already running."
        output = RUNS / output_name
        output.parent.mkdir(parents=True, exist_ok=True)
        resume = Path(f"{output}.resume.pt")
        command = [
            os.fspath(Path(os.sys.executable)), "pbc3_rl_a20.py",
            "--presets", presets,
            "--epochs", str(int(epochs)),
            "--init", init_path,
            "--out", os.fspath(output),
            "--rate-weight", str(float(rate_weight)),
            "--speed-weight", str(float(speed_weight)),
        ]
        if resume.exists():
            command.extend(["--resume", os.fspath(resume)])
        log_path = Path(f"{output}.log")
        log_path.write_text("", encoding="utf-8")
        threading.Thread(target=run_command, args=(command, log_path), daemon=True).start()
        return f"Started: {' '.join(command)}\nLog: {log_path}"


def status():
    with process_lock:
        running = process is not None and process.poll() is None
        code = None if process is None or running else process.returncode
    logs = sorted(RUNS.glob("*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    tail = logs[0].read_text(encoding="utf-8", errors="replace")[-8000:] if logs else ""
    return f"running={running}, return_code={code}\n\n{tail}"


def stop_training():
    with process_lock:
        if process is None or process.poll() is not None:
            return "No training process is running."
        process.terminate()
        return "Stop requested; the current checkpoint will remain available."


with gr.Blocks(title="PBC filler RL training") as demo:
    gr.Markdown("# PBC filler RL training\nRuns resumable preset-specific training and writes checkpoints under `training_space/runs/`.")
    presets = gr.Textbox(value="high_quality", label="Presets", info="Comma-separated: compression, balanced, quality, high_quality")
    epochs = gr.Number(value=100, precision=0, label="Additional epochs per start/resume")
    init_path = gr.Textbox(value="pbc3_students/patch_policy_f26_a20_h512_l2_e1200.npz", label="Initial model")
    output_name = gr.Textbox(value="rl_high_quality.npz", label="Output filename")
    rate_weight = gr.Number(value=1.5, label="Rate reward weight")
    speed_weight = gr.Number(value=0.2, label="Speed reward weight")
    start = gr.Button("Start or resume")
    stop = gr.Button("Stop")
    refresh = gr.Button("Refresh status")
    output = gr.Textbox(lines=30, label="Status / log")
    start.click(start_training, [presets, epochs, init_path, output_name, rate_weight, speed_weight], output)
    stop.click(stop_training, outputs=output)
    refresh.click(status, outputs=output)


demo.launch(server_name="0.0.0.0")
