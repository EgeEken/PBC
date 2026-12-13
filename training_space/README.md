# PBC filler RL training Space

Run `app.py` from the project root, or copy this directory together with the PBC source files, `hpt_data`, `hpt_data_val`, and the initial student model into a dedicated Hugging Face Space.

The app runs preset-specific RL in a background process. Starting the same output again automatically resumes from its `.resume.pt` checkpoint, including model, optimizer, RNG, and history state. Download exported `.npz` checkpoints from the Training Lab before restarting the Space; persistent storage is not required.

Example local launch:

```text
pip install -r training_space/requirements.txt
python training_space/app.py
```
