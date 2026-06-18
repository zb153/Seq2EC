# Seq2EC

An isolated Seq2EC project for protein sequence-to-hierarchical-EC generation using ESMC-300M as the encoder backbone and FlyLoRA as the later-stage encoder adaptation method.

## Project rule
- This directory is the only place where the final Seq2EC implementation should live.
- The earlier `esmc` workspace is reference-only for ESMC/FlyLoRA/EC-Bench familiarity.
- Training should follow staged curriculum:
  1. decoder warm-up with frozen encoder
  2. FlyLoRA encoder adaptation
  3. low-lr joint fine-tuning

## Planned modules
- `src/seq2ec/config.py`
- `src/seq2ec/data.py`
- `src/seq2ec/ec_vocab.py`
- `src/seq2ec/model.py`
- `src/seq2ec/peft.py`
- `src/seq2ec/train.py`
- `src/seq2ec/infer.py`
- `src/seq2ec/eval.py`

## Data sources
- EC-Bench CSV files under `D:\桌面\aidd\esmc\EC-Bench-main\data`
- ESMC-300M local checkpoint under `D:\桌面\aidd\esmc\ESMC-300M`
