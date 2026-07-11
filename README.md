# LP-online-diagnosis

This is the model code for lithium plating online diagnosis. The model gives
three classes: SA, MP and AP.

## Files

- `model.py`: MLP model
- `train.py`: five-fold training
- `checkpoint.py`: load model and prediction
- `checkpoints/`: saved model weights

## Input

The input shape is `[N, 240, 2]`.

- The first 40 points are CC residual.
- The last 200 points are CV residual.
- Channel 0 is residual value.
- Channel 1 is valid mask.
- Labels are `SA=0`, `MP=1`, `AP=2`.

The data processing code is not included. The input file should contain `x`,
`label` and `fold_id`.

## Train

```bash
python train.py --input prepared_data.npz --output checkpoints
```

The default setting uses seed 42, batch size 64, Adam optimizer and balanced
cross-entropy loss.

## Load checkpoint

```python
from checkpoint import load_checkpoint, predict_proba

model, checkpoint = load_checkpoint("checkpoints/seed42_fold0.pt")
prob = predict_proba(model, checkpoint, x)
```
