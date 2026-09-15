"""
학습 (Representation + Inference + Prediction, 하나의 loss로 합쳐서)
    total_loss = lambda_sup * CE(logits, label) + lambda_pred * Prediction.nll_loss(...)
    train/val = 80/20 (에피소드 단위, E6_data_collection.py가 이미 나눠서 저장)
    batch_size, lr, weight_decay, epochs, early stopping, ReduceLROnPlateau — CLI로 조절
"""

