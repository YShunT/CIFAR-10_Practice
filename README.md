# CIFAR-10 Image Classification API

Train a CNN that classifies CIFAR-10 images into 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck), and build a web API that returns its predictions.

# Training
- Stratified split into 45,000 train / 5,000 validation images; the test set is the official 10,000 images
- The model from the epoch with the highest validation accuracy is kept, and the test set is evaluated only once, at the end

| Experiment | Changes |
|---|---|
| BASELINE | Model from the PyTorch tutorial (2 × 5×5 conv + 3 fully connected layers). SGD (lr=0.001), batch size 4, 20 epochs |
| CNN_plus_param | Wider and deeper model (3 blocks of 2 × 3×3 conv + MaxPool, 16/32/64 channels) |
| CNN_param_aug | Data augmentation (random crop + horizontal flip) |
| CNN_final | Added BatchNorm. Batch size 32, lr=0.008, 40 epochs, CosineAnnealingLR |

## Results

| Experiment | Parameters | Valid accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| BASELINE | 62,006 | 0.6372 | 0.6305 | 0.6320 |
| CNN_plus_param | 206,094 | 0.7460 | 0.7390 | 0.7377 |
| CNN_param_aug | 206,094 | 0.7950 | 0.7857 | 0.7847 |
| CNN_final | 206,318 | 0.8690 | 0.8627 | 0.8625 |
