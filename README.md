Take a look at this

# Image Classification on Caltech-101: Is a Pretrained Model Worth It?

## 1. Executive summary

**Decision: use ResNet50 with a frozen backbone and a new classification head (`resnet-cnn-fe`).**

| Item | Result |
|:--|:--|
| Released checkpoint | `resnet-cnn-fe`, seed 2 |
| Test macro-F1 (primary metric) | **0.8635** |
| Test accuracy | 0.8986 (about 132 of 1,302 images wrong) |
| Gain over training from scratch | About 46 macro-F1 points (validation) |
| Main known risk | Over-prediction of `stegosaurus` (precision 0.33) |

| Model (validation, mean ± std over 3 seeds) | Macro-F1 | Accuracy | GPU training time |
|:--|--:|--:|--:|
| trivial (most frequent class) | 0.002 | 0.092 | none |
| custom-cnn (from scratch) | 0.430 ± 0.014 | 0.586 ± 0.011 | ~13 s/epoch |
| **resnet-cnn-fe** (frozen backbone) | **0.891 ± 0.009** | 0.913 ± 0.007 | ~17 s/epoch |
| resnet-cnn-ft (fine-tuned `layer4`) | 0.890 ± 0.011 | **0.925 ± 0.006** | ~25 s/epoch |

<!-- TODO: confirm which device produced the reported results. -->
Training was performed on an RX 6600 GPU with ROCm.

### Rationale

1. **Pretraining is the big win.** Both ResNet models beat the custom CNN by about 46 macro-F1 points on validation.
2. **Fine-tuning does not meaningfully improve macro-F1.** The means differ by 0.0014, small next to the variation across seeds, and the sign changes between seeds (FT minus FE: +0.004, -0.006, -0.003). Fine-tuning does raise mean accuracy by about 1.2 points, but accuracy favours the larger classes and was not the selection metric.
3. **Feature extraction is cheaper.** It takes about 32% less time per epoch on the GPU (17 s vs 25 s) and roughly 10% less on the CPU. Its saved checkpoint is also smaller (about 97 MB vs 217 MB).
4. **The pretrained preprocessing contract was preserved**, and a test checks it against the published weights. See [Methodology](#4-methodology).

## 2. Problem and success criteria

A team has a pile of images to sort into categories. Doing it by hand is slow, and someone has said "just use a pretrained model". Before committing, the team wants to know three things: does it beat something simple, which way of using it is worth the compute, and which images will it get wrong.

To answer them, this project compares three models on the same split, with what each one costs:

- a small CNN trained from scratch
- a pretrained network with frozen weights and a new head
- the same pretrained network, fine-tuned

A pretrained network comes with a contract: the size, scaling and normalisation of the images it was trained on. Break it and the model still runs and still gives a number. The number is just worse, and nothing says why. So the results need to show that the contract was kept.

**Primary metric:** macro-F1, which weights all 101 classes equally despite the class imbalance. Accuracy, macro precision and macro recall are secondary.

**Selection protocol:** model family and seed were chosen on validation only. The test set was used once, on the selected checkpoint.

## 3. Data

**Caltech-101** from [CaltechDATA](https://data.caltech.edu/records/mzrjq-6wc02), loaded with `torchvision.datasets.Caltech101`, which downloads it automatically and excludes the `BACKGROUND_Google` category.

| Property | Description |
|:--|:--|
| Images | About 8,677 |
| Classes | 101 object categories, one label per image |
| Image type | RGB photographs |
| Resolution | Variable, roughly 300 × 200 pixels |
| Images per class | About 40 to 800 (imbalanced) |
| Official split | None |

The project creates its own stratified 70% train, 15% validation and 15% test split with a fixed random seed.

## 4. Methodology

### Models compared

| Model | What is trained |
|:--|:--|
| trivial | Nothing; always predicts the most frequent class |
| custom-cnn | All layers, from scratch |
| resnet-cnn-fe | New `fc` head on a frozen ResNet50 |
| resnet-cnn-ft | ResNet50 `layer4` and new `fc` head |

The custom CNN's layers are listed in [Appendix A](#appendix-a-custom-cnn-architecture).

### Why ResNet50

ResNet-50 is a widely used default backbone, built from bottleneck blocks ([He et al., 2016](https://doi.org/10.1109/CVPR.2016.90)) with a 2048-dimensional feature embedding. It is generally seen as a good balance of accuracy and compute.

That is its reputation, not something this project tested. I did not train ResNet-18 or any other backbone, so I cannot say it is the best trade-off here. What my own runs show:

- **The head reads the embedding.** `Linear(2048, 101)` has 206,949 parameters, which is everything `resnet-cnn-fe` trains.
- **The compute cost was high on my CPU.** Inference takes about 18.7 ms per image, roughly 16 times the custom CNN (1.17 ms), and training took 220 to 280 s per epoch.
- **The pretrained contract is documented**, so I could test it against the library instead of trusting my memory.

### Input preprocessing

The values below come from the torchvision docs for [`ResNet50_Weights.IMAGENET1K_V2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html). I pin `IMAGENET1K_V2` explicitly instead of `DEFAULT`, which is currently an alias for it.

| Contract item | Value | In the code |
|:--|:--|:--|
| Resize | 232, bilinear | `Resize(232, antialias=True)` in `eval_tf` |
| Crop | Center crop, 224 | `CenterCrop(224)` |
| Value range | float in [0, 1] | `ToDtype(torch.float32, scale=True)` |
| Normalisation | mean `0.485, 0.456, 0.406`, std `0.229, 0.224, 0.225` | `IMAGENET_MEAN`, `IMAGENET_STD` |
| Channels | 3-channel RGB | `_to_rgb` converts grayscale images |

`test_eval_transform_should_match_published_resnet50_weights` runs one image through my pipeline and through `ResNet50_Weights.IMAGENET1K_V2.transforms()`, and requires the outputs to match within `atol=1e-5`, `rtol=0`. The largest measured difference is `7.2e-7` (mean `8.5e-8`), which is float32 rounding. The tolerance is about 14 times that maximum, leaving room for platform differences.

Validation, test and the released checkpoint all use this pipeline. The checkpoint stores the image size, mean and std so `evaluate` preprocesses the same way.

## 5. Results

### Validation across three seeds

All scores are on the **validation** set (1,302 images). Precision, recall and F1 are macro-averaged over the 101 classes.

| Model | Seed | Accuracy | Precision | Recall | Macro-F1 |
|:--|--:|--:|--:|--:|--:|
| custom-cnn | 1 | 0.5952 | 0.5154 | 0.4444 | 0.4435 |
| custom-cnn | 2 | 0.5737 | 0.4949 | 0.4239 | 0.4160 |
| custom-cnn | 3 | 0.5899 | 0.5187 | 0.4348 | 0.4313 |
| resnet-cnn-fe | 1 | 0.9140 | 0.9141 | 0.8928 | 0.8952 |
| resnet-cnn-fe | 2 | 0.9194 | 0.9151 | 0.8982 | 0.8973 |
| resnet-cnn-fe | 3 | 0.9063 | 0.9015 | 0.8809 | 0.8806 |
| resnet-cnn-ft | 1 | 0.9324 | 0.9203 | 0.8978 | 0.8993 |
| resnet-cnn-ft | 2 | 0.9232 | 0.9127 | 0.8907 | 0.8915 |
| resnet-cnn-ft | 3 | 0.9201 | 0.9048 | 0.8763 | 0.8781 |

**Mean ± sample std**

| Model | Accuracy | Precision | Recall | Macro-F1 |
|:--|--:|--:|--:|--:|
| custom-cnn | 0.5863 ± 0.0112 | 0.5097 ± 0.0129 | 0.4344 ± 0.0103 | 0.4303 ± 0.0138 |
| resnet-cnn-fe | 0.9132 ± 0.0066 | 0.9102 ± 0.0076 | 0.8906 ± 0.0089 | 0.8910 ± 0.0091 |
| resnet-cnn-ft | 0.9252 ± 0.0064 | 0.9126 ± 0.0078 | 0.8883 ± 0.0110 | 0.8896 ± 0.0107 |

The three seeds share one split, so the standard deviation reflects initialisation and data order, not split variance.

### Test result of the released checkpoint

Seed 2 of `resnet-cnn-fe` was released because it had the highest validation macro-F1 of the three feature-extraction runs (0.8973). It was evaluated once on the held-out test set (1,302 images).

| Accuracy | Precision | Recall | Macro-F1 |
|--:|--:|--:|--:|
| 0.8986 | 0.8924 | 0.8618 | **0.8635** |

![resnet-cnn-fe confusion matrix on the test set](./figures/confusion/confusion_resnet-cnn-fe.png)

The test macro-F1 is lower than the same checkpoint's validation score (0.8973). Some drop is expected: the seed was picked for its validation score, and per-class F1 is noisy because the smallest classes have only a handful of images in each split. The test number is the one to rely on, since nothing was tuned on it.

With 1,302 test images, the 95% sampling interval on accuracy is roughly ±1.6 points (normal approximation). No interval was computed for macro-F1.

## 6. Error analysis

Based on the test predictions of the released checkpoint (`resnet-cnn-fe`, seed 2).

#### Worst-performing classes

| Class | Test support | Recall | Precision | F1 |
|:--|--:|--:|--:|--:|
| brontosaurus | 6 | 0.17 | 1.00 | 0.29 |
| crocodile | 7 | 0.43 | 0.50 | 0.46 |
| lobster | 6 | 0.50 | 0.50 | 0.50 |
| scissors | 6 | 0.33 | 1.00 | 0.50 |
| stegosaurus | 9 | 1.00 | 0.33 | 0.50 |

#### Key findings

**1. The model over-predicts stegosaurus.** It found all nine stegosaurus images (recall 1.00) but also assigned 18 images from other classes to stegosaurus, including elephants, butterflies, octopuses and flowers (precision 0.33).

**2. Similar categories get confused**, notably crocodile with crocodile_head, lobster with crayfish, and brontosaurus with stegosaurus. Brontosaurus had the lowest recall: four of its five missed images were classified as stegosaurus.

#### Failure gallery

![Images from unrelated classes incorrectly predicted as stegosaurus](./figures/error-analysis/failures_sink_class.png)

![Other examples of misclassified images](./figures/error-analysis/failures_worst_classes.png)

Each of these classes has very few test images, so read the per-class numbers with caution.

## 7. Cost

CPU: Ryzen 7 5700X. GPU: RX 6600 with ROCm.

| Model | Trainable params | Total params | CPU s/epoch | GPU s/epoch | Checkpoint | CPU inference / image |
|:--|--:|--:|--:|--:|--:|--:|
| custom-cnn | 415,333 | 415,333 | ~210 | ~13 | ~5 MB | 1.17 ± 0.07 ms |
| resnet-cnn-fe | 206,949 | 23,714,981 | 220–250 | ~17 | ~96.8 MB | 18.70 ± 0.39 ms |
| resnet-cnn-ft | 15,171,685 | 23,714,981 | 240–280 | ~25 | ~216.6 MB | 18.71 ± 0.34 ms |

## 8. Risks and limitations

| Risk | Impact | Suggested mitigation (not yet tested) |
|:--|:--|:--|
| `stegosaurus` over-prediction | 18 false positives, about 14% of all test errors | Send `stegosaurus` predictions to manual review |
| Similar categories confused | Errors between pairs such as lobster and crayfish | Review these pairs manually, or merge them if the team does not need the distinction |
| Small per-class support | Per-class metrics are unstable | Collect more images for weak classes |
| Single data split | Seed spread understates uncertainty | Repeat with several splits or cross-validation |
| Images unlike Caltech-101 | Performance on the team's own images is unknown | Label a sample of real images and evaluate before rollout |
| Closed set of 101 classes | An unrelated image is still assigned one of the classes | Test a confidence threshold for rejection |

**Training time.** On the CPU, an epoch took about 210 s for the custom CNN, 220–250 s for feature extraction and 240–280 s for fine-tuning. Feature extraction was not much faster despite having fewer trainable parameters, because the frozen backbone still runs a forward pass on every image. Three models across three seeds multiplied the total time.

**Single split.** All seeds share one split, and the smallest classes have very few test images.

**One backbone.** No pretrained network other than ResNet50 was tried.

## 9. Before production use

The results support choosing this approach. They do not yet show that it is ready for the team's own images. Before rollout:

1. Evaluate on a labelled sample of the team's images, mapped to their categories.
2. Set an acceptable error rate and decide which predictions go to manual review.
3. Check whether predicted probabilities are reliable enough to use as a review threshold.
4. Version the checkpoint with its class list and preprocessing settings.
5. Spot-check predictions after release and watch for shifts in the class mix.

## 10. Reproducibility

### Quick setup

Needs Python 3.12. Everything runs on CPU, though training is slow there.

```
git clone https://github.com/brown-cookies/qin-pytorch-week-03.git
cd qin-pytorch-week-03
```

**Windows (PowerShell or Command Prompt)**

```
py -3.12 -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

**Install dependencies**

```
pip install -r requirements.txt
```

The tests download Caltech-101 and the ResNet50 weights on first run.

### Re-running

1. **Split.** Stratified by class, using `split_seed`, `val_size_split` and `test_size_split` from `src/config.py`, so two runs give the same indices. It writes them to `split.json`, which every other command reads.

   ```
   python -m src.main split --out split.json
   ```

2. **Smoke test.** One epoch at batch size 46, only to check that the training code runs (a few minutes on CPU).

   ```
   python -m src.main train --smoke --out runs/smoke
   ```

3. **Full training and validation scores.** `--custom` selects MyCNN, `--feature` selects `ResNetCustomCNNFE` and `--fine-tune` selects `ResNetCustomCNNFT`. `--seed N` runs seeds 1 through N. Each run writes `best_run.pt` (best validation loss) and `last_run.pt` to `runs/<model>/seed-<seed>/`, and prints validation metrics.

   ```
   python -m src.main run --custom --feature --fine-tune --seed 3
   ```

4. **Evaluate a checkpoint.** Keep the `runs/<model>/seed-<seed>/` layout, because the model name is read from the folder.

   ```
   python -m src.main evaluate --checkpoint runs/resnet-cnn-fe/seed-2/best_run.pt --metrics-out metrics.json
   ```

## 11. AI usage

| File / function | How AI was used |
|:--|:--|
| `src/dataset` | Guidance on loading Caltech-101 |
| `src/train` | Refactoring the per-epoch training for readability |
| `src/model` | Help building a basic CNN, and a visualizer for how kernel, stride and padding scan a matrix |
| `src/model`, `MyCNN` | Help optimising training, after the first run (which did not finish) took almost 30 minutes |
| `src/helper`, `plot_history` | Plotting `train_loss`, `val_loss` and `val_acc` |
| `src/helper`, `plot_confusion` | Plotting the confusion matrix |
| `src/helper`, `print_numbers` | Readable printing of metrics |
| `src/baseline` | The trivial baseline |
| `src/cli` | Command-line setup for choosing the model and number of seeds |

## Appendix A: Custom CNN architecture

Input: `(B, 3, 224, 224)`, where `B` is the batch size.

| Layer | Output shape | Formula | Params |
|:--|:--|:--|--:|
| `Conv2d(3, 32, k=3, s=2, p=1)` | `(B, 32, 112, 112)` | (3×3×3)×32 + 32 | 896 |
| `BatchNorm2d(32)` + `ReLU` | `(B, 32, 112, 112)` | 2×32 | 64 |
| `MaxPool2d(k=2)` | `(B, 32, 56, 56)` | | 0 |
| `Conv2d(32, 64, k=3)` | `(B, 64, 54, 54)` | (3×3×32)×64 + 64 | 18,496 |
| `BatchNorm2d(64)` + `ReLU` | `(B, 64, 54, 54)` | 2×64 | 128 |
| `MaxPool2d(k=2)` | `(B, 64, 27, 27)` | | 0 |
| `Conv2d(64, 128, k=3)` | `(B, 128, 25, 25)` | (3×3×64)×128 + 128 | 73,856 |
| `BatchNorm2d(128)` + `ReLU` | `(B, 128, 25, 25)` | 2×128 | 256 |
| `MaxPool2d(k=2)` | `(B, 128, 12, 12)` | | 0 |
| `Conv2d(128, 256, k=3)` | `(B, 256, 10, 10)` | (3×3×128)×256 + 256 | 295,168 |
| `BatchNorm2d(256)` + `ReLU` | `(B, 256, 10, 10)` | 2×256 | 512 |
| `AdaptiveAvgPool2d((1,1))` | `(B, 256, 1, 1)` | | 0 |
| `Flatten` | `(B, 256)` | | 0 |
| `Linear(256, 101)` | `(B, 101)` | 256×101 + 101 | 25,957 |

## Appendix B: Debugging log

Notes from debugging earlier versions, on a Ryzen 7 5700X with an RX 6600.

### 1. The first run was too slow

**Symptom:** about 90 s per epoch.

```
Training at epoch: 0
  [   0/48]    4.7s   0.21 it/s  loss=4.6541
  [  16/48]   35.1s   0.48 it/s  loss=4.2721
  [  32/48]   65.6s   0.50 it/s  loss=4.3437
  epoch done in 92.7s (48 batches, 0.52 it/s) — train_loss=4.2619
```

**Findings:**

- CUDA was not available for the RX 6600, so everything ran on the CPU.
- The data loader used the default `num_workers=0` and was a bottleneck.
- The `224x224` input and `stride=1` both added compute.

**Changes:** set `num_workers=4` (the CPU has 8 cores), reduced the input to `112x112` and set `stride=2`.

```
Training at epoch: 0
  [   0/48]    3.0s   0.34 it/s  loss=4.5943
  [  16/48]    5.0s   3.41 it/s  loss=4.2512
  [  32/48]    7.0s   4.71 it/s  loss=4.3763
  epoch done in 8.8s (48 batches, 5.47 it/s) — train_loss=4.2317
```

**Conclusion:** epochs became about 10 times faster. The effect on accuracy was not measured at this stage, so the plan was to restore `224x224` and `stride=1` one at a time to check the trade-off.

### 2. The custom CNN was too small

**Symptom:** with a single convolution layer, 101 categories had to pass through only 64 features, an information bottleneck.

| Accuracy | Precision | Recall | Macro-F1 |
|--:|--:|--:|--:|
| 0.2834 | 0.1249 | 0.1185 | 0.1084 |

**Change:** added more convolution layers, so that the feature count exceeded 101. This made results worse (see below).

### 3. The deeper network did worse than the single layer

| Accuracy | Precision | Recall | Macro-F1 |
|--:|--:|--:|--:|
| 0.0922 | 0.0009 | 0.0099 | 0.0017 |

These match the trivial baseline, which suggests the model was predicting a single class.

**Suspected cause:** every convolution used `stride=2`, shrinking the feature maps too quickly.

**Change:** removed `stride=2` from every layer after the first.

| Accuracy | Precision | Recall | Macro-F1 |
|--:|--:|--:|--:|
| 0.3095 | 0.1198 | 0.1209 | 0.1056 |

**Conclusion:** the network recovered. Accuracy edged past the single-layer model (0.3095 vs 0.2834), while macro-F1 was about the same (0.1056 vs 0.1084).