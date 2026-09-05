# Image Quality Improver

An experimental PyTorch project for studying image corruption and reconstruction with a fully connected neural network.

The current workflow:

1. Downloads image URLs from the Hugging Face `madebyollin/megalith-10m` dataset.
2. Downloads and stores images as base64-encoded PNG values in JSON shards.
3. Resizes each image to `300 x 300` and converts it to grayscale.
4. Adds random pixel corruption.
5. Trains a separate `SimpleNN` checkpoint for each pixel value index from `0` through `254`.

## Project Structure

```text
.
├── datasaver.py          # Downloads dataset images into JSON shards
├── image_improve.ipynb   # Corruption helpers, model definition, and training loop
├── image_folder/         # Generated image_dict_*.json files
└── model/v1/             # Generated model_*.pth checkpoints
```

`image_folder/` and `model/` are ignored by Git because they can contain a large amount of generated data.

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support
- A working CUDA-enabled PyTorch installation
- Jupyter Notebook or JupyterLab

Install the Python packages:

```bash
python -m pip install numpy pillow requests datasets jupyter
```

Install PyTorch using the command recommended for your CUDA version at [pytorch.org](https://pytorch.org/get-started/locally/).

Verify CUDA before training:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The command should print `True`. The training cell currently sends the model and tensors directly to `cuda`, so CPU-only execution is not supported without modifying the notebook.

## Download the Dataset Images

From the project directory, run:

```bash
python datasaver.py
```

This loads the `megalith-10m` dataset and writes downloaded images into `image_folder/image_dict_<index>.json` in batches. The download can take substantial time and disk space, and individual URLs that fail are printed and skipped.

If the dataset is already cached or the JSON shards already exist, this step can be skipped.

## Train the Models

Start Jupyter from the project directory:

```bash
jupyter notebook
```

Open `image_improve.ipynb` and run the cells in order. The training cell:

- Reads every JSON shard in `image_folder/`.
- Resizes images to `300 x 300`.
- Converts images to grayscale.
- Applies random corruption to 1,000 pixels with an error scale of `50`.
- Trains with mean squared error and Adam (`lr=1e-4`).
- Writes checkpoints to `model/v1/model_<index>.pth`.

Each checkpoint contains the model state dictionary and the configured input, hidden, and output sizes.

## Important Notes

- The model is a large fully connected network with `300 * 300` inputs and outputs and a hidden size of `2048`; training is memory- and compute-intensive.
- The current notebook contains a training experiment, but it does not yet provide a separate inference or image export pipeline.
- The training loop currently uses the corrupted input as the loss target. A production restoration workflow would normally keep the clean image as the target and compare restored output against it.
- The notebook contains previously saved cell outputs, which may make the file large. Clear outputs before committing if necessary.

## Possible Next Steps

- Add a train/validation split and quantitative metrics such as PSNR or SSIM.
- Use a convolutional autoencoder or U-Net instead of a fully connected network.
- Add checkpoint loading and an inference script for user-provided images.
- Make the device configurable so the project can run on CPU or different CUDA devices.
