# Steel Surface Defect Generation with a PyTorch VAE

This project generates **synthetic** steel surface defect crops from authentic photographs in the public [CR7-DET dataset](https://doi.org/10.5281/zenodo.14263276). A small convolutional variational autoencoder (VAE) learns an eight-dimensional latent representation and decodes sampled vectors into 64 × 64 grayscale images. The results are an educational experiment on this dataset, not evidence that the images are suitable for industrial inspection or safety decisions.

The [full public GitHub repository](https://github.com/kazdj21/generative-ai-python) contains the original dataset files and the complete project. The compact Udacity submission ZIP omits the 8,280 dataset image and label files to meet the submission file-count limit; the dataset can also be downloaded from Zenodo using the instructions below.

## Repository contents

| Path | Purpose |
| --- | --- |
| `generative_model.ipynb` | Source validation, duplicate screening, partitioning, crop preparation, VAE training, generation, plots, and evaluation |
| `data/CR7-DET/image/`, `data/CR7-DET/label/` | Local input paths for the original JPG photographs and matching YOLO annotations; download separately for the compact submission |
| `models/steel_defect_vae_best.pth` | Weights and configuration from the lowest validation-loss epoch |
| `results/source_manifest.csv`, `results/annotation_manifest.csv`, `results/crop_manifest.csv` | Source relationships, annotation metadata, and selected crop coordinates and partitions |
| `results/training_history.csv`, `results/latent_diagnostics.csv` | Per-epoch losses and timing; validation latent statistics |
| `results/reconstruction_metrics.csv`, `results/image_statistics.csv` | Held-out reconstruction errors and real-versus-generated image measures |
| `results/nearest_neighbor_distances.csv`, `results/generated_nearest_training.csv` | Preliminary pixel-distance memorization screen |
| `results/generated_images/` | 200 PNG files generated from independent latent draws, all synthetic |
| `results/figures/` | Training, reconstruction, generation, image-statistic, nearest-neighbor, and latent plots |
| `REPORT.md` | Editable source for the analysis and ethics report |
| `module_summary.pdf` | Analysis and ethics report for submission |
| `requirements.txt` | Package versions from the working environment, generated with `pip freeze` |

The required submission items are the notebook, `module_summary.pdf`, `requirements.txt`, and an included or accessible dataset. This compact submission documents access to the public CR7-DET dataset instead of bundling its 8,280 image and label files. The saved model, manifests, and figures support review and reproducibility.

## Reproduce the notebook

1. Download the public `CR7-DET.zip` from the [CR7-DET Zenodo record](https://doi.org/10.5281/zenodo.14263276) (DOI: `10.5281/zenodo.14263276`). The source archive contains `CR7-DET/CR7-DET/image/` and `CR7-DET/CR7-DET/label/`; copy those two inner folders to `data/CR7-DET/image/` and `data/CR7-DET/label/` beside the notebook, preserving their filenames. Confirm that each destination has 4,140 files. The compact submission ZIP does not contain the original dataset files. Run the notebook with the project root as the working directory.
2. Use a notebook-capable IDE such as PyCharm or install a Jupyter frontend separately. `requirements.txt` includes `ipykernel` but does not include Jupyter Notebook or JupyterLab; for a standalone frontend, install one in your environment (for example, `python -m pip install jupyterlab`). The recorded run used a PyCharm-configured Python **3.14.3** virtual environment on Windows 11; the notebook reported **AMD64** architecture, eight CPU threads, and PyTorch **2.15.0+cpu**. The model explicitly runs on the CPU with `num_workers=0`.
3. Install the recorded packages in a virtual environment. For example, in Windows PowerShell:

   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

4. Open `generative_model.ipynb`, select that environment as its kernel, and run every cell from top to bottom. The notebook uses relative paths and creates `models/` and `results/` as needed. A full rerun overwrites the saved checkpoint, manifests, metrics, figures, and generated PNGs. The final notebook was run in order with **23 of 23 code cells completing without errors**; its displayed outputs are saved.

Package availability and run time may differ by Python version and operating system. Compare the new metrics with the recorded results rather than assuming bit-for-bit reproducibility.

## Method and findings

The notebook validated **4,140 matched 400 × 400 photographs and label files** containing **11,020 valid bounding boxes** across seven defect categories. It found 59 exact-byte duplicate pairs. Confirmed identical images were grouped before the source-level 70/15/15 split, yielding 2,898 training, 622 validation, and 620 test photographs. A visual-similarity screen produced false positives because unrelated images shared gray steel backgrounds, so those candidates were inspected but not automatically grouped.

The model uses annotation-guided square crops whose side length is 20% greater than the longer box dimension, capped by the source image dimensions. A comparison of training images favored **64 × 64 grayscale** crops: full-frame downsampling obscured defects, and all RGB channel differences were zero in 280 sampled training crops. The selected subsets contain 3,000 training, 600 validation, and 600 test crops, balanced across the seven annotation classes and capped at three crops per source photograph.

The VAE has **72,033 trainable parameters**, three convolutional encoder stages, an eight-dimensional Gaussian latent representation, and a transposed-convolution decoder. It trained for 30 epochs with Adam, squared-pixel reconstruction loss, and KL regularization. The uninterrupted CPU run took **12.19 minutes**; epoch 30 had the lowest validation total loss, **11.343**. Held-out deterministic reconstructions had mean pixel MSE **0.00297**. The notebook then generated **200** new images from the latent prior.

The first fixed-seed generated grid includes nearly featureless `generated_0003` and `generated_0008`, while `generated_0006` and `generated_0010` show blurred dark ovals. Generated images have mean edge density **0.00851**, versus **0.04823** for held-out real crops, despite similar average intensity. The nearest-training pixel distance averaged **0.03639** for generated images and **0.04303** for held-out real crops; visual inspection of the closest pairs showed mostly shared plain backgrounds. The notebook includes the actual sample grid, reconstruction examples, loss curves, image-statistic comparisons, and latent plots.

## Interpretation limits

Pixel MSE can be low while thin lines and small pits disappear, because uniform background pixels dominate the image. The 64 × 64 input and compact network smooth fine structures; 657 training annotations had a shorter source-image side below eight pixels. The model is unconditional, so its generated images have **no verified defect categories or YOLO boxes**. The two-axis latent projection overlaps the annotated categories, and four of eight latent dimensions contribute relatively little KL divergence. Pixel-space nearest neighbors cannot establish the absence of source-image memorization or reproduction of proprietary visual patterns. Unknown production-batch relationships may remain across partitions, and this one industrial collection does not establish transfer to other plants, cameras, steel grades, or lighting conditions.

Synthetic outputs should remain clearly labeled and should not replace authentic inspection evidence or enter a safety-critical workflow without independent validation. The [analysis report](module_summary.pdf) discusses these limits, the measured failure cases, and responsible use in more detail.

## Data source and attribution

Jiang, S., Wang, X., & Chen, S. (2024). *CR7-DET* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14263276

The dataset is released under **CC BY 4.0**. Preserve attribution when redistributing the source data or derivatives, and identify generated imagery as synthetic.
