# StyleGallery: Training-free and Semantic-aware Personalized Style Transfer from Arbitrary Image References
This is the official PyTorch implementation of the following publication，if you like our project, please give us a star ⭐ on GitHub for latest update.

> **"StyleGallery: Training-free and Semantic-aware Personalized Style Transfer from Arbitrary Image References".** <br>
> [Boyu He](https://iiiiiiiword.github.io), [Yunfan Ye](https://yunfan1202.github.io/), Chang Liu, Weishang Wu, Fang Liu, Zhiping Cai <br>
> *CVPR 2026* <br>
> [Project Page](https://iiiiiiiword.github.io/SG-project-page/) | [Paper](https://arxiv.org/abs/2603.10354v2)

## 📖 Introduction
**TL;DR: StyleGallery is a training-free and semantic-aware framework to generate a high-quality stylized image from arbitrary image references.** 
<div align="center">
  <img src="assets/teaser.png" width="800">
</div>


<P align="justify">
<strong>Abstract:</strong> Despite the advancements in diffusion-based image style transfer, existing methods are commonly limited by 1) semantic gap: the style reference could miss proper content semantics, causing uncontrollable stylization; 2) reliance on extra constraints (e.g., semantic masks) restricting applicability; 3) rigid feature associations lacking adaptive global-local alignment, failing to balance fine-grained stylization and global content preservation. These limitations, particularly the inability to flexibly leverage style inputs, fundamentally restrict style transfer in terms of personalization, accuracy, and adaptability. To address these, we propose StyleGallery, a training-free and semantic-aware framework that supports arbitrary reference images as input and enables effective personalized customization. It comprises three core stages: semantic region segmentation (adaptive clustering on latent diffusion features to divide regions without extra inputs); clustered region matching (block filtering on extracted features for precise alignment); and style transfer optimization (energy function–guided diffusion sampling with regional style loss to optimize stylization). Experiments on our introduced benchmark demonstrate that StyleGallery outperforms state-of-the-art methods in content structure preservation, regional stylization, interpretability, and personalized customization, particularly when leveraging multiple style references.
</P>

## 🏁 Setup
The code has been tested on:

* Ubuntu 20.04 
* CUDA 12.6
* Python 3.10.18
* Pytorch 2.6.0
* GeForce RTX 4090

### Create a Conda Environment
```bash
# create env using conda
conda create -n StyleGallery python=3.10
conda activate StyleGallery

# install dependencies with pip
pip install -r requirements.txt
```

### Download pretrained models
StyleGallery is training-free but utilizes pretrained models of several existing projects. 

For the basic running, we need to download [SD1.5](https://ai.gitee.com/hf-models/runwayml/stable-diffusion-v1-5/tree/main); [DINOv2](https://huggingface.co/facebook/dinov2-base) and [DepthAnything](https://github.com/LiheYoung/Depth-Anything), please set --use_depth=True. 

StyleGallery also supports [SAM](https://github.com/facebookresearch/segment-anything) for base mask generation, please set --use_sam=True. 

Finally place SD1.5; DINOv2 and DepthAnything in the ./pretrained_models folder.

## 🚀 Inference
Try StyleGallery using the following commands:
```bash
python demo.py
```

We also support the combined use of SD1.5 and accelerated models ([LCM-SD1.5](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) and [Hyper-SD1.5](https://huggingface.co/ByteDance/Hyper-SD)) to improve time efficiency.
```bash
# You can choose which model to use by setting --mode=hyper or lcm. 
python demo_accelerate.py
```
The results of precomputations are stored in the directory processed_data under content/style and can be automatically reused later.

## ⚙️ Gradio interface
Run the following command to start the Gradio:
```bash
python app.py
```
## 🔗 Related projects
We sincerely thank these excellent open-source projects:
* [AttentionDistillation](https://github.com/xugao97/AttentionDistillation) CVPR 2025
* [StyleID](https://github.com/jiwoogit/StyleID) CVPR 2024 Highlight

Your feedback and contributions are always welcome! If you have any question, feel free to leave an issue or email Boyu He @ heboyu@nudt.edu.cn


