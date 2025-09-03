DeepFake Detection Project

Overview
This project implements a deep learning-based deepfake detection model using transfer learning. It utilizes the EfficientNet B0 architecture pretrained on ImageNet as a feature extractor, with custom classification layers on top to distinguish between real and deepfake images.

Features
- Uses EfficientNet B0 as a backbone for efficient and accurate feature extraction.
- Preprocessing pipeline for loading and normalizing image datasets.
- Mixed precision training support for faster training and lower memory usage.
- Model architecture includes global average pooling and dense layers with dropout for classification.
- Train and validation dataset handling with TensorFlow image dataset loader.

Dataset
- The dataset should be organized in folders by class (e.g., ./Dataset/Train/real, ./Dataset/Train/deepfake).
- Images are resized to 224x224.
- Initial subsets of 40,000 training and 15,000 validation images are used.

Getting Started

Prerequisites
- Python 3.7+
- TensorFlow 2.x
- numpy, pandas, seaborn, matplotlib

Installing dependencies
Use the following command to install required packages:
pip install tensorflow numpy pandas seaborn matplotlib

Running the project
1. Prepare your dataset folder structure as described.
2. Modify the dataset paths in the script (deepfake_detection.py) if necessary.
3. Run the Python script:
python deepfake_detection.py

Notes
- EfficientNet B0 is used as a fixed feature extractor (frozen weights) for transfer learning.
- Training on CPU is possible but slower than on a GPU.
- Adjust batch sizes and number of samples as per your hardware capability.

Project Structure
deepfake_detection.py      # Main training script
Dataset/                   # Dataset folder with Train and Validation subfolders
README.md                  # This README file
requirements.txt           # Optional: project dependencies

Future Work
- Implement fine-tuning of EfficientNet layers for improved accuracy.
- Expand to video-based detection models.
- Add evaluation scripts and metrics.

License
This project is released under the MIT License.

Feel free to contribute or raise issues for improvements!

[1](https://docs.github.com/github/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax)
[2](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/quickstart-for-writing-on-github)
[3](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)
[4](https://github.com/adam-p/markdown-here/wiki/markdown-cheatsheet)
[5](https://www.geeksforgeeks.org/git/what-is-github-readme-file-and-markdown/)
[6](https://www.makeareadme.com)
[7](https://www.markdownguide.org/basic-syntax/)
[8](https://docs.github.com/account-and-profile/setting-up-and-managing-your-github-profile/customizing-your-profile/managing-your-profile-readme)