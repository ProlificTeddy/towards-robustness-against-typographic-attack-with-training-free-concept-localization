# Towards Robustness against Typographic Attack with Training-free Concept Localization

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Papers With Code](https://img.shields.io/badge/Paper%20with%20Code-Available-orange)

Welcome to the implementation of **"Towards Robustness against Typographic Attack with Training-free Concept Localization"**, a groundbreaking research paper by Bohan Liu, Wenqian Ye, Guangzhi Xiong, Zhenghao He, Sanchit Sinha, and Aidong Zhang. This repository hosts the Python implementation of the proposed methodology, enabling researchers and practitioners to explore and reproduce the results presented in the paper.

---

## 📄 Paper Overview

### Problem Statement
Modern Large Vision Language Models (LVLMs), powered by Contrastive Language-Image Pretraining (CLIP), have revolutionized image understanding. However, they are vulnerable to **Typographic Attacks (TAs)**—scenarios where irrelevant text in images biases the model's visual representations toward lexical meanings rather than true visual semantics. This vulnerability poses significant risks in safety-critical applications like autonomous driving.

### Proposed Solution
The paper introduces a **training-free mechanistic interpretability method** to address this robustness issue. The approach:
- Provides **sampling-based interpretations** of hidden state representations.
- Quantitatively attributes **semantic vs. lexical focus** to individual attention heads in Vision Transformers (ViTs).
- Identifies specific ViT components responsible for encoding lexical information via **probabilistic analysis** and **circuit mining**.
- Proposes simple, **training-free interventions** (e.g., adjusting attention weights) to mitigate the impact of Typographic Attacks.

### Key Contributions
1. **Mechanistic Interpretability**: A novel method to analyze and isolate ViT components that encode lexical information.
2. **Training-Free Interventions**: Direct adjustments to identified circuits improve robustness against TAs without requiring additional training.
3. **Generalizability**: The method enhances robustness across multiple state-of-the-art LVLMs and achieves significant gains in Visual Question Answering accuracy under TA interference (e.g., RIO-Bench dataset).

---

## 🛠️ How It Works

The implementation follows these key steps:

1. **Model Analysis**:
   - Load a pre-trained CLIP model.
   - Analyze the attention heads of the Vision Transformer (ViT) backbone to identify components encoding lexical information.
   - Use sampling-based methods to interpret hidden state representations.

2. **Circuit Mining**:
   - Perform probabilistic analysis to isolate attention heads and circuits responsible for lexical bias.
   - Quantify the semantic and lexical focus of each attention head.

3. **Training-Free Intervention**:
   - Apply targeted adjustments to the attention weights of the identified circuits.
   - Mitigate the influence of irrelevant text in images, improving robustness against Typographic Attacks.

4. **Evaluation**:
   - Test the modified model on the RIO-Bench dataset for Visual Question Answering tasks.
   - Compare performance under Typographic Attack scenarios with baseline and other defense methods.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- PyTorch 1.10 or higher
- torchvision
- transformers
- numpy
- matplotlib

### Installation
Clone this repository and install the required dependencies:
```bash
git clone https://github.com/Liu-524/SamplingTAR.git
cd SamplingTAR
pip install -r requirements.txt
```

---

## 📂 File Structure
```
.
├── implementation.py       # Main script implementing the method
├── requirements.txt        # Required Python libraries
├── README.md               # Project documentation
├── examples/               # Example images and test cases
└── results/                # Output results and visualizations
```

---

## 🧑‍💻 Usage Instructions

### Running the Script
The main implementation is contained in `implementation.py`. To run the script on an example image, use the following command:
```bash
python implementation.py --image_path examples/sample_image.jpg --output_path results/output.jpg
```

### Arguments
- `--image_path`: Path to the input image (e.g., an image with typographic text).
- `--output_path`: Path to save the output visualization.
- `--model`: (Optional) Specify the pre-trained CLIP model to use. Default is `ViT-B/32`.
- `--evaluate`: (Optional) Evaluate the model's performance on the RIO-Bench dataset. Default is `False`.

### Example
To analyze an image and apply training-free interventions:
```bash
python implementation.py --image_path examples/sample_image.jpg --output_path results/output.jpg
```

To evaluate the model's robustness on the RIO-Bench dataset:
```bash
python implementation.py --evaluate True
```

---

## 📊 Results

### Key Results from the Paper
- The proposed method improves Visual Question Answering accuracy under Typographic Attack interference by **+12.4%** on the RIO-Bench dataset.
- Outperforms both supervised and training-free defense methods in mitigating lexical bias.
- Demonstrates generalizability across multiple state-of-the-art LVLMs.

### Visualizations
The script generates visualizations of attention maps before and after applying the proposed interventions, providing insights into how the model's focus shifts from lexical to semantic information.

---

## 🤝 Contributing

We welcome contributions to improve this implementation! If you encounter bugs, have suggestions, or want to add new features, feel free to open an issue or submit a pull request.

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 📚 References

If you use this code in your research, please consider citing the original paper:
```
@article{liu2023robustness,
  title={Towards Robustness against Typographic Attack with Training-free Concept Localization},
  author={Bohan Liu, Wenqian Ye, Guangzhi Xiong, Zhenghao He, Sanchit Sinha, Aidong Zhang},
  journal={arXiv preprint arXiv:2607.02494v1},
  year={2023}
}
```

For more details, visit the [paper on arXiv](https://arxiv.org/pdf/2607.02494v1).

---

## 🌟 Acknowledgements

Special thanks to the authors of the paper for their groundbreaking work and for releasing the code to the community. This project is inspired by their research and aims to make their methodology accessible to a wider audience.