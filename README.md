# NumPy OpenCLIP ViT-B-32 图文双向检索

本项目使用 **NumPy 从零实现** OpenCLIP ViT-B-32 的图像与文本 Transformer 前向推理，不依赖 PyTorch、`open_clip` 或 SciPy。系统支持：

- 根据文字检索最匹配的图片；
- 根据图片检索最匹配的 caption/headline；
- 计算对称 CLIP 对比损失；
- 在教师提供的 FP32 参考特征上完成数值校验。

## 完成情况

| 编号 | 位置 | 内容 |
| --- | --- | --- |
| TODO-01 | `image_encoder.py` | 将 `[B,3,224,224]` 图像切分为 49 个 32×32 patch |
| TODO-02 | `image_encoder.py` | 多头注意力的 head 拆分与轴变换 |
| TODO-03 | `image_encoder.py` | Q/K/V、缩放点积注意力、稳定 softmax、输出投影 |
| TODO-04 | `image_encoder.py` | Pre-Norm Transformer Block 与两条残差路径 |
| TODO-05 | `image_encoder.py` | Patch 投影、CLS token、位置编码 |
| TODO-06 | `image_encoder.py` | 12 层视觉 Transformer、CLS 池化、投影和 L2 归一化 |
| TODO-07 | `text_encoder.py` | 12 层因果文本 Transformer、EOT 池化、投影和归一化 |
| TODO-08 | `clip.py` | 图像/文本余弦相似度矩阵 |
| TODO-09 | `clip.py` | 双向交叉熵形式的对称 CLIP loss |

## 提交文件

- `实验报告.pdf`：由 `report/main.tex` 实际编译生成的 11 页 A4 报告（正文 9 页）；
- `report/main.pdf`：同一 LaTeX 编译产物的副本；
- `report/main.tex`：可在 Overleaf 选择 XeLaTeX 编译的源文件。

## 模型与数据

| 项目 | 配置 |
| --- | --- |
| 模型 | ViT-B-32，fine-tuned FP32 |
| 参数量 | 151,277,313 |
| 视觉塔 | 12 层，宽度 768，12 heads，patch=32 |
| 文本塔 | 12 层，宽度 512，8 heads，上下文长度 77 |
| 输出空间 | 512 维，图像和文本向量均做 L2 归一化 |
| 权重文件 | `openclip.npz`（约 584.6 MiB） |

`demo_data/` 内含 10 组图文样例、教师参考特征和恢复脚本；`data.csv` 保存原始数据记录。运行前请确认 `openclip.npz` 位于项目根目录。

## 环境安装

推荐 Python 3.10–3.12：

```powershell
python -m pip install -r requirements.txt
```

## 运行方式

```powershell
# 完整数值校验：参考特征、CLIP loss、5 个 T2I 和 5 个 I2T 样例
python test.py --check

# 文字找图片
python test.py --text "a person riding a bicycle"

# 图片找 caption/headline
python test.py --image "demo_data\images\n24_01dd13ff-83c5-58ce-a321-018c6ae986e5.jpg"

# 连续交互；输入 q 退出
python test.py --interactive

# 导出结果
python test.py --text "a basketball player" --output results
```

## 验证结果

当前实现已在教师 FP32 参考上通过以下检查：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
T2I-01 ... T2I-05 PASS
I2T-01 ... I2T-05 PASS
Passed 10/10 curated examples; 10 candidates
```

参考集图像向量的 L2 长度均在 1 附近；图像—文本对角线相似度为 0.7432–0.8119，高于最大非对角相似度 0.6789。该 10/10 是代码正确性验证，不代表 20,000 条数据上的总体检索准确率。

## 核心实现

1. **图像预处理**：最短边双三次缩放至 224，中心裁剪，按 OpenCLIP mean/std 归一化。
2. **Patch Embedding**：图像变为 49 个 patch，每个 patch 展平为 3072 维并线性投影到 768 维；加入 CLS 和位置编码。
3. **视觉编码器**：12 层 Pre-Norm Transformer，多头自注意力取缩放点积并使用数值稳定 softmax，最后取 CLS 特征。
4. **文本编码器**：原始 BPE 分词，加入 SOT/EOT，使用无 padding-key mask 的因果注意力，在首个 EOT 位置池化。
5. **共享空间**：图像和文本分别投影到 512 维后做 L2 归一化。
6. **检索与损失**：点积即余弦相似度；CLIP loss 对图像→文本、文本→图像两个方向分别计算交叉熵后取平均。

## 目录结构

```text
Python_Final_Project/
├── clip.py                 # 模型加载、相似度、CLIP loss、排序
├── image_encoder.py        # 图像 ViT 与多头注意力
├── text_encoder.py         # 文本 Transformer
├── preprocess_image.py     # Pillow 图像预处理
├── preprocess_text.py      # OpenCLIP BPE 文本预处理
├── test.py                 # 校验与双向检索命令行
├── openclip.npz            # FP32 权重（大文件）
├── demo_data/              # 10 组样例、图像、参考特征
├── data.csv                # 原始数据索引
├── requirements.txt
└── report/                 # 实验报告 LaTeX 与 PDF
```

## GitHub 提交建议

`openclip.npz` 超过 GitHub 普通单文件限制，建议安装 Git LFS 后提交：

```powershell
git lfs install
git lfs track "openclip.npz"
git add .gitattributes
git add .
git commit -m "Complete NumPy OpenCLIP inference and report"
git remote add origin <your-github-repository-url>
git push -u origin main
```

如课程平台要求 GitHub 仓库不包含模型权重，请保留 `openclip.npz` 的目录说明，并将权重随课程平台附件单独提交。

## 限制

- NumPy/CPU 推理适合教学和数值验证，不追求 GPU 训练吞吐。
- 当前 CLI 逐次编码查询；批量图库可进一步合并编码以减少调用开销。
- 文本塔严格复现该 checkpoint 的因果注意力行为，不额外加入 padding-key mask。