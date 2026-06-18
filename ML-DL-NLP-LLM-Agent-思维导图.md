# 机器学习 · 深度学习 · NLP · 大模型 · Agent 知识思维导图

> 知识点细分到可独立学习与检索的粒度。支持 Markdown 大纲阅读与 Mermaid 可视化。

---

## 总览思维导图

```mermaid
mindmap
  root((AI 知识体系))
    机器学习 ML
      数学基础
      监督学习
      无监督学习
      强化学习
      特征工程
      模型评估
      MLOps
    深度学习 DL
      神经网络基础
      CNN
      RNN/序列模型
      Transformer
      生成模型
      训练技巧
      框架与部署
    NLP
      文本表示
      传统 NLP
      序列标注
      句法与语义
      信息抽取
      对话与问答
      多语言与低资源
    大模型 LLM
      预训练
      微调对齐
      推理优化
      评估与安全
      多模态
      开源生态
    Agent
      架构设计
      工具调用
      记忆与规划
      多智能体
      评测与工程
```

---

## 一、机器学习（Machine Learning）

```mermaid
mindmap
  root((机器学习))
    数学基础
      线性代数
      概率统计
      优化理论
      信息论
    监督学习
      线性模型
      树模型
      SVM
      贝叶斯
      集成学习
    无监督学习
      聚类
      降维
      密度估计
      异常检测
    强化学习
      MDP
      值函数
      策略梯度
      探索利用
    工程实践
      特征工程
      交叉验证
      偏差方差
      MLOps
```

### 1.1 数学基础

| 分支 | 细分知识点 |
|------|-----------|
| **线性代数** | 向量/矩阵运算、范数、特征值分解、SVD、PCA 数学原理、张量基础 |
| **概率统计** | 条件概率、贝叶斯定理、MLE/MAP、共轭先验、假设检验、置信区间 |
| **优化理论** | 梯度下降、SGD/Momentum/Adam、凸优化、拉格朗日乘子、KKT 条件 |
| **信息论** | 熵、交叉熵、KL 散度、互信息、最大熵原理 |

### 1.2 数据与特征

- **数据类型**：表格数据、时序数据、类别/数值/序数特征、缺失值、异常值
- **数据预处理**：标准化/归一化、分箱、编码（One-Hot/Label/Target）、缺失值插补
- **特征工程**：特征交叉、多项式特征、特征选择（Filter/Wrapper/Embedded）、特征重要性
- **数据划分**：训练/验证/测试集、K 折交叉验证、分层抽样、时间序列切分
- **数据泄漏**：目标泄漏、时间泄漏、预处理泄漏、GroupKFold

### 1.3 监督学习

#### 1.3.1 线性模型
- 线性回归、岭回归（L2）、Lasso（L1）、Elastic Net
- 逻辑回归、Softmax 多分类
- 正则化、过拟合与欠拟合

#### 1.3.2 树模型
- 决策树：信息增益、基尼系数、剪枝
- 随机森林：Bagging、OOB 评估
- GBDT：梯度提升、残差拟合
- XGBoost / LightGBM / CatBoost：直方图分裂、类别特征、早停

#### 1.3.3 支持向量机
- 最大间隔、核技巧（RBF/Poly/Sigmoid）
- 软间隔、SVR 回归

#### 1.3.4 贝叶斯方法
- 朴素贝叶斯、高斯过程回归
- 贝叶斯优化（超参搜索）

#### 1.3.5 集成学习
- Bagging / Boosting / Stacking
- Voting、Blending
- 模型融合策略

#### 1.3.6 其他监督学习
- KNN、线性判别分析（LDA）
- 多标签分类、多输出回归
- 类别不平衡：SMOTE、重采样、Focal Loss（概念层）

### 1.4 无监督学习

- **聚类**：K-Means、K-Medoids、层次聚类、DBSCAN、GMM、谱聚类
- **降维**：PCA、t-SNE、UMAP、LDA（降维版）、自编码器（概念衔接 DL）
- **密度估计**：KDE、GMM 参数估计
- **异常检测**：Isolation Forest、LOF、One-Class SVM、统计阈值法
- **关联规则**：Apriori、FP-Growth

### 1.5 强化学习（ML 视角）

- **基础概念**：状态、动作、奖励、策略、价值函数、MDP
- **经典算法**：Q-Learning、SARSA、DQN、Policy Gradient、Actor-Critic
- **探索与利用**：ε-greedy、UCB、Thompson Sampling
- **应用场景**：推荐系统、游戏 AI、资源调度（与 Agent 章节衔接）

### 1.6 模型评估与选择

- **分类指标**：Accuracy、Precision、Recall、F1、ROC-AUC、PR-AUC、混淆矩阵
- **回归指标**：MSE、RMSE、MAE、MAPE、R²
- **排序指标**：NDCG、MAP、MRR、Hit Rate
- **模型选择**：网格搜索、随机搜索、贝叶斯优化
- **诊断**：学习曲线、验证曲线、偏差-方差权衡、校准曲线

### 1.7 MLOps 与工程

- 实验追踪：MLflow、Weights & Biases
- 特征存储、模型版本管理、A/B 测试
- 在线/离线推理、模型监控、数据漂移检测
- 可解释性：SHAP、LIME、Permutation Importance

---

## 二、深度学习（Deep Learning）

```mermaid
mindmap
  root((深度学习))
  基础
    感知机
    反向传播
    激活函数
    初始化
  架构
    MLP
    CNN
    RNN/LSTM/GRU
    Transformer
    GNN
  生成模型
    VAE
    GAN
    Diffusion
    Flow
  训练
    优化器
    正则化
    归一化
    分布式
  应用
    CV
    NLP
    语音
    多模态
```

### 2.1 神经网络基础

- **感知机与 MLP**：全连接层、万能逼近定理
- **前向传播**：矩阵运算、计算图
- **反向传播**：链式法则、梯度计算、自动微分
- **激活函数**：Sigmoid、Tanh、ReLU、LeakyReLU、GELU、Swish/SiLU、Softmax
- **损失函数**：MSE、Cross-Entropy、Hinge、Triplet Loss、Contrastive Loss
- **权重初始化**：Xavier、He、正交初始化
- **梯度问题**：梯度消失/爆炸、梯度裁剪

### 2.2 优化与正则化

- **优化器**：SGD、Momentum、Nesterov、AdaGrad、RMSProp、Adam、AdamW、Lion
- **学习率调度**：Step、Cosine、Warmup、OneCycleLR
- **正则化**：L1/L2、Dropout、DropConnect、Label Smoothing
- **归一化**：BatchNorm、LayerNorm、GroupNorm、RMSNorm、WeightNorm
- **早停、数据增强**（CV/NLP 各有变体）

### 2.3 卷积神经网络（CNN）

- **基础组件**：卷积、池化、感受野、步长、填充
- **经典架构**：LeNet、AlexNet、VGG、GoogLeNet、ResNet、DenseNet、EfficientNet
- **目标检测**：R-CNN、Fast/Faster R-CNN、YOLO 系列、SSD、RetinaNet
- **图像分割**：FCN、U-Net、DeepLab、Mask R-CNN
- **注意力在 CV**：SE-Net、CBAM、Vision Transformer（ViT）

### 2.4 序列模型（RNN 家族）

- **RNN**：BPTT、长期依赖问题
- **LSTM/GRU**：门控机制、双向 RNN
- **Seq2Seq**：Encoder-Decoder、Teacher Forcing
- **注意力机制（前 Transformer）**：Bahdanau、Luong Attention
- **应用**：机器翻译、语音识别、时序预测

### 2.5 Transformer 架构

- **核心组件**：Self-Attention、Multi-Head Attention、Q/K/V
- **位置编码**：绝对位置、相对位置、RoPE、ALiBi
- **结构变体**：Encoder-only、Decoder-only、Encoder-Decoder
- **效率优化**：Flash Attention、稀疏注意力、Linear Attention
- **代表模型**：BERT、GPT、T5、BART（详见 NLP/大模型章节）

### 2.6 图神经网络（GNN）

- **基础**：图表示、邻接矩阵、消息传递
- **模型**：GCN、GAT、GraphSAGE、GIN
- **应用**：分子性质预测、推荐、知识图谱

### 2.7 生成模型

| 类型 | 细分知识点 |
|------|-----------|
| **自编码器** | AE、Denoising AE、Sparse AE |
| **VAE** | 变分推断、重参数化技巧、ELBO |
| **GAN** | 生成器/判别器、WGAN、StyleGAN、CycleGAN、训练不稳定问题 |
| **扩散模型** | 前向加噪、反向去噪、DDPM、DDIM、Classifier-Free Guidance |
| **Flow** | Normalizing Flow、RealNVP、Glow |
| **自回归生成** | PixelCNN、WaveNet（与 LLM 自回归衔接） |

### 2.8 训练工程

- **混合精度**：FP16、BF16、AMP
- **分布式训练**：数据并行、模型并行、流水线并行、ZeRO、FSDP
- **checkpoint**：断点续训、EMA
- **框架**：PyTorch、TensorFlow、JAX、ONNX

### 2.9 部署与推理

- 模型压缩：剪枝、量化（INT8/INT4）、蒸馏
- 推理引擎：TensorRT、ONNX Runtime、vLLM、TGI
- 边缘部署：TFLite、Core ML、NCNN

---

## 三、自然语言处理（NLP）

```mermaid
mindmap
  root((NLP))
    文本表示
      词袋
      Word2Vec
      GloVe
      FastText
      子词
    传统任务
      分词
      词性
      命名实体
      句法分析
    深度学习 NLP
      文本分类
      序列标注
      机器翻译
      问答
      摘要
    预训练时代
      BERT
      GPT
      T5
      提示学习
```

### 3.1 文本预处理

- **分词**：中文分词（jieba、LTP）、英文 Tokenization、子词切分（BPE、WordPiece、Unigram、SentencePiece）
- **规范化**：大小写、标点、繁简转换、全半角
- **停用词、词干提取、词形还原**（英文）
- **文本清洗**：HTML 去除、去重、敏感词过滤

### 3.2 文本表示

#### 3.2.1 传统表示
- One-Hot、Bag-of-Words、TF-IDF、N-gram
- 共现矩阵、PMI

#### 3.2.2 分布式表示
- Word2Vec：CBOW、Skip-gram、Negative Sampling
- GloVe、FastText（子词信息）
- 上下文窗口、层次 Softmax

#### 3.2.3 上下文表示
- ELMo（双向 LSTM）
- BERT（双向 Transformer）
- 动态词向量 vs 静态词向量

### 3.3 核心 NLP 任务

#### 3.3.1 文本分类
- 情感分析、主题分类、意图识别
- 方法：FastText、TextCNN、BiLSTM+Attention、BERT Fine-tuning

#### 3.3.2 序列标注
- 命名实体识别（NER）：BIO/BIOES 标注
- 词性标注（POS）、槽位填充
- CRF、BiLSTM-CRF、BERT-CRF

#### 3.3.3 句法与语义分析
- 依存句法分析、成分句法分析
- 语义角色标注（SRL）
- 指代消解、语义相似度、自然语言推断（NLI）

#### 3.3.4 信息抽取
- 关系抽取、事件抽取、实体链接
- 联合抽取、Pipeline vs End-to-End
- 远程监督、少样本抽取

#### 3.3.5 文本生成
- 机器翻译：统计机器翻译 → NMT → Transformer
- 文本摘要：抽取式 vs 生成式
- 对话生成、故事生成、数据到文本

#### 3.3.6 问答系统
- 阅读理解：SQuAD 式抽取问答
- 开放域问答：检索 + 阅读、Dense Passage Retrieval
- 知识库问答（KBQA）、Table QA

#### 3.3.7 检索相关
- 稀疏检索：BM25、TF-IDF
- 稠密检索：DPR、ColBERT、双塔模型
- 重排序（Reranker）、混合检索

### 3.4 预训练模型（NLP 时代）

| 范式 | 代表模型 | 关键点 |
|------|---------|--------|
| Encoder-only | BERT、RoBERTa、ALBERT、DeBERTa | MLM、NSP/改进预训练任务 |
| Decoder-only | GPT-1/2/3 | 因果语言建模、自回归 |
| Encoder-Decoder | T5、BART、mT5 | Text-to-Text、去噪自编码 |
| 多语言 | mBERT、XLM-R | 跨语言迁移、零样本翻译 |
| 长文本 | Longformer、BigBird | 稀疏注意力、滑动窗口 |

### 3.5 提示学习（Pre-LLM 阶段）

- Prompt Template、PET、P-Tuning、Prefix-Tuning、Adapter
- In-Context Learning 雏形、Demonstration 选择
- 与全参数微调、参数高效微调的对比

### 3.6 NLP 评估

- **分类**：Accuracy、F1、Macro/Micro F1
- **生成**：BLEU、ROUGE、METEOR、BERTScore
- **检索**：Recall@K、MRR、NDCG
- **人工评估**：流畅度、相关性、事实性

### 3.7 特殊场景

- 低资源 NLP：数据增强、迁移学习、主动学习
- 多语言与跨语言：零样本、双语词典、翻译增强
- 领域 NLP：医疗、法律、金融、代码（Code NLP）

---

## 四、大语言模型（LLM）

```mermaid
mindmap
  root((大模型 LLM))
    架构
      Decoder-only
      MoE
      长上下文
    预训练
      数据
      语料清洗
      继续预训练
    微调
      SFT
      RLHF
      DPO
      LoRA
    推理
      解码策略
      KV Cache
      量化
    能力
      推理
      代码
      工具
      多模态
    安全
      对齐
      越狱
      幻觉
```

### 4.1 架构与规模

- **核心架构**：Decoder-only Transformer（GPT 路线为主流）
- **规模定律（Scaling Laws）**：参数量、数据量、算力与性能关系
- **MoE 架构**：稀疏激活、专家路由、Mixtral、DeepSeek-MoE
- **长上下文**：位置外推、YaRN、NTK、Ring Attention
- **高效注意力**：GQA、MQA、Flash Attention 2/3

### 4.2 预训练

#### 4.2.1 数据
- 网页文本、书籍、代码、数学、多语言语料
- 数据配比、去重（MinHash、SimHash）、质量过滤
- 数据污染检测、Benchmark 泄漏防范

#### 4.2.2 训练目标
- 因果语言建模（CLM）
- 多任务混合预训练
- 继续预训练（Continual Pre-training）与领域适配

#### 4.2.3 训练技术
- 三阶段训练：预训练 → SFT → RLHF/DPO
- 学习率 Warmup + Cosine Decay
- 梯度累积、序列打包（Sequence Packing）
- 3D 并行：数据/张量/流水线并行

### 4.3 微调与对齐

#### 4.3.1 监督微调（SFT）
- 指令数据构造、多轮对话格式
- 系统提示、角色设定
- 数据质量 > 数据数量

#### 4.3.2 人类反馈强化学习（RLHF）
- 奖励模型（RM）训练
- PPO 优化、KL 惩罚
- 过程：SFT → RM → PPO

#### 4.3.3 偏好优化（RLHF 替代/补充）
- DPO、IPO、KTO、ORPO、SimPO
- 无需显式 RM 的优势

#### 4.3.4 参数高效微调（PEFT）
- LoRA、QLoRA、AdaLoRA、DoRA
- Prefix-Tuning、Adapter、IA³
- 全参微调 vs PEFT 选型

### 4.4 提示与上下文

- **Zero-shot / Few-shot / Many-shot**
- **Chain-of-Thought（CoT）**：Zero-CoT、Few-CoT、Self-Consistency
- **高级推理**：Tree-of-Thought、Graph-of-Thought、ReAct（与 Agent 衔接）
- **结构化输出**：JSON Mode、Function Calling、约束解码
- **上下文工程**：System Prompt 设计、示例选择、上下文压缩

### 4.5 推理与解码

- **解码策略**：Greedy、Beam Search、Top-k、Top-p（Nucleus）、Temperature
- **推理优化**：KV Cache、PagedAttention、Speculative Decoding、Medusa
- **量化**：GPTQ、AWQ、GGUF、INT4/INT8/FP8
- **服务框架**：vLLM、TGI、llama.cpp、Ollama、TensorRT-LLM

### 4.6 能力扩展

- **RAG**：检索增强生成、Chunking、Embedding 模型、Hybrid Search、Rerank
- **工具使用**：Function Calling、API 调用、代码执行
- **多模态 LLM**：视觉（LLaVA、GPT-4V）、语音、视频理解
- **Agent 能力**：规划、记忆、反思（详见 Agent 章节）

### 4.7 评估

- **综合能力**：MMLU、C-Eval、CMMLU、AGIEval
- **推理**：GSM8K、MATH、BBH
- **代码**：HumanEval、MBPP、LiveCodeBench
- **长上下文**：Needle in a Haystack、RULER
- **安全性**：ToxiGen、越狱成功率
- **LLM-as-Judge**：自动评测、偏见问题

### 4.8 安全与对齐

- **风险**：幻觉、偏见、隐私泄漏、有害内容
- **对齐目标**：有用性（Helpful）、诚实性（Honest）、无害性（Harmless）
- **红队测试**：对抗性提示、越狱攻击（DAN 类）
- **防御**：输入过滤、输出审核、Constitutional AI、RLAIF
- **可解释性**：注意力可视化、探针、机制解释（仍在探索）

### 4.9 开源生态与代表模型

| 系列 | 代表 | 特点 |
|------|------|------|
| LLaMA | LLaMA 2/3 | Meta 开源基座 |
| Mistral | Mistral 7B、Mixtral | 高效架构 |
| Qwen | Qwen2/2.5 | 中英双语强 |
| DeepSeek | V2/V3/R1 | MoE、推理强化 |
| GLM | ChatGLM | 中文优化 |
| 闭源 | GPT-4、Claude、Gemini | API 生态 |

---

## 五、Agent（智能体）

```mermaid
mindmap
  root((Agent))
    核心能力
      感知
      规划
      行动
      记忆
      反思
    架构
      ReAct
      Plan-and-Execute
      Reflexion
      LATS
    工具
      Function Calling
      MCP
      API
      代码执行
    记忆
      短期
      长期
      向量库
    多智能体
      协作
      辩论
      角色分工
    工程
      框架
      评测
      安全
```

### 5.1 Agent 基础概念

- **定义**：能感知环境、制定目标、规划步骤、调用工具、执行行动并迭代的 LLM 驱动系统
- **与 Chatbot 区别**：目标导向、工具使用、多步推理、状态维护
- **核心循环**：Observe → Think → Act → Observe（OODA 循环）

### 5.2 核心能力模块

#### 5.2.1 规划（Planning）
- 任务分解：Decomposition、子目标生成
- 计划生成：一步计划 vs 多步计划
- 动态重规划：环境变化时调整计划
- 代表方法：Plan-and-Solve、Plan-and-Execute、HuggingGPT

#### 5.2.2 推理与行动（Reasoning + Acting）
- **ReAct**：交错生成 Reasoning 与 Action
- **ReWOO**：先规划工具调用，再执行
- **Toolformer**：自监督工具学习
- **代码 Agent**：写代码 → 执行 → 根据结果迭代

#### 5.2.3 反思（Reflection）
- **Reflexion**：从失败中总结教训，写入记忆
- **Self-Refine**：自我批评与修正
- **CRITIC**：借助外部工具验证
- **LATS**：树搜索 + 反思

#### 5.2.4 记忆（Memory）
- **短期记忆**：对话上下文、滑动窗口
- **工作记忆**：当前任务状态、中间变量
- **长期记忆**：向量数据库（Chroma、Milvus、Pinecone）、摘要存储
- ** episodic / semantic / procedural** 记忆分类
- 记忆检索：相似度检索、时间衰减、重要性评分

#### 5.2.5 工具使用（Tool Use）
- Function Calling / Tool Schema 设计
- 工具选择策略、参数填充、错误处理
- **MCP（Model Context Protocol）**：标准化工具接入
- 常见工具：搜索、计算器、数据库、浏览器、代码解释器、API

### 5.3 Agent 架构模式

| 架构 | 流程 | 适用场景 |
|------|------|---------|
| **ReAct** | 推理→行动→观察 循环 | 通用任务 |
| **Plan-and-Execute** | 先规划后逐步执行 | 复杂多步任务 |
| **Reflexion** | 执行→评估→反思→重试 | 需要自我改进 |
| **LATS** | 蒙特卡洛树搜索 | 高探索需求 |
| **Multi-Agent** | 多角色协作/辩论 | 复杂协作任务 |
| **Supervisor** | 路由到专家 Agent | 异构任务分发 |

### 5.4 多智能体系统（Multi-Agent）

- **角色设计**：研究员、程序员、评审员、管理者
- **协作模式**：顺序流水线、并行、辩论（Debate）、投票
- **通信协议**：消息传递、共享黑板、共享记忆
- **代表框架**：AutoGen、CrewAI、MetaGPT、ChatDev
- **挑战**：死循环、责任分散、成本爆炸

### 5.5 RAG + Agent

- Agent 驱动的检索：自主决定何时检索、检索什么
- 多跳检索、迭代检索
- GraphRAG：知识图谱增强
- Agentic RAG vs 传统 RAG Pipeline

### 5.6 开发框架与工具

| 框架 | 特点 |
|------|------|
| **LangChain** | 组件丰富、生态大、LCEL |
| **LangGraph** | 状态图、可控工作流、循环 |
| **LlamaIndex** | 数据索引、RAG 强 |
| **AutoGen** | 多 Agent 对话 |
| **CrewAI** | 角色化团队协作 |
| **Dify / Coze** | 低代码 Agent 平台 |
| **OpenAI Assistants API** | 官方 Agent API |

### 5.7 Agent 评估

- **任务完成率**：端到端是否达成目标
- **步骤效率**：工具调用次数、Token 消耗
- **正确性**：中间步骤与最终结果
- **基准**：AgentBench、WebArena、SWE-bench、GAIA、τ-bench
- **人工评估**：可用性、可靠性、用户体验

### 5.8 安全与可靠性

- **风险**：无限循环、危险工具调用、提示注入、数据外泄
- **沙箱执行**：隔离代码运行环境（Docker、E2B）
- **权限控制**：工具白名单、人工确认（Human-in-the-loop）
- **可观测性**：链路追踪、日志、LangSmith/Langfuse
- **容错**：超时、重试、降级策略

### 5.9 应用场景

- **编程 Agent**：Cursor、Devin、SWE-Agent、代码审查
- **研究 Agent**：文献检索、报告生成
- **客服 Agent**：工单处理、知识库问答
- **办公 Agent**：邮件、日历、文档处理
- **数据分析 Agent**：自然语言查数、可视化
- **浏览器 Agent**：Web 自动化、信息搜集

---

## 六、知识关联图（跨领域）

```mermaid
flowchart LR
    ML[机器学习] --> DL[深度学习]
    DL --> NLP[NLP]
    NLP --> LLM[大模型]
    LLM --> Agent[Agent]

  subgraph 横向能力
    FE[特征工程]
    EVAL[评估体系]
    OPS[MLOps]
    SAFE[安全对齐]
  end

  ML --> FE
  ML --> EVAL
  DL --> OPS
  LLM --> SAFE
  Agent --> SAFE

  subgraph Agent 依赖
    RAG[RAG 检索]
    TOOL[工具调用]
    PLAN[规划推理]
  end

  NLP --> RAG
  LLM --> TOOL
  LLM --> PLAN
  RAG --> Agent
  TOOL --> Agent
  PLAN --> Agent
```

### 学习路径建议

```
数学基础 → ML 经典算法 → 深度学习框架 → NLP 任务与表示
    → Transformer/BERT/GPT → 大模型预训练与微调 → RAG/PEFT
        → Prompt Engineering → Agent 架构与工程实践
```

---

## 七、速查索引（按技术栈）

| 关键词 | 所属领域 | 关联知识点 |
|--------|---------|-----------|
| 梯度下降 | ML/DL | 优化器、反向传播 |
| Transformer | DL/NLP/LLM | Self-Attention、BERT、GPT |
| LoRA | LLM | PEFT、微调、QLoRA |
| RAG | NLP/LLM/Agent | 检索、Embedding、Chunking |
| CoT | LLM/Agent | 推理、ReAct、规划 |
| RLHF/DPO | LLM | 对齐、偏好优化 |
| MCP | Agent | 工具协议、Function Calling |
| MoE | DL/LLM | 稀疏模型、专家混合 |

---

*文档版本：v1.0 | 覆盖：机器学习 · 深度学习 · NLP · 大模型 · Agent*
