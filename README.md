# PrefTrace

## 项目概览

**训练模型为 Qwen3-1.7B。** DeepSeek Flash 负责采集教师轨迹，Qwen3-1.7B 先进行 LoRA SFT，再从同一个 SFT 检查点分别训练 GRPO 和 Beacon。

PrefTrace 面向长程购物任务。购物智能体通过 BM25 和 MiniLM 从历史对话中检索用户偏好，再搜索商品目录、比较候选并提交推荐。项目沿用 Shopping Companion 的评测流程、智能体和工具服务。 [上游数据集](https://huggingface.co/datasets/yuzhan2205/Shopping-companion)

- **教师轨迹筛选与监督微调。** 对 **500 道题**各采样 **4 条** DeepSeek 教师轨迹，依据工具调用合法性、首轮商品搜索前是否取得偏好证据、最终商品是否满足必选属性，从 **2,000 条**轨迹中筛出 **478 条**训练样本。采用仅监督工具动作的 LoRA SFT，监督目标为助手的工具动作，历史对话与工具返回作为上下文。
- **在线 GRPO 与奖励设计。** 基于 veRL 和 vLLM 在 **298 道训练题**上开展在线 GRPO，每题采样 **8 条轨迹**并计算组内相对优势。奖励综合最终商品匹配、偏好证据覆盖、候选探索和过程违规。
- **Beacon 回合级信用分配。** 用实际工具返回评估两个阶段的进展：偏好检索，以及商品搜索与候选核验。将阶段奖励按回合间隔折扣回传至参与回合，再减去同题同阶段的基线。把回合级局部优势分配给对应助手回合的有效生成词元，并与全局 GRPO 优势叠加。
- **逐轮轨迹诊断。** 回放工具调用及返回结果，定位已检索到偏好却在改写查询时遗漏约束、候选核验数量不足等失败。

### 100 题业务测试结果

| Qwen3-1.7B 训练阶段 | 业务通过率 |
| --- | ---: |
| Qwen3-1.7B 基座 | 5/100（5%） |
| SFT | 54/100（54%） |
| GRPO 最佳检查点 | 67/100（67%） |
| Beacon | 70/100（70%） |

相较于 GRPO，Beacon 的业务通过率提高 **3 个百分点**，100 道题的平均交互步数从 **9.95** 降至 **8.34**。

## 问题背景

![Shopping Companion 基准构造流程，偏好对话嵌入多主题的长期历史](pic/shop%20companion.png)

图中从真实商品目录抽取商品并生成购物题，把商品属性转成自然对话中的用户偏好。去除与已有历史冲突的偏好后，再把偏好对话插入 LongMemEval 的多主题历史。构造流程最后验证题目能从历史中解答、参考商品能被检索到，以及不同会话间的偏好一致。PrefTrace 聚焦图中的单品推荐任务。 [Shopping Companion 论文](https://aclanthology.org/2026.findings-emnlp.1669/)

以图中的跑鞋为例，用户只说「推荐一双跑鞋」。智能体要从混在食谱、天气等话题中的历史对话找出黑色、Nike、43 码和网面这四项偏好，再带着这些约束搜索并核验具体商品；防水在这个样例中没有要求。如果智能体已从历史找齐偏好，之后却遗漏 43 码并推荐了不合适的款式，最终失败就掩盖了前面有效的检索动作。这正是后文要解决的回合级信用分配问题。

## 单阶段购物智能体的后训练

这轮实验以 Qwen3-1.7B 为基座。用户只给出购物题面，模型要从历史对话里找到偏好，用这些偏好检索和核验目录商品，再提交一件推荐。一次任务可以跨越多个助手回合，记忆和商品工具的真实返回会进入后续上下文。训练从 DeepSeek 教师轨迹开始，经过 LoRA SFT、在线 GRPO，再扩展到按过程阶段和回合分配奖励的 Beacon。

[数据处理](#1-数据处理与工具环境) · [SFT 采样与训练](#2-教师采样与-sft) · [检查点选择](#3-如何选择-sft-检查点) · [在线 GRPO](#4-在线-grpo) · [真实轨迹](#5-从工具轨迹定位问题) · [长程信用分配](#6-beacon-按阶段做长程信用分配) · [业务测试](#7-业务测试) · [项目结构](#8-项目结构)

```mermaid
flowchart LR
    A[官方单品题与用户历史] --> B[重建历史与商品索引]
    B --> C[500 题 DeepSeek 教师采样]
    C --> D[478 条筛选轨迹 · 仅监督动作的 SFT]
    D --> E[选择并加载 SFT 检查点]
    B --> F[298 道 RL 训练题]
    E --> G[在线 GRPO]
    F --> G
    E --> H[Beacon 阶段信用分配]
    F --> H
    G --> I[100 题业务测试]
    H --> I
    E --> I
    B --> J[检查点验证 · 20 题 · 每题 16 条]
    J --> E
```

### 1. 数据处理与工具环境

1. **抽取单品题。** 从原始分阶段 Parquet 按题抽取 Single Product 记录，保留 `question_id`、购物日期、题面、参考商品 ID、必选属性和证据会话。原始划分为 400 道训练题与 100 道测试题。重建历史时，每题加入 34–56 段 LongMemEval 背景对话，并放入 1 段带标注的偏好对话，最终得到 500 份可检索历史。
2. **划分训练、验证与测试。** 在线 GRPO 使用 298 道训练题，验证题从训练题池抽取。业务测试集共 **100 道题**。
3. **建立两个检索入口。** 记忆服务按 `conversation_id` 读取题目对应的历史。MiniLM 语义检索和 BM25 关键词检索共用消息编号，`mem_view(index)` 可以从命中消息打开完整会话。商品服务通过 Pyserini/Lucene BM25 检索目录，`product_view(product_id)` 返回可核验的商品属性和规格选项。 [记忆检索](src/mem/retriever.py) · [商品服务](src/serve_product.py)
4. **导出交互状态。** 训练 Parquet 每行一题，用户消息由日期和题面组成，`extra_info` 携带题号、历史 ID 和工具参数，`reward_model.ground_truth` 携带参考商品与偏好。奖励入口另外生成 `evidence.json`，保存训练和验证题的偏好证据消息编号及文本。当前单阶段数据集在加载时会替换历史 Parquet 中的系统提示，因此复现应以实际提示快照为准。 [Parquet 转换](agentic_rl/data_preprocess.py) · [数据集实现](agentic_rl/dataset.py) · [奖励证据导出](agentic_rl/prepare_grounded_reward.py)

| 交互阶段 | 可用工具与规则 |
| --- | --- |
| 查历史 | `mem_semantic_search`、`mem_keyword_search`、`mem_view`、`mem_summarize_by_date`。教师采集提示词要求查看至少两段不同的历史会话，模型训练提示词不指定数量。环境在商品首搜前检查至少两次记忆工具调用。 |
| 搜索与核验 | `product_search` 返回候选 ID，`product_view` 验证单个候选属性。每个助手回合仅执行一个符合工具定义的原生工具调用。 |
| 推荐结束 | `recommend_product` 要求已核验至少 **3 件不同候选**，推荐商品必须来自搜索结果且看过商品详情。工具接受后输出推荐标记。当前 [教师采集提示词](src/prompt/agent.py) 与 [环境规则](src/util/shopping_rules.py) 都要求三件。 |
| 无购买结束 | `finish_without_purchase` 检查是否已执行至少两次不同的有效商品搜索、完成至少两件候选核验，并提供纯文本理由。 |

### 2. 教师采样与 SFT

#### 独立构造 500 道教师题

[构造脚本](src/build_teacher500.py) 支持从 [LongMemEval 官方自定义历史语料](https://github.com/xiaowu0162/LongMemEval#-creating-custom-chat-histories) 的 ShareGPT 和 UltraChat 背景池重新采样。此流程单独生成教师题，不使用 LongMemEval 评测问答。下列路径为示例。

1. 从官方压缩包中取 `5_filler_sess/data_5_filler_sess.json`。每条记录包含 `session_id` 和 `session` 消息列表，格式参见[官方脚本](https://github.com/xiaowu0162/LongMemEval/blob/main/data/custom_history/sample_haystack_and_timestamp.py)。
2. 准备 [dialogue_gen.py](src/dialogue_gen.py) 生成的 `single_product.jsonl`，或 [question_gen.py](src/question_gen.py) 输出的单品题。优先保留已有题面，缺失时用商品类别查询。排除测试参考商品、重复商品、重复答案对话和测试会话后至少需要 500 条。另需 100 道完整测试题，可用 `--test-questions` 指定路径。
3. [采样器](src/filler_sampling.py) 按原始 ID 和规范化内容哈希过滤测试会话与重复背景，排除答案池对话。每题随机抽 34–56 段不同背景。默认每段最多复用 5 次（`--max-reuse`），任意两题的背景交集最多占较短历史的 20%（`--max-overlap`）。容量不足或重试耗尽时停止，不放宽约束。
4. 对每题用题面、品类、商品名称和必选属性做 BM25 检索。最多将 5 段正分背景（`--top-k`）的完整消息连同题面、品类及必选属性发送给指定的 OpenAI 兼容裁判。通过 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY` 配置服务。发现冲突则替换背景并重新排名，裁判出错或响应无效时停止。未召回的语义冲突仍需抽查。
5. 打乱背景顺序，随机插入答案会话，按天合成日期。脚本生成 `teacher500.jsonl` 和 `teacher500.manifest.json`，后者记录输入哈希、种子、每题背景来源 ID、答案位置、复用统计和裁判结果。已有完整历史时仍可用 `--histories` 替代 `--fillers`，该模式直接组装，不执行重采样和裁判筛查。

```bash
python3 src/build_teacher500.py \
  --fillers data/custom_history/5_filler_sess/data_5_filler_sess.json \
  --answers data/preferences/single_product.jsonl \
  --judge-model "${SHOPPING_MODEL:?Set SHOPPING_MODEL}"
python3 src/experiment_data.py check-teacher --questions data/preftrace/teacher500.jsonl
python3 src/build_mem_indexes.py --conversation_file data/preftrace/teacher500.jsonl --index_dir data/preftrace/teacher_mem_indexes --sentence_model_name models/all-MiniLM-L6-v2
```

在清单的 `sampling.reviews` 中按 `question_id` 查找筛查记录。`rounds` 依次列出抽入的会话（`added`）、BM25 命中（`hits`）、本轮送审（`judged`）和剔除项（`removed`）。`reason` 区分背景重叠、偏好冲突和最终接受。同题已审会话复用裁判结果。裁判只检查用户本人对同类商品的明确冲突，例如目标为 43 码时，“我只穿 41 码跑鞋”有冲突，“给儿子买 41 码跑鞋”不构成冲突。

教师采样时设置 `MEMORY_INDEX_DIR=data/preftrace/teacher_mem_indexes`，确保查询新历史。实际轨迹数量以对应批次的 `summary.json` 为准。新流程无法证明历史实验使用了相同的数据。

#### 教师轨迹筛选

DeepSeek 对 **500 道题**各生成 **4 条**多轮轨迹。筛选先检查工具调用是否合法、首次商品搜索前是否取得偏好证据，再复核最终推荐是否满足必选属性。参考商品按 ID 匹配，替代商品按题号与商品配对，结合目录属性核验。最终保留 **478 条**轨迹用于 SFT。 [采样入口](scripts/sft/run_teacher_sft.sh)

仅监督动作的 SFT 保留每条轨迹的多轮上下文，仅监督结构化工具调用及回合结束标记。终止动作须获环境接受才会进入训练。教师采样默认从 `data/preftrace/teacher500.jsonl` 读取题目，也可用 `TEACHER_QUESTION_FILE` 指定已准备好的 500 题清单。 [动作监督样本导出](src/export_teacher_comparison.py) · [SFT 入口](scripts/sft/run_sft.sh)

### 3. 如何选择 SFT 检查点

SFT 检查点选择使用同一组 **20 道单品题**，每题采样 **16 条 rollout**，每个模型或检查点共 **320 条轨迹**。随后，GRPO 和 Beacon 都从 **LoRA 第 40 步**启动。 [GRPO 启动脚本](scripts/rl/run_grpo_lora40.sh) · [Beacon 启动脚本](scripts/rl/run_beacon_lora40.sh)

### 4. 在线 GRPO

将 Qwen3-1.7B 的 SFT 适配器合入基座后，创建新的 RL LoRA。基于 veRL 和 vLLM 在 **298 道训练题**上做在线 GRPO。在线训练时，当前策略对每道训练题采样 **8 条**多轮工具轨迹，执行工具、记录返回并为每条轨迹打分，再在同题组内计算相对优势。完整覆盖这 298 道题一次共采样 **2,384 条训练轨迹**。 [GRPO 入口](scripts/rl/run_grpo_lora40.sh) · [训练配置](agentic_rl/run_grpo.sh)

GRPO 的每条轨迹分数是多个信号的加权和。记忆和探索已有部分分。veRL 将这个总分与同题其他轨迹的总分比较，得到一个轨迹级优势，再把同一个优势赋给该轨迹每个参与训练的生成词元。

| 信号 | 实现 |
| --- | --- |
| 严格成功 × 0.65 | 工具接受推荐，参考 ID 命中或通过完整偏好复核，轨迹无环境或格式违规。 |
| 商品质量 × 0.15 | 参考商品给满分。替代商品需与题面相关，按所需偏好匹配比例给部分分。 |
| 记忆得分 × 0.15 | 根据真实工具返回中的偏好证据覆盖及会话探索计算。 |
| 商品探索 × 0.05 | 综合搜索是否找到合格商品，以及查验了多少件相关候选。 |
| 违规扣分 | 每次违规扣 0.05，最多扣两次。 |

替代商品裁判用 DeepSeek Flash 对目录证据给出结构化判定。一次判定只允许选择一个可购买规格，避免把多个选项的属性拼成一个商品。裁判结果按题目、候选、模型、提示和候选内容生成缓存键，通过 SQLite 持久化，文件锁避免多个 rollout 对相同键重复请求。 [轨迹奖励和裁判实现](agentic_rl/grounded_reward.py)

### 5. 从工具轨迹定位问题

逐轮核对历史检索返回的偏好证据、商品搜索词、候选详情和提交结果，定位偏好是否在查询改写时丢失，以及提交前是否完成必要的候选核验。 [轨迹导出](src/export_trace_for_review.py) · [环境规则](src/util/shopping_rules.py)

### 6. Beacon 按阶段做长程信用分配

#### 为什么要把信用分到回合

读取历史、构造搜索词、核验候选和提交推荐是相互依赖的决策。普通 GRPO 把同一个轨迹级优势分配给整条轨迹的生成词元。因此，即使历史检索已找齐偏好，后续搜索遗漏约束也会让前面的检索回合收到较低的全局优势。Beacon 用对应阶段的工具返回评价这些中间动作，并保留全局优势评价最终推荐和过程合规性。 [全局奖励](agentic_rl/grounded_reward.py) · [局部奖励](agentic_rl/beacon_training/reward.py)

#### 如何计算和应用

![BEACON 论文算法图，上半部分展示阶段内奖励折扣，下半部分展示两种尺度的优势估计与叠加](pic/Milestone-Guided%20Policy%20Learning%20for%20Long-Horizon%20Language%20Agents.png)

论文图 3 上半部分用颜色区分里程碑阶段，绿色状态表示已达成里程碑，红色箭头表示在该阶段内按 $\gamma$ 向前折扣回传。中间那条轨迹最终失败，前两个阶段仍可提供训练信号。下半部分从左到右展示如何用整条轨迹的结果计算全局优势、把不同轨迹中对应同一里程碑的阶段归组计算局部优势，再将二者叠加到对应动作。 [BEACON 论文图 3](https://arxiv.org/html/2605.06078v1#S3.F3)

PrefTrace 用真实工具返回给**记忆检索**和**商品搜索与核验**两个阶段评分。Beacon 与标准 GRPO 从同一 SFT 检查点启动。

1. **记录阶段进展。** 首次有效商品搜索之前，记忆阶段按智能体实际看到的用户消息计算标注偏好的覆盖率。商品阶段跟踪搜索返回的候选，并根据查看到的商品详情判断匹配程度。工具数据不足以可靠评分时，该阶段可以缺分；能够判定的失败保留零分。 [阶段评分](agentic_rl/beacon_training/reward.py)
2. **按图中红色箭头回传。** 本项目用阶段首次达到最高分 $r^*$ 的回合 $t^*$ 作为回传终点。该阶段在此之前及当时参与的工具回合获得 $r_t=r^*\gamma^{t^*-t}$，默认 $\gamma=0.95$。离最高分回合越近，获得的奖励越大。 [阶段折扣](agentic_rl/beacon_training/advantages.py)
3. **像图下方一样计算两种优势。** 全局优势来自同题各条轨迹的完整 GRPO 奖励。局部优势先求每条可评分轨迹在该阶段的回合奖励均值，再把同题同阶段的各条轨迹等权平均，得到基线 $b_{q,p}$。每个参与回合的局部优势为 $r_t-b_{q,p}$。以跑鞋为例，即使最后选错尺码，前面找齐偏好的记忆回合仍可能高于同题记忆阶段的基线。 [组内基线](agentic_rl/beacon_training/advantages.py)
4. **将合成优势用于对应的回合。** 训练时把 $\lambda(r_t-b_{q,p})$ 加到全局 GRPO 优势上，默认 $\lambda=1$。局部优势只落在对应助手回合中由模型生成、且 `response_mask` 标记为有效的词元上。 [回合追踪](agentic_rl/beacon_training/tool_loop.py) · [优势叠加](agentic_rl/beacon_training/trainer.py)

### 7. 业务测试

测试集由 **100 道购物题**组成。业务评测入口检查每题恰有一条完整轨迹，并同时输出全体题目的平均交互步数与通过题目的平均交互步数。 [评测入口](scripts/eval/run_qwen3_agent.sh) · [业务测试结果](#100-题业务测试结果)

### 8. 项目结构

| 目录或入口 | 职责 |
| --- | --- |
| `src/mem/`、`src/tools/`、`src/agent/`、`src/util/` | 记忆和商品工具、智能体交互及轨迹解析 |
| `agentic_rl/`、`agentic_rl/beacon_training/` | veRL 适配、全局奖励、工具循环与 Beacon 信用分配 |
| `scripts/data/` | 合成对话和购物题，构建记忆与商品索引 |
| `scripts/sft/` | 教师轨迹采样、SFT 数据构建和 LoRA 训练 |
| `scripts/rl/` | GRPO 与 Beacon 训练 |
| `scripts/eval/` | 智能体轨迹采样和业务评测 |
| `scripts/repro/` | 复现实验的数据准备和训练 |
| `resource/` | 对话模板 |
| `install.sh`、`requirements.txt` | 安装入口和依赖 |

## 安装与运行

以下命令从 `PrefTrace/` 根目录执行。也可以从其他目录按实际路径启动 `scripts/` 下的脚本，脚本中的相对数据、模型和输出路径均以 `PrefTrace/` 为基准。

### 安装依赖

建议使用 Python 3.11。

```bash
bash install.sh
```

代码从环境变量读取模型服务凭据。使用兼容 OpenAI 的接口时，设置以下变量。

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...
```

请将凭据和私有服务地址保存在本地环境中，避免提交到仓库。

### 准备数据与索引

从 Hugging Face 下载所需的 Shopping Companion 数据文件，放入版本控制已忽略的 `data/`。数据卡说明了准备步骤和可用文件。 [数据卡](https://huggingface.co/datasets/yuzhan2205/Shopping-companion)

将对话文件保存为 `data/shopping_companion_s_cleaned.jsonl`，然后构建记忆索引并启动服务。

```bash
bash scripts/data/run_mem_preprocess.sh
```

将商品目录保存为 `data/products.jsonl`，然后构建商品索引并启动服务。也可通过 `PRODUCTS_FILE=/path/to/products.jsonl` 指定商品目录文件。

```bash
bash scripts/data/run_product_preprocess.sh
```

### 运行智能体与评测

先启动记忆、商品和模型服务。评测默认访问 `http://127.0.0.1:8000/v1`，模型服务名为 `Qwen3-1.7B`。评测不同检查点时，请为各自的服务设置不同的 `SHOPPING_MODEL` 或 `ROLLOUT_DIR`，避免复用已有轨迹。

```bash
bash scripts/eval/run_qwen3_agent.sh
```

脚本默认在准备好的单品推荐测试集上使用原生工具调用，结果写入 `data/preftrace/business/`。可用 `REF_FILE` 和 `ROLLOUT_DIR` 指定题目划分和输出目录。工具服务默认部署在本机，可用 `MEM_BASE_URL`、`PRODUCT_BASE_URL` 和 `REWARD_BASE_URL` 等变量覆盖各服务地址。

教师采集使用 `teacher_prompt`。SFT 导出先校验原始教师提示词，再在分词前换成 `one_stage_prompt`。GRPO、BEACON 和常规评测也使用后者，不指定记忆会话或候选商品的最低查看数量。环境仍执行原有约束。旧轨迹可直接重新导出，无需重新采样。旧的分词缓存需要重建，训练时会核对 `summary.json` 中的 `training_prompt`。各阶段都使用原生工具调用。同一回合请求多个工具时，环境返回错误并跳过所有调用。调用未知工具、格式错误或参数无效时，当前轨迹终止。推荐时，用 `recommend_product` 提交一件已核验的商品和推荐理由，环境会生成最终文本及 `@REC::product_id@` 标记。用 `finish_without_purchase` 请求结束且不推荐商品。SFT 监督工具调用，包括终止动作。

#### 轨迹格式

提示词和模型输出以原始字符串保存，包括空白和换行。JSON 和 JSONL 文件将换行编码为 `\n`，读取时恢复。工具结果以结构化对象存储，每步的模型输入保留原样序列化的工具消息。用于展示或训练的格式转换写入派生文件。

用以下命令按时间顺序导出一条单阶段轨迹。

```bash
python src/export_trace_for_review.py ROLLOUT.jsonl --line 1 --output sample/review.json
```

导出的文件先显示系统消息和用户消息，再依次展示各条助手消息和工具返回。导出器将结构化工具结果呈现为 JSON 对象，并转换可识别的旧版文本结果。源 JSONL 保留原始消息，用于回放和训练。

### 复现实验与强化学习

将 `OPENAI_API_KEY` 设置为 DeepSeek API 密钥，再运行 `bash scripts/repro/run_repro_agent.sh`，即可复现单阶段 DeepSeek Flash 实验。脚本构建本地索引、运行教师和评估器，并将 `sft.json`、`train.parquet` 和 `test.parquet` 写入 `data/repro_flash_single_product_one_stage/`。每道单品题对应一条 GRPO 输入。小样本试跑默认使用 10 份历史，可通过 `NUM_HISTORIES`、`TEST_HISTORIES`、`NUM_PREFERENCES` 和 `RUN_DIR` 调整。记忆与工具奖励服务需要完整对话历史，复现时请将同一批次的 JSONL、索引和 Parquet 划分一起保存。

教师轨迹的分词导出、SFT 和 RL 默认使用同一基座目录。GRPO 和 Beacon 的默认运行目录分别为 `data/preftrace/grpo/Qwen3-1.7B` 和 `data/preftrace/beacon/Qwen3-1.7B`，避免复用其他基座的合并权重。

复现脚本默认用 `models/Qwen3-1.7B` 下的官方权重启动 SFT 和 GRPO。可用 `BASE_MODEL` 指定其他本地权重。准备好数据、训练环境和 GPU 后，运行 `bash scripts/repro/run_repro_train.sh`。脚本训练并合并 LoRA 适配器，启动商品、记忆和奖励服务，再从合并后的模型启动 GRPO。设置 `USE_SFT=0` 可直接从基座启动 GRPO。检查点默认保存到 `$RUN_DIR/checkpoints/grpo/<base-model-name>`。数据准备和训练应使用同一个 `RUN_DIR`。 [官方模型](https://huggingface.co/Qwen/Qwen3-1.7B)

强化学习入口需要单独安装兼容的 veRL 环境。已验证的 Qwen3 GRPO 环境使用 veRL 0.6.1 和 SGLang 0.5.5。可用 `LLAMAFACTORY_CLI` 和 `VERL_PYTHON` 分别指定 SFT 和 GRPO 所用的程序。 [veRL 项目](https://github.com/volcengine/verl)

也可用 `agentic_rl/data_preprocess.py` 准备训练和验证 Parquet，再直接从 `agentic_rl/` 启动 GRPO。

```bash
cd agentic_rl
MODEL_PATH=/path/to/model \
TRAIN_FILE=/path/to/train.parquet \
VAL_FILE=/path/to/validation.parquet \
OUTPUT_DIR=/path/to/checkpoints \
bash run_grpo.sh
```

`NUM_GPUS` 默认为 8。可在命令末尾追加 Hydra 配置项。

## 许可证

本仓库源代码采用 Apache License 2.0。 [许可证正文](LICENSE)

Shopping Companion 数据集及第三方资源适用各自的许可条款。 [数据卡](https://huggingface.co/datasets/yuzhan2205/Shopping-companion)
