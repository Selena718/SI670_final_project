# 代码导读

这份文件用中文解释整个项目的代码。代码里的注释是英文的，因为老师和助教要看代码。这份导读不用提交，可以在 `.gitignore` 里加上它，也可以直接删掉。

---

## 一、整体流程

```
原始 CSV ──► data_prep.py ──► features.py ──► clustering.py ──► leakage_checks.py
（长表）      清洗 + 宽表        滞后特征 + 目标     k-means 趋势聚类     自动检查有没有泄漏
                                + 按时间切分
                                    │
                                    ▼
            baselines.py   models.py              evaluate.py       interpret.py
            两个简单基线    4 个模型 + 网格调参      各种指标 + 图        系数 / 特征重要性
                                    │
                                    ▼
                        run_pipeline.py 按顺序把上面全部跑一遍
```

**运行顺序：**

1. `pip install -r requirements.txt`
2. 把下载的 CSV 放到 `data/raw/Nutrition_Physical_Activity_and_Obesity_BRFSS.csv`
3. `python src/explore_data.py`：先看数据长什么样，检查问题编号对不对
4. `python run_pipeline.py --quick`：用很小的参数网格，大约 2 分钟，确认能跑通
5. `python run_pipeline.py`：正式运行，报告用这一次的结果，大约 15–30 分钟，最慢的是随机森林的网格搜索

---

## 二、每个文件在做什么

### `config.py`（所有设置都在这里）
年份、阈值、文件路径、交叉验证怎么分组，全部集中在这一个文件里。想改设置只改这里，不用去翻其他文件。

最可能要改的几项：
- `QUESTION_NAMES`：问题编号和简称的对应关系。先跑 `explore_data.py` 核对。
- `RISE_THRESHOLD_PP = 2.0`：上升多少个百分点算"上升"。
- `CV_GROUP_BY = "state"`：交叉验证时同一个州的所有人群放在同一折。原因见下面第三部分第 3 点。
- `TARGET_MODE = "change"`：模型学的是"变化量"还是"水平值"。

### `src/data_prep.py`（Ruoyu）
1. `load_raw`：读 CSV，把列名统一成小写。CDC 不同时间下载的列名会有细微差别，比如有的版本列名末尾带空格，统一以后后面的代码不受影响。
2. `clean_long`：
   - 删掉全国合计 "US"；
   - 把 "Gender" 统一叫 "Sex"；
   - 删掉 "Data not reported"；
   - 给每个人群一个 ID，比如 `OH|Income|Less than $15,000`；
   - 检查 Q036 确实是肥胖率那道题。
3. `make_wide`：长表转宽表，每行是"一个人群的一年"。
   - 每个人群每一年都补一行，缺的年份填空值。这样后面 `shift(2)` 才真的代表"两年前"，而不是"往上两行"。
   - 饮食和运动题只在奇数年问，偶数年用前一年的值补上，**只往前补，不往回补**，未来的数据不会跑进特征里。

### `src/features.py`（Ruoyu）
- **特征（都来自 t 年及以前）：**
  - t、t−2、t−4 年的肥胖率；
  - t−4 到 t 的斜率；
  - 超重率；
  - t 年的饮食和运动比例；
  - 置信区间宽度、样本量的对数；
  - 州、地区、分组维度、分组取值。
- **目标（都来自 t+2 年）：**
  - `y_level`：t+2 年的肥胖率；
  - `y_change`：t+2 年减 t 年；
  - `y_rise`：是否上升 ≥ 2 个百分点。

  这些列名都以 `y_` 或 `target_` 开头，防止误当成特征用。
- **`time_split`：** 测试集是最后两个目标年。训练集的目标年必须早于"第一个测试预测发出的那一年"。比如数据到 2024 年，测试集是 2023、2024，训练集是 ≤ 2021。

### `src/leakage_checks.py`（Ruoyu）
每次运行自动做四项检查，有问题会直接报错停下：
1. 随机抽 300 行，回原表核对滞后值和目标值是否对得上；
2. 特征里没有任何目标列；
3. 训练标签在测试预测发出之前就已经知道；
4. k-means 只用了 t−4 到 t 的数据。

### `src/clustering.py`（Xinyi）
- 每行取 t−4 到 t 的 5 个肥胖率，减去这 5 个数的平均值。减掉平均值是为了只留下"形状"，去掉"高低"。
- 在训练集上试 k = 2 到 8，画肘部图和轮廓系数图，自动选轮廓系数最高的 k。
- 聚类中心按"上升幅度"重新编号：`trend_0` 是下降最多的形状，编号越大上升越多。这样报告里比较好描述。
- 测试集只做 `predict`（分到最近的中心），不会重新拟合。

### `src/baselines.py`（Yiting）
- **Persistence（沿用上一期）：** 预测值 = t 年的值。
- **Linear trend（线性外推）：** 用 t−2、t−1、t 三个点拟合一条直线，延长两年。
- **分类任务里：** persistence 永远预测"不上升"；linear trend 在外推变化量 ≥ 2 时预测"上升"。

### `src/models.py`（Yiting：Ridge/逻辑回归、kNN；Xinyi：树模型）
- 所有模型用同一套预处理：
  - 中位数填补缺失值，并加一列 0/1 表示"原来是否缺失"，也就是 proposal 里说的 masking indicator；
  - 标准化；
  - 类别变量做 one-hot。
- 回归：Ridge、kNN、随机森林、梯度提升（装了 LightGBM 就用 LightGBM，没装就用 sklearn 的 HistGradientBoosting）。
- 分类：逻辑回归、kNN、随机森林、梯度提升。罕见类别用 `class_weight="balanced"` 加大权重。
- 调参：`GridSearchCV` + 5 折 `GroupKFold`，只在训练集上做。
- 样本权重是样本量，样本大的行权重更高。kNN 不支持权重，所以 kNN 不加权。

### `src/evaluate.py`（Yiting）
- 回归指标：MAE、RMSE、按样本量加权的 MAE。分别在全部测试行和"可靠行"（置信区间宽度 ≤ 10）上计算。
- 按分组维度算 MAE，以及在 Income、Race/Ethnicity 内部按具体取值算 MAE。
- `success_check`：检查 proposal 里写的成功标准，也就是模型 MAE 比两个基线中更好的那个低 ≥ 10%，整体、Income、Race/Ethnicity 三个范围都要满足。
- 画图：MAE 柱状图、按维度的分组柱状图、预测值对真实值散点图、PR 曲线。

### `src/interpret.py`（Xinyi）
- Ridge 系数：特征标准化后的系数，带正负号。
- 树模型的 `feature_importances_`。
- "分组重要性"：把 one-hot 拆出来的列加回原来的特征，比如州的 54 列加成一个 "state"。

  注意：Ridge 的分组重要性会偏向取值多的类别变量（州有 54 列，系数相加自然就大）。表里的 `n_columns` 列记录了加了多少列，写报告时要提一句。
- 所有输出都提醒：重要性不等于因果。

### `run_pipeline.py`
按顺序调用以上所有步骤，额外还做了：
- **聚类消融：** 每个模型都跑"加聚类特征"和"不加"两个版本，比较效果；
- **选最佳模型：** 按交叉验证误差选，不按测试误差选，按测试误差选也算一种泄漏；
- **敏感性分析：** 去掉 2020 年数据重新跑一遍，沿用主分析调好的参数。

---

## 三、教授的反馈在代码里怎么体现

1. **"人群定义要一致"**
   - 每个单位都是 CDC 原表里的一个分组：州 × 一个分组维度 × 一个取值。我们不自己拼交叉组合。代码见 `config.py` 第 4 部分和 `data_prep.clean_long`。
   - 这已经是数据能支持的最细粒度（"most granular data possible"），因为 CDC 原表本身就没有交叉组合。
   - 所有维度放进同一个模型，"维度"和"取值"作为特征，再看特征重要性。重要性不等于因果，这一点 `interpret.py` 的说明和图标题都写了。
2. **"聚类不要包含目标变量"**
   - k-means 只用 t−4 到 t 的数据，`leakage_checks.check_cluster_inputs` 每次都会检查；
   - k-means 只在训练集上拟合，k 也只用训练集来选。

**另一个相关的细节：** 同一个州的不同分组其实是同一批受访者。比如一个人既在"女性"那行，也在"低收入"那行。所以交叉验证默认按州分组（`CV_GROUP_BY = "state"`），比 proposal 里写的"按人群分组"更严格。报告里可以写成"为避免同一州的样本重叠，我们按州分组"。

---

## 四、结果文件和报告章节的对应关系

| 报告章节 | 用哪些输出 |
| --- | --- |
| Dataset / Methods | `eda_questions.csv`、`eda_strata.csv`、`eda_rows_by_question_year.csv`、`eda_two_year_change_hist.png` |
| Methods（聚类） | `kmeans_elbow_silhouette.png`、`cluster_trend_shapes.png`、`kmeans_centers.csv` |
| Evaluation（主结果） | `regression_overall.csv`、`regression_mae_all_models.png`、`pred_vs_actual_best.png` |
| Evaluation（分人群） | `regression_mae_by_category.csv/.png`、`regression_mae_by_income.csv`、`regression_mae_by_race_ethnicity.csv` |
| Evaluation（成功标准） | `success_check.csv` |
| Evaluation（分类） | `classification_metrics.csv`、`classification_pr_curves.png` |
| Discussion（特征） | `importance_*.png/.csv`、`importance_grouped_comparison.png` |
| Discussion（取舍） | `cluster_ablation.csv`、`sensitivity_no_2020.csv`、`regression_overall.csv` 中的 reliable 行 |
| 附录 | `best_settings.json`（最终参数）、`test_predictions.csv`（每行的预测） |

---

## 五、用真数据跑之前要确认的事

1. 跑 `explore_data.py`，对照打印出来的问题列表，检查 `config.py` 里 `QUESTION_NAMES` 的简称是否正确。这些简称我是凭记忆写的，没有用真数据核对过。
2. 看数据最后一年是哪年。测试年份是自动算的，最后两年当测试集，不需要手动改。
3. 如果 k-means 自动选了 k = 2，形状可能太粗。可以看 `kmeans_elbow_silhouette.png`，觉得 3 或 4 更合理的话，在 `config.py` 里设 `KMEANS_K_FIXED = 4`。
4. 如果 LightGBM 装不上也没关系，代码会自动换成 HistGradientBoosting。但 HistGradientBoosting 没有 `feature_importances_`，梯度提升的重要性图会被跳过。
