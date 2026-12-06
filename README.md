# House Price Prediction (Ames, Kaggle)

基于 Kaggle Ames 房价数据集的房价预测项目：1460 条房源数据，81 个原始特征。

## 技术栈
Python / pandas / NumPy / scikit-learn / Matplotlib

## 项目流程与关键决策

### 1. 数据清洗
- 删除缺失率 &gt;80% 的 4 列（PoolQC / MiscFeature / Alley / Fence）
- 类别型缺失填 "None"（查 data_description 确认缺失 = 无该设施，如 FireplaceQu）
- 数值型缺失用中位数填补（房价右偏，中位数比均值更稳健）
- 散点图定位并剔除 2 条异常记录（面积 &gt;4000 但价格 &lt;30 万）

### 2. EDA
- SalePrice 偏度 1.88，log1p 变换后降至 0.12，分布接近正态
- 相关性分析：OverallQual (0.80)、GrLivArea (0.73) 为房价核心驱动因素

### 3. 特征工程
- 构造 3 个衍生特征：TotalSF（总面积）、HouseAge（房龄）、HasFireplace（有无壁炉）
- 独热编码后特征维度 251

### 4. 建模与评估（5 折交叉验证）
| 模型 | CV-RMSE |
|------|---------|
| 岭回归 (Ridge, alpha=10) | 0.1152 |
| 随机森林 (200 棵树) | 0.1386 |

- 岭回归略优，说明房价与核心特征以线性关系为主
- 随机森林测试集 **MAPE = 10.3%**

### 5. 结论
- 特征重要性排名：**自构特征 TotalSF 第一**，OverallQual 第二
- 验证了特征工程的有效性

## 踩坑记录
- `&` 连接多个筛选条件时，每个条件必须加括号（运算符优先级）
- 修改数据的单元格重复执行会累积效果（log 被变换多次导致 RMSE 异常），
  需 Kernel → Restart & Run All 干净重跑

## 后续优化
- XGBoost / LightGBM 对比
- 特征选择降维
- Kaggle 提交打榜
