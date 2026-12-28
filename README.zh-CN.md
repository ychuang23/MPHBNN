# MPHBNN

[English](README.md) · [数据格式与公式](docs/data.md) · [训练指南](docs/training.md) · [MIT 许可证](LICENSE)

MPHBNN 用于预测不同应变率和温度下的流动应力及其不确定性。模型将冻结的低保真网络输出作为特征，输入单个高保真贝叶斯网络。训练时采用异方差高斯负对数似然和参数先验，并对流动应力随应变率升高而降低、塑性耗散为负这两种情况施加惩罚。

**本研究涉及保密项目，公开范围限于方法实现及配套文档。**
代码采用 MIT 许可证，第三方依赖遵循各自的许可。

> [!IMPORTANT]
>
> **出于项目保密要求，演示程序生成的数据和材料参数均为虚构示例，预测结果仅作占位展示，与实际试验数据、材料参数及论文计算结果无关。研究者使用自有数据开展实验。**

## 首次运行

在独立的 Python 3.9 及以上版本环境中，进入仓库根目录运行合成数据示例。

```bash
python -m pip install ".[plots]"
python -m stressbench demo --plots
```

`runs/demo/input` 提供输入模板，`runs/demo/results` 保存表格和图形。示例使用随机基线权重和模拟预测值，仅用于检查流程。再次运行可加 `--out runs/demo2`。只做数值评估时，执行 `python -m pip install .` 并省略 `--plots`，仅需 NumPy。

## 使用自有数据训练与评估

按[数据格式](docs/data.md)在 `data/` 中准备四个文件。`low.csv` 和 `high.csv` 用于训练，`query.csv` 保存留出的测试观测，`parameters.json` 提供本构参数及各工况的弹性模量。应变率用 s⁻¹，温度用 K，应力和弹性模量用 MPa。评估新工况下的预测能力时，应在训练和调参前按工况留出整条曲线。

用 `python -m pip install ".[train]"` 安装 PyTorch。贝叶斯训练还需按[训练指南](docs/training.md)安装 [heteroscedastic-nn](https://github.com/aleximmer/heteroscedastic-nn) 提供的研究版 ASDL 和 Laplace。选用新输出目录，依次运行以下命令。

```bash
python -m stressbench train --input data --out runs/fit/networks.npz
python -m stressbench bayes --input data --features runs/fit/networks.npz --out runs/fit/cases.csv --run-info runs/fit/run.json
python -m stressbench evaluate --input data --networks runs/fit/networks.npz --cases runs/fit/cases.csv --out runs/fit/results --plots
```

1. `train` 训练 DNN 和 MFNN 基线，导出包含低保真网络的权重文件。
2. `bayes` 训练 MPHBNN，按训练集边际似然选择模型，导出预测结果。可选的 `--run-info` 文件记录运行设置和模型选择信息，不含权重。
3. `evaluate` 在相同测试点上比较 MPHBNN、DNN、MFNN、JC、JC-W、JC-ZA 和 Poly。已有权重及预测文件时可直接执行这一步。

## 数值约定

- **训练设置**　默认使用 CPU，每阶段训练 25,000 轮，批量大小为 256。使用支持 CUDA 的 PyTorch 时，可加 `--device cuda --cuda-graphs`。`demo` 和 `train` 的默认随机种子为 42，`bayes` 为 711。
- **先验精度**　本实现将各层输入维数除以 8/7，得到首层初值 3.5、其余层初值 28。可用 `--prior-fan-in-divisor` 或 `--prior-precision` 改变初始化方式，两者互斥。先验优化器默认使用 `--evidence-lr 0.05 --evidence-lr-min 0.05`。
- **后验计算**　更新边际似然时默认复用 KFAC 特征值，并在 CPU 上重建最终后验。可分别用 `--no-cached-evidence` 和 `--no-cpu-posterior` 关闭这两项设置。
- **预测区间**　默认从 KFAC 近似的 Laplace 后验中抽取 128 组参数，所有工况共享同一批样本。`--inference kfac` 可直接计算线性化预测的解析矩。两种方式均采用双侧逐点 99% 高斯预测区间 $\mu \pm \Phi^{-1}(0.995)\sigma$。总预测标准差 $\sigma$ 为认知方差与观测噪声方差之和的平方根。

## 读取结果

`metrics_by_case.csv` 给出各工况的 MAE 和 RMSE，`metrics_summary.csv` 对各工况等权汇总。可用 `predictions.csv` 定位逐点偏差，结合 `coverage.csv` 的实测覆盖率和 `interval_diagnostics.csv` 的区间全宽、两侧越界点数及区间评分判断预测区间的表现。

`--reference` 可核对已有指标汇总表。`--limits` 默认逐工况检验 MPHBNN 的两项误差上限，增加 `--limit-scope mean` 后按工况等权均值检验。运行 `python -m unittest discover -s tests -v` 执行测试。

## 相关论文

[Wide-range constitutive modeling with multi-fidelity physics-guided neural network](https://doi.org/10.1016/j.ijmecsci.2026.111146)

*International Journal of Mechanical Sciences*, 311 (2026), 111146. [DOI 10.1016/j.ijmecsci.2026.111146](https://doi.org/10.1016/j.ijmecsci.2026.111146)
