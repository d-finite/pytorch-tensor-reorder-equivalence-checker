# PyTorch 张量重排等价性检查器

> 本仓库是北京大学 2026 年秋季学期[《软件分析技术》](https://xiongyingfei.github.io/SA_new/2026/materials.html)的自选课程项目。

把多头注意力里的两步重排合成一步，能省掉一次转置吗？假设每个 token 有 4 个通道，要拆成 2 个注意力头。

```python
# x 的形状为 [B, T, 4]，B 是批大小，T 是序列长度
a = x.reshape(B, T, 2, 2).transpose(1, 2)
b = x.reshape(B, 2, T, 2)
```

两种写法的输出形状都是 `[B, 2, T, 2]`。只测单个 token，连数值都一样。换成 3 个 token，第二种写法就会把第一个 token 的部分通道当成第二个 token 的数据。

`torch-reorder` 读取两段函数的源码，在给定的输入尺寸范围内，用 Z3 检查每个输出位置是否都来自同一个输入位置。发现差异时，它会给出触发问题的输入形状和具体下标。

**[阅读项目报告](REPORT.md)** · 报告从这个例子出发，解释怎样追踪元素来源，以及如何用 PyTorch 验证注意力拆头、图像分窗和视频重排等 14 对函数。

## 试一下

在仓库根目录运行，需要 Python 3.10 或更新版本。静态检查只依赖 Z3。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
torch-reorder examples/attention.py split direct --shape 1,3,4
```

这条命令比较上面两种写法对应的 [`split` 和 `direct`](examples/attention.py)，输入形状为 `[1, 3, 4]`。

```text
DIFFERENT (values)
shapes examined: 1/1
input shape: (1, 3, 4)
outputs: (1, 2, 3, 2) vs (1, 2, 3, 2)
at output[0, 0, 1, 0]
  left  reads input[0, 1, 0]
  right reads input[0, 0, 2]
```

下标从 0 开始。这个位置应该读第二个 token 的第一个通道，改写后却读到了第一个 token 的第三个通道。检查发现差异时，命令按约定返回 **1**。

## 换一组输入

```sh
torch-reorder examples/attention.py split fast_path --shape 1:2,1:8,2:8:2
torch-reorder examples/windows.py untouched round_trip --shape 8,224,224,96
```

每个轴写固定正整数或 `下界:上界[:步长]`，上界可取。第一条命令检查 2 × 8 × 4 = 64 种形状，第二条检查一次图像分窗和还原。两条都应输出 `EQUIVALENT`。

检查自己的代码时，把两段重排逻辑各写成接收一个张量的顶层函数。若函数分属两个文件，用 `torch-reorder old.py f f --other new.py --shape 2,8,64`。加 `--json` 可读出结构化结果。

| 输出 | 退出码 | 含义 |
| --- | ---: | --- |
| `EQUIVALENT` | 0 | 给定范围内，两边都能正常返回，形状和所有元素来源相同 |
| `DIFFERENT` | 1 | 有具体反例。差异可能在可执行性、输出形状或元素来源 |
| `UNKNOWN` | 2 | 存在未能判定的输入，且没有确认的反例。参数或文件错误也返回 2，错误信息写入标准错误 |

## 支持范围

- 正维度、行主序连续的普通输入张量。只比较输出形状和元素，忽略存储共享、输出步长、梯度和性能。
- 支持张量方法 `reshape`、`view`、`permute`、`transpose`、`flatten`、`contiguous()`，以及 `torch.reshape`、`torch.permute`、`torch.transpose`、`torch.flatten`。使用位置参数，`flatten` 也接受 `start_dim` 和 `end_dim`。
- 函数体可使用 `.shape`、`.size()`、维度运算、解包、局部赋值、按尺寸判断的 `if` 和提前返回。文件中可放函数定义、文档字符串和 `import torch`。暂不处理循环、张量数值分支、任意函数调用及原地修改。
- 一次最多检查 4,096 种输入形状。每次求解默认限时 2 秒，可用 `--timeout-ms` 调整。两边同时形状非法时，该输入记为未判定。

## 用 PyTorch 复验

默认只读源码。**仅对可信文件使用 `--replay`**，它会执行源码，用 CPU 创建带唯一编号的输入，核对检查器给出的反例。回放上限为 100 万个元素。

```sh
python -m pip install '.[replay]'
torch-reorder examples/attention.py split direct --shape 1,3,4 --replay
```

最后一行应确认实际读到了 4 和 2。要复现实验，在仓库根目录运行以下两条命令。未安装 PyTorch 时，第一条会跳过独立回放测试，第二条需要 PyTorch。

```sh
python -m unittest discover -s tests -v
python -m examples.study
```
