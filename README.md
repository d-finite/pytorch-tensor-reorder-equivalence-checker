# PyTorch 张量重排等价性检查器

> 本仓库是北京大学 2026 年秋季学期[《软件分析技术》](https://xiongyingfei.github.io/SA_new/2026/materials.html)的自选课程项目。

**[阅读课程项目报告 · PyTorch 张量重排的有界等价性检查](REPORT.md)**

两段重排代码得到的张量形状和步长都相同，里面的元素会不会已经错位？

以一张 2 × 4 的图像为例。按 2 × 2 的窗口分组，第一个窗口应该取到左边两列。若直接把连续四个数放在一起，取到的却是第一行。两种写法得到的张量都有两个窗口，每个窗口都有四个元素。

| 输入图像 | 按窗口分组 | 每四个元素分组 |
| :---: | :---: | :---: |
| `0  1 │ 2  3` | `0 1 4 5` | `0 1 2 3` |
| `4  5 │ 6  7` | `2 3 6 7` | `4 5 6 7` |

`torch-reorder` 从 Python 源码推导两段函数的下标映射，用 Z3 找出它们从不同输入位置取值的输出坐标。上例中，第一个窗口的第三个元素分别取自输入的 4 和 2。

在注意力拆头与合头、图像分窗、视频重排共 14 对函数上，我用 PyTorch 逐尺寸核对了 1,312 次。只比较最终形状和步长时有 270 次漏报、12 次误报。追踪元素来源后，这批样例上的判断全部与实际执行一致。[报告](REPORT.md)给出了判定条件、分析方法、对照实验和结论的适用范围。

## 运行与复现

<details>
<summary>安装与使用范围</summary>

在仓库根目录运行，需要 Python 3.10 或更新版本。静态检查只依赖 Z3。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
torch-reorder examples/windows.py windows four_in_a_row --shape 1,2,4,1
```

这条命令比较上面的 [`windows` 和 `four_in_a_row`](examples/windows.py)。输入形状为 `[1, 2, 4, 1]`，依次表示批大小、图像高度、宽度和通道数。

```text
DIFFERENT (values)
shapes examined: 1/1
input shape: (1, 2, 4, 1)
outputs: (2, 4, 1) vs (2, 4, 1)
at output[0, 2, 0]
  left  reads input[0, 1, 0, 0]
  right reads input[0, 0, 2, 0]
```

下标从 0 开始。检查发现差异时，命令按约定返回 **1**。

### 换一组输入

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

### 支持范围

- 正维度、行主序连续的普通输入张量。只比较输出形状和元素，忽略存储共享、输出步长、梯度和性能。
- 支持张量方法 `reshape`、`view`、`permute`、`transpose`、`flatten`、`contiguous()`，以及 `torch.reshape`、`torch.permute`、`torch.transpose`、`torch.flatten`。使用位置参数，`flatten` 也接受 `start_dim` 和 `end_dim`。
- 函数体可使用 `.shape`、`.size()`、维度运算、解包、局部赋值、按尺寸判断的 `if` 和提前返回。文件中可放函数定义、文档字符串和 `import torch`。暂不处理循环、张量数值分支、任意函数调用及原地修改。
- 一次最多检查 4,096 种输入形状。每次求解默认限时 2 秒，可用 `--timeout-ms` 调整。两边同时形状非法时，该输入记为未判定。

</details>

<details>
<summary>用 PyTorch 回放反例并复现实验</summary>

先按上面的步骤安装检查器。默认只读源码。**仅对可信文件使用 `--replay`**，它会执行源码，用 CPU 创建带唯一编号的输入，核对检查器给出的反例。回放上限为 100 万个元素。

```sh
python -m pip install '.[replay]'
torch-reorder examples/windows.py windows four_in_a_row --shape 1,2,4,1 --replay
```

最后一行应确认实际读到了 4 和 2。要复现实验，在仓库根目录运行以下两条命令。未安装 PyTorch 时，第一条会跳过独立回放测试，第二条需要 PyTorch。

```sh
python -m unittest discover -s tests -v
python -m examples.study
```

</details>
