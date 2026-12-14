# PyTorch 张量重排等价性检查器

> 北京大学 $`2026`$ 年秋季学期[《软件分析技术》](https://xiongyingfei.github.io/SA_new/2026/materials.html)自选课程项目

**[阅读课程项目报告 · PyTorch 张量重排的有界等价性检查](REPORT.md)**

两段代码得到的张量，形状和步长都相同，里面的元素还会错位吗？

以一张 $`2\times 4`$ 的图像为例。按 $`2\times 2`$ 的窗口分组，第一个窗口应该取到左边两列。如果直接把每 $`4`$ 个连续的元素放在一起，取到的却是第一行。

| 输入图像 | 按窗口分组 | 按原顺序分组 |
| :---: | :---: | :---: |
| $`0,1\mid 2,3`$ | $`0,1,\mathbf{4},\mathbf{5}`$ | $`0,1,\mathbf{2},\mathbf{3}`$ |
| $`4,5\mid 6,7`$ | $`2,3,6,7`$ | $`4,5,6,7`$ |

`torch-reorder` 从 Python 源码推导每个输出元素来自哪里。化简后仍不能直接判等时，它会用 Z3 寻找一处错位。上例中，最早的差异在第一个窗口的下标 $`2`$ 处，按窗口分组读到 $`4`$，按原顺序分组读到 $`2`$。

我们用拆分和合并注意力头、图像分窗、视频重排构造了 $`14`$ 对函数，逐个尺寸与 PyTorch 对照了 $`1{,}312`$ 次。只比较形状和步长，有 $`270`$ 次漏报、$`12`$ 次误报。我们还用 Torchvision 和 Swin Transformer 中的[两个原函数](examples/upstream.py)分别对照了[自己的改写](examples/rewrites.py)，另做了 $`172`$ 次比较。检查器在两组实验中的判定都与实际执行一致。

## 运行与复现

<details>
<summary>安装与使用范围</summary>

在仓库根目录运行，需要 Python $`3.10`$ 或更新版本。静态检查只依赖 Z3。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
torch-reorder examples/windows.py windows four_in_a_row --shape 1,2,4,1
```

这条命令比较上面的 [`windows` 和 `four_in_a_row`](examples/windows.py)。输入形状为 $`[1,2,4,1]`$，依次表示批大小、图像高度、宽度和通道数。

```text
DIFFERENT (values)
shapes examined: 1/1
input shape: (1, 2, 4, 1)
outputs: (2, 4, 1) vs (2, 4, 1)
at output[0, 2, 0]
  left  reads input[0, 1, 0, 0]
  right reads input[0, 0, 2, 0]
```

下标从 $`0`$ 开始。发现差异时，命令的退出码为 $`1`$。

### 换一组输入

```sh
torch-reorder examples/attention.py split fast_path --shape 1:2,1:8,2:8:2
torch-reorder examples/windows.py untouched round_trip --shape 8,224,224,96
```

每个轴写固定正整数或 `下界:上界[:步长]`，上界可取。第一条命令检查 $`2\times8\times4=64`$ 种形状，第二条检查一次图像分窗和还原。两条都应输出 `EQUIVALENT`。

检查自己的代码时，把两段重排逻辑各写成一个顶层函数。第一个参数是输入张量，其后可以有整数参数。两个函数的整数参数名要一致，用 `--arg 名字=整数` 分别指定。两个函数分属不同文件时，用 `--other` 指定第二个文件。加 `--json` 可读出结构化结果。

例如，把通道分成 $`2`$ 组，比较 Torchvision 的通道重排和两种改写。

```sh
torch-reorder examples/upstream.py channel_shuffle shuffle \
  --other examples/rewrites.py --arg groups=2 --shape 1,2:8:2,1,1
torch-reorder examples/upstream.py channel_shuffle inverse_shuffle \
  --other examples/rewrites.py --arg groups=2 --shape 1,2:8:2,1,1
```

第一种改写通过了全部 $`4`$ 种尺寸。第二种在通道数为 $`6`$ 时首次出错，输出通道 $`1`$ 应该读输入通道 $`3`$，实际读了通道 $`2`$。

| 输出 | 退出码 | 含义 |
| --- | ---: | --- |
| `EQUIVALENT` | $`0`$ | 给定范围内，两边都能正常返回，形状和所有元素来源相同 |
| `DIFFERENT` | $`1`$ | 有具体反例。差异可能在可执行性、输出形状或元素来源 |
| `UNKNOWN` | $`2`$ | 存在未能判定的输入，且没有确认的反例。参数或文件错误也返回 $`2`$，错误信息写入标准错误 |

### 支持范围

- 行主序连续的普通输入张量，各轴长度为正，暂不支持标量张量。只比较输出形状和元素，忽略存储共享、输出步长、梯度和性能。
- 支持 `reshape`、`permute`、`transpose`、`swapaxes`、`swapdims`、`movedim`、`moveaxis`、`squeeze`、`unsqueeze`、`flatten` 和 `unflatten` 的张量方法及 `torch` 函数形式，另支持 `x.view(...)` 和 `x.contiguous()`。换位时 `movedim` 和 `moveaxis` 每次移动一个轴，`squeeze` 可以省略轴或指定一个轴。使用位置参数，`flatten` 也接受 `start_dim` 和 `end_dim`。
- 函数体可使用 `x.shape`、`x.size()`、`x.ndim`、`len(x.shape)`、形状相等判断、维度运算、解包、局部赋值、按尺寸判断的 `if` 和提前返回。允许 `import torch` 和 `from torch import Tensor`。不处理整个模型、循环、张量数值分支、任意函数调用或原地修改。
- 一次最多检查 $`4{,}096`$ 种输入形状。每次求解默认限时 $`2`$ 秒，可用 `--timeout-ms` 调整。两边同时形状非法时，该输入记为未判定。

</details>

<details>
<summary>用 PyTorch 回放反例并复现实验</summary>

先按上面的步骤安装检查器。默认只读源码。**仅对可信文件使用 `--replay`**，它会执行源码，用 CPU 创建带唯一编号的输入，核对检查器给出的反例。回放上限为 $`1{,}000{,}000`$ 个元素。

```sh
python -m pip install '.[replay]'
torch-reorder examples/windows.py windows four_in_a_row --shape 1,2,4,1 --replay
```

最后一行应确认实际读到了 $`4`$ 和 $`2`$。以下命令依次运行测试、核对两组实验、复现 CPU 计时。只安装了静态检查器时，测试会跳过依赖 PyTorch 的部分。

```sh
python -m unittest discover -s tests -v
python -m examples.study
python -m examples.benchmark
```

计时脚本会在 CPU 上实际运行大图分窗，其中一个编号输入占 $`294`$ MiB，运行时还需存放中间张量和输出。

</details>
