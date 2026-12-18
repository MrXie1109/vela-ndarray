# vela-ndarray

> **由 AI 生成。** 这个仓库的代码与文档由 **DeepSeek V4.1 Flash** 在 DeepSeek Harness 里写出；人类负责提要求、审阅结果。

给 Vela 用的 float64 数组库。它按 Vela 的包格式组织：一份 `vela.json`、一层 Vela
源码、一个 C 文件。`vela install` 时把那个 C 文件编成动态库，其余全是 Vela。

## 一个数组长什么样

```vela
type Array('T) = ( data: List('T), shape: List(Int) )
```

- `'T` —— 元素类型；`data` 是行优先的扁平 `List('T)`，长度等于 `shape` 各维之积
- `shape` —— 每一维的长度；空列表表示标量数组
- 类型定义本身是泛型的：`array` / `full` / `reshape` / `flatten` / `get` 等结构操作保留 `'T`；C 数值内核目前只支持 `Float`，所以 `add` / `sum` / `matmul` 等运算要求 `Array(Float)`。没有视图，切片、转置都返回新的数组

语义对着 NumPy 里最常用的那部分做：从右往左对齐的广播、从 0 起算（可为负）的
`axis`、`argmax` / `argmin` 并列取第一个、除以零给 `inf` / `nan`。形状不合法的
运算报错，不猜。具体边界见下面的「规则」。

## 安装

在项目的 `vela.json` 里加一条依赖：

```json
{
  "name": "example.com/me/mathapp",
  "version": "0.1.0",
  "entry": "main.vela",
  "dependencies": {
    "github.com/mrxie1109/vela-ndarray": { "tag": "^0.1.0" }
  }
}
```

```sh
vela install
```

`vela install` 读取仓库里的 `vela.json` 决定版本号（tag 只是用来找提交），把源码
放进 `vela_modules/`，并把 `c/ndarray.c` 编到用户缓存 `~/.vela/build`，按包名、
提交、平台和 `vela.h` 的指纹分目录。这个仓库里没有任何编译产物。

## 用一下

```vela
import "github.com/mrxie1109/vela-ndarray" as nd

main() =
  a = nd.reshape(nd.arange(6), [2, 3])
  b = nd.eye(3)

  print(nd.to_str(nd.matmul(a, b)))
  print(Str(nd.sum(a)) + " " + Str(nd.mean(a)))
  print(nd.to_str(nd.sum_axis(a, 1)))
  print(nd.to_str(nd.add(a, 10.0)))
```

```
[0.0  1.0  2.0
 3.0  4.0  5.0]
15.0 2.5
[3.0  12.0]
[10.0  11.0  12.0
 13.0  14.0  15.0]
```

## 函数表

| 类别 | 函数 |
| --- | --- |
| 构造 | `zeros(shape)` · `ones(shape)` · `full(shape, v)` · `eye(n)` · `arange(n)` · `array(xs)` |
| 形状 | `shape(a)` · `ndim(a)` · `size(a)` · `reshape(a, shape)` · `flatten(a)` · `transpose(a)` · `slice(a, axis, start, stop)` · `get(a, idx)` |
| 逐元素 | `add` · `sub` · `mul` · `div`（数组对数组、数组对标量、标量对数组）· `neg` · `abs` · `sqrt` · `exp` · `log` |
| 整体归约 | `sum(a)` · `mean(a)` · `max(a)` · `min(a)` · `argmax(a)` · `argmin(a)` → `Float`（`argmax` / `argmin` 是 `Int`） |
| 按轴归约 | `sum_axis(a, axis)` · `mean_axis` · `max_axis` · `min_axis` · `argmax_axis` · `argmin_axis` → 去掉该轴后的数组 |
| 线性代数 | `matmul(a, b)`（2-D）· `dot(a, b)`（1-D） |
| 打印 | `to_str(a)` |

`axis` 从 0 数起，可为负（-1 是最后一维）。产生索引的按轴归约把索引也放在同一个
`Float` 数据里——本库只有一种 dtype。

## 规则

| 情况 | 结果 |
| --- | --- |
| 广播 | 形状从右往左对齐；缺的维和长度为 1 的维撑到对方那一维；其它情况报错 |
| `argmax` / `argmin` 并列 | 取最靠前的下标 |
| 除以零 | `inf` / `nan` |
| 空轴归约、`axis` 越界、`slice` 越界、`reshape` 元素总数对不上 | 报错（Vela `assert` 或 C 侧的 `vela_set_error`） |
| `add` 等运算的形状广播不了 | 报错 |

## 两层是怎么分的

| 文件 | 内容 |
| --- | --- |
| [`vela.json`](vela.json) | 清单：`name`、`entry`、`native.sources` |
| [`src/ndarray.vela`](src/ndarray.vela) | `Array` 类型、构造、`reshape` / `get`、标量重载、`to_str`、`extern` 绑定 |
| [`c/ndarray.c`](c/ndarray.c) | 广播算术、一元映射、整体与按轴归约、`matmul`、`dot`、`transpose`、`slice` |

C 文件从头到尾没见过 Vela 的类型名，只认 record 的 `data` 和 `shape` 两个字段。
它导出的符号都带 `vela_nd_` 前缀，不会和同一进程里别的库撞名；Vela 侧为每个
`extern` 显式写出符号名。

## 没做的

dtype 转换、视图 / 步长对象、布尔掩码、花式索引、`get` 的负下标、把整体归约
结果包成 0 维数组（这里直接返回 `Float` / `Int`），以及 2-D 以上的批量 `matmul`。

## 许可

Apache License 2.0，见 [LICENSE](LICENSE)。
