# vela-ndarray

> **由 AI 生成。** 这个仓库的代码与文档由 **DeepSeek V4.1 Flash** 在 DeepSeek Harness 里写出；人类负责提要求、审阅结果。

给 Vela 用的泛型数组库。它按 Vela 的包格式组织：一份 `vela.json` 和一个纯 Vela
源文件；没有本地 C 依赖，安装时不需要编译动态库。

## 一个数组长什么样

```vela
type Array('T) = ( data: List('T), shape: List(Int) )
```

- `'T` —— 元素类型；`data` 是行优先的扁平 `List('T)`，长度等于 `shape` 各维之积
- `shape` —— 每一维的长度；空列表表示标量数组
- 泛型不仅停留在类型声明：`array` / `full` / `reshape` / `flatten` / `get` / `transpose` / `slice`、逐元素 `add/sub/mul/div/neg/abs`、归约、按轴归约、`dot` / `matmul`、`to_str` 都保留元素类型 `'T`，可以直接用于 `Int`、`Float`、`Str` 等支持相应运算符的类型
- `zeros` / `ones` / `eye` / `arange` 默认产生 `Array(Float)`；`mean` / `mean_axis` 返回 `Float`；`argmax_axis` / `argmin_axis` 返回 `Array(Int)`；只有超越函数 `sqrt` / `exp` / `log` 限定为 `Array(Float)`
- 没有视图，切片、转置都返回新的数组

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
    "github.com/mrxie1109/vela-ndarray": { "tag": "^0.2.0" }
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

`axis` 从 0 数起，可为负（-1 是最后一维）。`argmax_axis` / `argmin_axis` 的下标结果使用 `Array(Int)`。

## 规则

| 情况 | 结果 |
| --- | --- |
| 广播 | 形状从右往左对齐；缺的维和长度为 1 的维撑到对方那一维；其它情况报错 |
| `argmax` / `argmin` 并列 | 取最靠前的下标 |
| 除以零 | `Float` 按 IEEE 754 得到 `inf` / `nan`；`Int` 按 Vela 整数除法规则 |
| 空轴归约、`axis` 越界、`slice` 越界、`reshape` 元素总数对不上 | 报错（Vela `assert` 触发诊断） |
| `add` 等运算的形状广播不了 | 报错 |

## 实现

| 文件 | 内容 |
| --- | --- |
| [`vela.json`](vela.json) | 清单：`name`、`version`、`entry` |
| [`src/ndarray.vela`](src/ndarray.vela) | `Array('T)` 类型、构造、广播算术、归约、矩阵运算、`to_str` 与全部形式化注释 |

整个库都是纯 Vela，泛型操作按 `'T` 的元素运算实现；`vela install` 不编译本地动态库。

## 没做的

dtype 推断 / 转换、视图 / 步长对象、布尔掩码、花式索引、`get` 的负下标、把整体归约
结果包成 0 维数组（这里直接返回 `'T` / `Int` / `Float`），以及 2-D 以上的批量 `matmul`。

## 许可

Apache License 2.0，见 [LICENSE](LICENSE)。
