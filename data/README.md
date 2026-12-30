# 数据说明

## 随包窗口

来源为 Tim Schreiter, Tiago Rodrigues de Almeida, Yufei Zhu, Eduardo Gutierrez Maestro 与 Andrey Rudenko 的 [THÖR-MAGNI, v1.1](https://doi.org/10.5281/zenodo.10554472)，Zenodo，2024 年 1 月 23 日。原始数据和本包内的两个派生轨迹文件遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。作者未参与或背书本项目。

仅提供正规化派生坐标，已删除人物、日期和录制标识。提取器首先将头盔质心毫米坐标转成米，100 Hz 降至 10 Hz，剔除缺测和过大跳变，再取不重叠的 81 点窗口。每个窗口按下标 4, 8, …, 80 取 20 点，转为 float32，减去第 8 点坐标。训练为 5 月 12、13、17 日的 1738 个窗口，测试为 9 月 30 日除 R4 外的 853 个窗口。使用时按固定随机种子 21311 置乱。正式实验只从中取研究协议所需的行。原始提取与划分可检查 `src/atrium/magni.py` 和 `src/rsi21/prepare.py` 的 `magni()`。

## ETH/UCY 本地输入

为避免代为分发第三方轨迹，正式跨域评测所需的 ETH/UCY 未打包。按原实验采用 [Trajectron++ 的行人数据目录](https://github.com/StanfordASL/Trajectron-plus-plus/tree/master/experiments/pedestrians/raw)，遵守原数据使用条件。ETH 数据源见 Pellegrini 等人 ICCV 2009，UCY 数据源见 Lerner 等人 Computer Graphics Forum 2007。以下 6 份文本放入同一目录即可，无需保留上游目录层级。

| 目录 | 文件名 |
|---|---|
| eth/test | biwi_eth.txt |
| hotel/test | biwi_hotel.txt |
| univ/test | students001.txt、students003.txt |
| zara1/test | crowds_zara01.txt |
| zara2/test | crowds_zara02.txt |

用 `src/data33.py --raw` 提供所在目录。每条轨迹按帧号步长 10 切取无重叠、无缺失的 20 点片段，步间位移需低于 1.6 m。统一采用相对第 8 点的米制坐标。处理后应有 2350 个窗口。已有处理文件可用 `--npz` 指定。

本包的 `windows.json` 存储三个数组按 C 顺序组织的未压缩 float32 坐标及其形状所对应的核对信息。加载时同时检查形状和坐标字节 SHA-256，排列、精度或内容改变会停止。没有将 ETH/UCY 窗口替换成其他数据。

## 输入与评价边界

编码器在决策时仅直接读取轨迹的前 8 个点。后续段的相邻点位移决定模拟访客的步速，环境里有早期的支持试验和上下文仿真，因而不能将这个界面描述成仅凭 8 帧的一次性现实部署。原始录制并未提供控制程序好坏标签，成败来自 MuJoCo。窗口完全去重不保证录制场次与人员独立。
