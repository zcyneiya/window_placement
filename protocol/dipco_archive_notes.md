# DiPCo 五场 eval 运行记录（2026-12-01）

已完成五场官方 eval 的单通道布局对照，采用 DiariZen Base-s80 + VBx；比较 sparse、o40、u40、dense，每场每种布局三次。S01/U01.CH1、S03/U04.CH1、S06/U04.CH1、S07/U01.CH1、S08/U01.CH1。S06/S07 共用参与者，五场共四个说话人组。JSON 对应设备时间戳转 RTTM；DER/JER collar=0、不跳过重叠语音。每场重复输出 RTTM 完全一致，o40/u40 窗口数匹配。

本次覆盖官方五场，但因第三方镜像 WAV 文件不齐，使用单通道，设备位置不完全相同；不应称作完整 35 通道复现。详细结果、组级方向与边界见 `results.md`。结构化结果见 `summary.json`、`manifest.json`、`config.json`、`sources.json`；S03 文件核验见 `s03-availability.json`。
