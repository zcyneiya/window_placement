# Window placement diarization: review materials

Repository: https://github.com/zcyneiya/window_placement

本仓库提供窗口布局说话人日志论文的复核材料，包括逐会议指标、可再分发的 RTTM、评分参考文件、运行脚本、冻结协议和文件校验清单。仓库不包含原始音频、模型权重、账号信息或登录凭据；数据集原始文件仍应从其官方来源获取，并遵守相应许可。清单中的本机和服务器绝对路径已替换为占位路径；数据源哈希值保留。

仓库用于匿名评审期间的结果核对。正式发表后应根据期刊要求补充作者信息、版本标签和数据集引用；若第三方数据许可限制再分发，应以官方数据集链接和本仓库中的派生结果为准。

## 文件结构

- `tables/ami_dev_40_meeting_metrics.csv`：AMI-SDM dev 18 场 × 两种 40% 布局的 DER、JER、人数绝对误差、三次耗时和 RTTM SHA-256。
- `tables/ami_test_meeting_metrics.csv`：AMI-SDM 官方测试 16 场 × 四种布局的同类逐场信息。
- `tables/aishell4_meeting_metrics.csv`：AISHELL-4 20 场 × 四种布局的逐会议指标、三次耗时和 RTTM 哈希。
- `tables/dipco_meeting_metrics.csv`：DiPCo 五场 × 四种布局，含逐次耗时、三次 RTTM 的 SHA-256 和逐场指标。
- `tables/ami_dev_coverage_distribution.csv`：论文 AMI-SDM dev 覆盖窗口数分布。
- `outputs/`：现存模型输出与汇总 JSON；四个分区均保留运行级 JSON/RTTM。
- `inputs/`：AMI test、AISHELL-4、DiPCo 的参考 RTTM/UEM。AMI dev 参考文件未进入本次本机材料包，来源哈希见清单。
- `protocol/`：冻结协议、推理/汇总脚本和已有运行记录。
- `metadata/`：运行配置、来源哈希、冻结清单的脱敏副本。
- `checksums.sha256`：本目录其余文件的 SHA-256 校验值。

## 复核范围与边界

AISHELL-4 的 240 组运行 JSON/RTTM 均已归档；20 场 × 四布局共 80 组 RTTM 的三次输出逐字节一致。AMI dev 的原始输出记录显示 18 场 × 两布局 × 三次运行齐全；AMI 官方测试为 16 场 × 四布局 × 三次运行齐全。逐会议 CSV 由保存的汇总和运行 JSON 整理，RTTM 哈希对包内文件计算。

DiPCo 原始运行结果已从服务器取回：五场 × 四种布局的 60 份 JSON 和 60 份 RTTM 均齐全，参考 RTTM/UEM 与运行日志也已归档。20 个“会议 × 布局”条件的三次 RTTM 均通过 SHA-256 核验，哈希完全一致；每组三次耗时的极差范围为 0.0304–0.8237 秒。

AMI dev 的协议引用远端保存的参考 RTTM/UEM，复核包只带路径占位和 SHA-256，未带入这些参考文件。运行代码中仍可能需要安装匹配版本的 DiariZen、pyannote 和模型权重；本包用于核对论文结果与已保存输出，不包含从音频到模型结果的全部环境镜像。
