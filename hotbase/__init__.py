"""hotbase —— 不停服务替换共享基座权重的加载运行时。

模块划分:
  format  : HBW1 权重容器 / 清单结构 / 哈希 / 兼容性规则
  store   : 原子落盘、发布、校验、mmap 加载
  model   : 真实的小型字符级 MLP 语言模型 (numpy 前向 + 贪心解码 + LoRA 补丁)
  runtime : 双映射 RCU 运行时 (HotBaseRuntime) 与分时接管运行时 (TimeshareRuntime)
  audit   : 独立审计器: 从磁盘文件重算, 验证每条成功响应的文件集完整且兼容
  memory  : 进程 RSS / 权重映射驻留测量
"""

__version__ = "1.0.0"
