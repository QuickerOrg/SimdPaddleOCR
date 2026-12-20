# Quicker 单 SDK 维护说明

维护分支 `codex/quicker` 以 SimdPaddleOCR 1e6e524 为基准，重新应用 3fe8c94 的 Quicker 专用优化。宿主须使用已验收的定制提交并初始化 external/SimdOnnx，不能只引用同版本的官方 NuGet 包。

工作树中执行 `dotnet build src/Sdcb.SimdPaddleOCR/Sdcb.SimdPaddleOCR.csproj -c Release -f net10.0`。版面分析使用同一个 SDK 的 PaddleOcrLayoutDetector 和单独引用的 DocLayoutV4 模型数据。多输入期间保持同一执行器，禁止在输入映射仍由调用方持有时切换设备。字符过滤启用时不使用仅返回全字表最大值的紧凑投影。

`external/SimdOnnx`固定在 `9eb6fca69741bbba26581ed921b8d827bde8a65f`。`QuickerVulkanCompatibility.props`使用本目录内六个兼容文件替换同名上游文件，按新版引擎文件重放定制差异，包括显式选卡、分配失败兜底、内存策略和分配追踪。不修改上游子模块工作区，不要求Python预处理或手工替换DLL。

兼容代码为上游 Apache-2.0 许可文件的派生版本，许可副本在 `SimdOnnx/LICENSE`。升级引擎gitlink时须逐文件合并兼容差异并重新验证，不能只更新gitlink。

`QuickerVulkanCompatibility=false`可用于对照原始引擎；不是生产默认。兼容文件的编译只适用于net10.0，netstandard2.0继续使用原CPU实现。Linux小型CPU可见显存堆的部署仍须显式选择已验证的 `SIMD_OCR_EXPERIMENT_VK_MEMORY_POLICY=device-local`，不能将该策略无条件用于所有UMA设备。

## 宿主集成

服务端直接ProjectReference本仓库项目，与自身源码一起构建。模型包可继续引用已有的1.0.0版本。不得让服务端仍解析旧推理NuGet并在发布后手工覆盖DLL。

文字模型可通过 SessionPool 启用空闲回收，版面模型使用独立的有界会话池。非线程安全的激活和命令状态仍按会话隔离，只读权重和兼容编译计划继续共享。

宿主可用 `OcrBackendDiagnostics.GetVulkanDeviceName()` 在预热前核验所选显卡，避免依赖内部引擎反射或临时测试Controller；后端不可用时抛出异常，netstandard2.0不支持Vulkan。
