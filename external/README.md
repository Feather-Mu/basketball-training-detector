# Optional CoMotion checkout

普通跟踪、2D 姿态和篮球场定位不需要这个目录。上游 CoMotion 代码、模型与 SMPL 不随本仓库提供。

阅读 [第三方许可说明](../THIRD_PARTY_NOTICES.md) 后，从仓库根目录准备可选代码：

```bash
python -m tools.setup_comotion
```

脚本会将上游固定版本克隆到 `external/comotion/` 并应用
`third_party/comotion/integration.patch`。该本地 checkout 被 Git 忽略；脚本不下载模型。
如目录已有不同版本或未识别的修改，会停止，避免覆盖本地工作。

接着按上游说明自行取得 CoMotion 权重及 SMPL，安装 `comotion` 可选依赖，
再使用 `python -m boxmot.engine.cli comotion` 或网页的 CoMotion 模式。
详见 [CoMotion 用法](../docs/modes/comotion.md)。

CoMotion 模型限非商业科研；请勿把权重、SMPL、实验视频和运行输出提交到 Git。
