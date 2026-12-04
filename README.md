# Basketball Training Detector

基于 [BoxMOT](https://github.com/mikel-brostrom/boxmot) 扩展的篮球视频分析工作台，支持组合检测器、ReID、姿态模型，以及固定机位下的半场位置映射。

## 功能

- 检测与跟踪：YOLO / YOLOX 等 BoxMOT 检测器，搭配 BoT-SORT 等跟踪器。
- 身份关联：可选 OSNet、LMBN-n-duke 等 ReID 权重。
- 2D 姿态：YOLO-Pose、RTMPose、ViTPose。YOLO-Pose 使用自带检测头；后两者可选择独立检测器。
- 篮球场定位：自动找线候选、手工四点／拖动校正、普通半场／3×3／自定义尺寸。
- 对比视频：左侧球场俯视图，右侧原始标注视频；支持 ID 高亮与运动轨迹，更换 ID 无须重新推理。
- 本地网页：视频选择／上传、模型配置、进度与日志、停止任务、结果下载。
- 可选 CoMotion 3D 实验集成，需另外准备上游代码、模型和 SMPL。

## 安装和启动

推荐 WSL / Linux、Python 3.12。先安装适合机器的 PyTorch；GPU 环境还需匹配 CUDA。

```bash
git clone https://github.com/Feather-Mu/basketball-training-detector.git
cd basketball-training-detector
conda create -n boxmot python=3.12
conda activate boxmot
python -m pip install -e '.[pose,service]'
python -m boxmot.engine.cli web
```

已有配置好的 conda `boxmot` 环境，可直接激活并从此仓库启动；如需注册当前源码，使用 `python -m pip install -e . --no-deps`。

浏览器打开 **http://localhost:7860**。纯 CPU 环境在网页中把设备改成 `cpu`。RTMPose / ViTPose 的 GPU 推理还需要匹配的 ONNXRuntime CUDA provider，详见 [姿态说明](docs/modes/pose.md)。

YOLOX 是可选后端。在已安装 PyTorch 的环境中可单独安装，避免旧依赖覆盖现有 ONNXRuntime：

```bash
python -m pip install --no-deps --no-build-isolation yolox==0.3.0
python -m pip install loguru tabulate ninja pycocotools scikit-image tensorboard
```

把自己的视频放到 `videos/`，模型放到 `models/`；也可在网页上传视频或填写模型路径。部分模型首次运行会下载权重。本仓库不附带视频、数据集或模型权重。

## 篮球场定位

1. 选择固定机位视频，配置检测／姿态／ReID 模型。
2. 勾选「篮球场定位」，打开标定窗口，使用自动找线或手工点击四个地面交点。
3. 按图示确认点位顺序和底线方向；半场边角不可见时，可用罚球区四角标定。
4. 建议先设置少量帧数验证，再处理完整视频。
5. 完成后选择球员 ID，重新生成高亮对比视频。

输出保存在 `runs/web/<任务ID>/results/`，包含对比视频、逐帧场上坐标和标定 JSON。坐标是基于球场平面的估计值；跳跃、遮挡、镜头畸变和 ID 切换都会影响精度。自动边框始终需要人工确认。

完整操作见 [网页工作台说明](docs/modes/web.md)。可选 CoMotion 安装见 [external/README.md](external/README.md)。

## 验证

```bash
python -m pip install pytest
python -m pytest tests/unit/engine/test_court.py tests/unit/engine/test_web.py tests/unit/engine/test_pose_pipeline.py -q
```

当前保留本扩展的 29 项针对性测试；不附带上游大型测试数据集。开发时已用实拍视频短片段验证两组模型及 ID 高亮，不代表对所有场地或完整视频的精度保证。

## 许可和致谢

这是 BoxMOT 的衍生项目，不是其官方发布。保留原作者、贡献者署名和 [AGPL-3.0 许可证](LICENSE)；修改记录见 [NOTICE.md](NOTICE.md)，上游介绍保存在 [README.upstream.md](README.upstream.md)。通过网络提供修改版服务时，也须按 AGPL 提供相应源码。

第三方模型、权重和数据遵循各自许可，不能用本项目的许可证代替它们的授权。特别是 **CoMotion 模型许可仅限非商业科研**，SMPL 需另行取得许可；Ultralytics 等组件的闭源使用也需核实相应授权。具体链接和边界见 [第三方说明](THIRD_PARTY_NOTICES.md)。

维护者：Feather-Mu。原 BoxMOT 作者及研究工作见保留的 [CITATION.cff](CITATION.cff)。
