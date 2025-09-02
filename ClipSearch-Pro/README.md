# ClipSearch-Pro 项目文件结构总览

ClipSearch-Pro/
├── config/                 # 配置文件目录
│   ├── __init__.py
│   └── system_config.py    # 系统配置
├── core/                   # 核心功能模块
│   ├── cache/
│   │   ├── __int__.py
│   │   ├── advanced_key_generator.py     # 改进缓存键生成策略
│   │   ├── cache_monitor.py              # 实现缓存监控
│   │   ├── disk_cache.py                 # 实现磁盘缓存
│   │   ├── invalidation_strategy.py      # 实现缓存失效策略
│   │   ├── memory_cache.py               # 实现内存缓存
│   │   └── multi_level_cache.py          # 实现多级缓存管理器
│   ├── monitoring/
│   │   ├── __int__.py
│   │   ├── analyzer.py                   # 性能数据分析器
│   │   ├── collector.py                  # 监控数据收集器
│   │   ├── dashboard.py                  # 监控仪表板提供性能数据的可视化界面
│   │   └── models.py                     # 监控数据模型
│   ├── __init__.py
│   ├── clip_chinese.py                   # 主程序文件，CLI命令行接口
│   ├── batch_processor.py                # 批量处理
│   ├── fusion_optimized.py               # 多模态向量融合策略
│   ├── index_analyzer.py                 # 索引性能分析器分析当前索引状态和性能特征
│   ├── index_manager.py                  # FAISS索引管理器
│   ├── index_metrics.py                  # 索引性能指标
│   ├── index_optimizer.py                # 索引优化器
│   ├── metrics.py                        # 性能监控指标收集
│   ├── multi_strategy.py                 # 多策略融合系统
│   ├── query_analyzer.py                 # 查询分析器
│   ├── query_enhancer.py                 # 查询增强器（同义词扩展）
│   ├── query_models.py                   # 数据模型定义
│   ├── query_optimizer.py                # 查询参数优化器
│   ├── query_processor.py                # 查询处理总控制器
│   ├── rerank.py                         # 重排序模块
│   └── unified_cache.py                  # 统一缓存系统
├── data/                  # 数据目录
│   ├── images/                           # 图片数据
│   └── custom-library/                   # 自定义库
├── local_models/          # 本地模型
│   └── chinese_clip_huge/                # chinese_clip 模型
├── utils/                 # 工具函数
│   ├── __init__.py
│   ├── update_2d.py                      # 增量更新2D坐标
│   ├── umap_anchor.py                    # 锚点生成工具
│   ├── generate_2d.py                    # 2D坐标生成工具
│   └── app.py                            # Gradio可视化Web界面
├── scripts/               # 脚本目录
│   ├── __init__.py
│   ├── watcher_pro.py                    # 文件监控和增量索引
│   ├── cleanup.py                        # 清理环境和缓存
│   ├── cache_monitor.py                  # 缓存监控定期检查缓存状态并生成报告
│   └── start_monitoring.py               # 启动监控系统
├── tests/                 # 测试目录
│   ├── __init__.py
│   ├── test_fusion.py     # 融合策略测试
│   ├── test_performance.py # 性能测试
│   └── test_queries.py    # 查询测试
├── data/                  # 数据目录
│   ├── images/            # 图片数据
│   └── custom-library/    # 自定义库
├── cache/                 # 缓存目录（自动创建）
├── logs/                  # 日志目录（自动创建）
├── requirements.txt       # 依赖列表
├── README.md              # 项目说明
└── main.py                # 项目入口点

## 项目简介

项目名称：ClipSearch-Pro：基于多模态动态融合与增量语义索引的零样本图文混合检索系统

项目概况：
ClipSearch-Pro 是一款面向电商垂直领域（以服装为典型代表）构建的高性能、轻量级图文混合检索系统。本项目以最先进的多模态预训练模型Chinese-CLIP为核心，创新性地融合了动态权重调节、增量索引优化、层次化语义缓存等关键技术，实现了“零样本”下的高精度“以文搜图”、“以图搜图”以及“图文混合搜图”。系统能够理解如“寻找一件法式复古、泡泡袖、碎花风格的连衣裙”此类复杂语义描述，并从海量商品库中毫秒级返回最相关结果，极大提升了电商平台的搜索体验与转化效率。

核心创新点：
1.多模态动态融合机制： 突破传统固定权重融合的局限，首创基于查询内容智能分析的动态权重分配算法。系统能自动识别查询意图（文本主导、图像主导或混合互补），为文本和视觉特征分配合适的权重，并选择最优融合策略（如加权、归一化、池化），显著提升复杂查询的精准度。
2.增量语义索引体系： 针对电商商品频繁上下架的业务痛点，设计了基于FAISS的双缓冲增量索引架构。新商品图片加入时，无需全量重建索引，实现了“即增即搜”，索引效率提升300%以上，同时保证了98%的高召回率，完美支撑实时性要求高的商业场景。
3.层次化缓存优化策略： 构建了内容感知的全局统一缓存系统，通过基于文件内容哈希的键生成算法和智能失效策略，有效应对商品图片修改、重复查询等场景，将缓存命中率提升至75%以上，平均查询延迟降低至200毫秒内，大幅减少对模型计算的依赖。

技术优势与效果：
在自建的十万级电商服装数据集上，ClipSearch-Pro在图文混合检索任务上达到了nDCG@10为0.89的优异指标，显著优于基线方法。系统轻量高效，单机即可支撑百万级索引，查询响应速度快，具备强大的产业化应用潜力。

应用价值：
本项目不仅适用于服装电商，还可轻松扩展至家居、鞋包、文创等强视觉依赖的垂直领域，为下一代智能搜索、内容推荐、版权保护等应用提供核心技术支持，具有广阔的市场前景和商业价值

## 🌟 核心特性

- 多模态检索: 支持纯文本、纯图像和图文混合检索
- 智能查询增强: 自动扩展查询词，提高检索召回率
- 多策略融合: 动态权重调整和多种向量融合策略
- 增量索引: 支持实时增量更新，无需全量重建
- 性能监控: 完整的实时性能监控仪表板
- 可视化界面: 基于 Gradio 的交互式 Web 界面
- 高效缓存: 多级缓存系统提升检索速度

## 📦 安装与部署

- Python 3.8+
- CUDA 11.0+ (GPU 版本) 或 CPU
- 至少 16GB RAM (推荐 32GB+ 用于大规模数据集)

### 安装步骤

克隆项目仓库：
git clone https://github.com/superDXB/ClipSearch-Pro.git
cd ClipSearch-Pro

安装依赖：
pip install -r requirements.txt

下载 Chinese-CLIP 模型：
建议手动下载，然后解压到 local_models/chinese_clip_huge/ 目录下
模型网址 https://github.com/OFA-Sys/Chinese-CLIP 或 https://clip-cn-beijing.oss-cn-beijing.aliyuncs.com/

### 数据准备

1.准备图片数据集，放在 data/images/ 目录下
2.准备图文对应关系的 CSV 文件，格式为：图片路径,文本描述
3.CSV 文件放在 data/custom-library/ 目录下
4.数据集是 淘宝直播多模态视频商品检索数据集 地址是 https://tianchi.aliyun.com/dataset/75730
如果需要清理过后的数据可从百度网盘下载 通过网盘分享的文件：images
链接: https://pan.baidu.com/s/1kOLoigKetr2S2mIE15WgpA?pwd=dxb6 提取码: dxb6 
--来自百度网盘超级会员v3的分享

#### 快速开始

1.构建索引
全量构建索引（适用于首次构建）：
python -m core.clip_chinese scan --folder data/images --csv_file data/custom-library/clean_1000.csv --force
如果下载了百度网盘的完整数据集可使用：python main.py scan --folder data/images --csv_file data/custom-library/fashion_dataset.csv
生成 2D 可视化数据：
python utils/generate_2d.py

2.使用命令行检索
文本检索：
python -m core.clip_chinese search "冬季红色男士皮衣外套" --topk 3
图像检索：
python -m core.clip_chinese search_img data/images/000041_product_0.jpg --topk 2
混合检索：
python -m core.clip_chinese search_mix --query "大码夏季显瘦遮肚雪纺连衣裙" --image data/images/000227_product_0.jpg --w_text 0.5 --w_img 0.5 --topk 3 --fusion_method auto

3.启动 Web 界面
启动 Gradio Web 界面:python utils/app.py

4.启动监控系统
启动性能监控仪表板:python scripts/start_monitoring.py
访问 http://localhost:8050 查看系统性能指标

5.增量索引更新
启动文件监控，支持增量更新:python scripts/watcher_pro.py data/images/
系统内置完整的性能监控功能，可以实时查看：查询响应时间和吞吐量、缓存命中率和效率、系统资源使用情况（CPU、内存、GPU）、索引状态和大小

6.高级配置
所有系统配置都在 config/system_config.py 中，可以调整：模型路径和设备设置、索引类型和参数、缓存大小和策略、融合方法和权重

##### 许可证

本项目采用 MIT 许可证 - 查看 LICENSE 文件了解详情。

###### 致谢

感谢 Chinese-CLIP 提供基础模型
感谢 FAISS 提供高效相似性搜索
感谢 Gradio 提供易用的 Web 界面框架
感谢 阿里云 提供的淘宝直播多模态视频商品检索数据集

###### 联系我们

如有问题或建议，请通过以下方式联系：
邮箱: 1822753392@qq.com
