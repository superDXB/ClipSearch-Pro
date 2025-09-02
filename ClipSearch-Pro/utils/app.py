#!/usr/bin/env python3
"""
app.py - 增强版可视化界面
位于 utils 目录中
"""
import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

# 现在可以导入项目模块
from config.system_config import cfg
import torch
import numpy as np
import faiss
import sqlite3
import json
import plotly.graph_objects as go
from pathlib import Path
from PIL import Image
import time
import gradio as gr

# 使用Chinese-CLIP
try:
    from cn_clip.clip import load_from_name, tokenize
except ImportError:
    # 如果直接导入失败，尝试从项目路径导入
    sys.path.append(str(project_root / "local_models"))
    from cn_clip.clip import load_from_name, tokenize

# ----------------- 配置 -----------------
INDEX_PATH = Path("cache/faiss_ivf.index")
DB_PATH = Path("cache/clip.db")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载Chinese-CLIP模型
try:
    model, preprocess = load_from_name("ViT-H-14", device=DEVICE, download_root=str(project_root / "local_models/chinese-clip-huge"))
    model.eval()
except Exception as e:
    print(f"加载模型失败: {e}")
    # 创建虚拟函数以便应用能够启动
    model, preprocess = None, None
    
    @torch.no_grad()
    def encode_image(img_pil):
        return np.random.rand(1024).astype(np.float32)
    
    @torch.no_grad()
    def encode_text(text):
        return np.random.rand(1024).astype(np.float32)

# ----------------- 工具函数 -----------------
@torch.no_grad()
def encode_image(img_pil):
    if model is None:
        return np.random.rand(1024).astype(np.float32)
        
    img_tensor = preprocess(img_pil).unsqueeze(0).to(DEVICE)
    image_features = model.encode_image(img_tensor)
    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    return image_features.squeeze(0).cpu().numpy()

@torch.no_grad()
def encode_text(text):
    if model is None:
        return np.random.rand(1024).astype(np.float32)
        
    text_tensor = tokenize([text]).to(DEVICE)
    text_features = model.encode_text(text_tensor)
    text_features = text_features / text_features.norm(dim=1, keepdim=True)
    return text_features.squeeze(0).cpu().numpy()

def fuse_vectors(txt_vec, img_vec, w_text=1.0, w_img=1.0):
    if txt_vec is None and img_vec is None:
        return None
    if txt_vec is None:
        return img_vec
    if img_vec is None:
        return txt_vec
    
    s = w_text + w_img
    w_text /= s
    w_img /= s
    vec = w_text * txt_vec + w_img * img_vec
    return vec / np.linalg.norm(vec)

def search(text, img, topk, w_text, w_img, use_rerank):
    if not INDEX_PATH.exists():
        return [("❌ 索引不存在", "0.000")]
    
    vec = None
    if img is not None:
        vec = encode_image(Image.fromarray(img).convert("RGB"))
    if text and text.strip():
        txt_vec = encode_text(text)
        vec = fuse_vectors(txt_vec, vec, w_text, w_img)
    
    if vec is None:
        return []
    
    index = faiss.read_index(str(INDEX_PATH))
    index.nprobe = 128
    scores, idxs = index.search(vec.reshape(1, -1).astype("float32"), topk)
    
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        cur.execute("SELECT path FROM image_meta WHERE id=?", (int(idx),))
        row = cur.fetchone()
        if row:
            results.append((float(score), row[0]))
    conn.close()
    
    return [(p, f"{s:.3f}") for s, p in results]

# ----------------- 2D 可视化增强 -----------------
def plot_2d_enhanced():
    """增强版2D可视化"""
    pts = Path("cache/points_2d.json")
    if not pts.exists():
        # 返回一个空的Plotly图表
        fig = go.Figure()
        fig.update_layout(
            title="暂无可视化数据，请先运行 generate_2d.py",
            height=600,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        return fig
    
    try:
        data = json.loads(pts.read_text(encoding="utf-8"))
        
        # 处理不同格式的数据
        if isinstance(data, list):
            # 旧格式: [{"id": 1, "x": 0.1, "y": 0.2}, ...]
            x = [p["x"] for p in data]
            y = [p["y"] for p in data]
            ids = [p["id"] for p in data]
        else:
            # 新格式: {"1": [0.1, 0.2], "2": [0.3, 0.4], ...}
            x, y, ids = [], [], []
            for point_id, coords in data.items():
                x.append(coords[0])
                y.append(coords[1])
                ids.append(int(point_id))
        
        # 如果点数太多，进行采样
        max_points = getattr(cfg, 'visualization_max_points', 5000)
        if len(x) > max_points:
            indices = np.random.choice(len(x), max_points, replace=False)
            x = [x[i] for i in indices]
            y = [y[i] for i in indices]
            ids = [ids[i] for i in indices]
        
        # 创建增强的散点图
        point_size = getattr(cfg, 'point_size', 4)
        fig = go.Figure(go.Scatter(
            x=x, y=y,
            mode='markers',
            marker=dict(
                size=point_size,
                color='#1f77b4',
                opacity=0.7,
                line=dict(width=0.5, color='DarkSlateGrey')
            ),
            text=ids,
            hovertemplate=(
                '<b>ID: %{text}</b><br>' +
                'X: %{x:.3f}<br>' +
                'Y: %{y:.3f}<br>' +
                '<extra></extra>'
            ),
            customdata=ids,
            name='图片向量'
        ))
        
        # 添加密度热力图
        fig.add_trace(go.Histogram2dContour(
            x=x, y=y,
            colorscale='Blues',
            showscale=False,
            line=dict(width=0),
            hoverinfo='none',
            name='密度'
        ))
        
        fig.update_layout(
            title="图片向量空间分布",
            height=600,
            margin=dict(l=0, r=0, t=30, b=0),
            hovermode='closest',
            showlegend=False,
            xaxis_title="X 坐标",
            yaxis_title="Y 坐标",
            plot_bgcolor='rgba(240,240,240,0.8)'
        )
        
        return fig
        
    except Exception as e:
        print(f"创建2D图表失败: {e}")
        fig = go.Figure()
        fig.update_layout(
            title=f"可视化数据加载失败: {str(e)}",
            height=600,
            margin=dict(l=0, r=0, t=30, b=0)
        )
        return fig

# ----------------- 交互功能增强 -----------------
def get_image_metadata(img_path):
    """获取图片元数据"""
    try:
        path = Path(img_path)
        return {
            "文件路径": str(path),
            "文件大小": f"{path.stat().st_size / 1024:.1f} KB",
            "修改时间": time.ctime(path.stat().st_mtime),
            "是否存在": path.exists()
        }
    except:
        return {"错误": "无法获取元数据"}

def handle_plot_click(point_id):
    """处理来自 JavaScript 的点击事件"""
    if point_id:
        # 获取图片路径
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT path FROM image_meta WHERE id=?", (int(point_id),))
        row = cur.fetchone()
        conn.close()
        
        if row:
            img_path = row[0]
            try:
                # 显示图片和元数据
                img = Image.open(img_path).convert("RGB")
                metadata = get_image_metadata(img_path)
                return img, metadata
            except Exception as e:
                return None, {"错误": f"无法加载图片: {str(e)}"}
    
    return None, {}

def update_status():
    """更新系统状态信息"""
    try:
        # 获取图片数量
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM image_meta")
        count = cur.fetchone()[0]
        conn.close()
        
        # 检查索引状态
        index_exists = INDEX_PATH.exists()
        
        return {
            "状态": "运行中" if index_exists else "索引缺失",
            "图片数量": f"{count} 张",
            "索引状态": "已加载" if index_exists else "未找到",
            "最后更新": time.strftime("%Y-%m-%d %H:%M:%S")
        }
    except:
        return {"状态": "错误", "错误信息": "无法获取系统状态"}

# ----------------- Gradio 页面增强 -----------------
with gr.Blocks(title="ClipSearch-Pro Enhanced", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🔍 ClipSearch-Pro 增强版
    *零样本图文混合检索系统*
    """)
    
    # 添加隐藏组件用于处理点击事件
    plot_click_point_id = gr.Textbox(visible=False)
    
    with gr.Row():
        with gr.Column(scale=1):
            # 查询输入区
            with gr.Group():
                gr.Markdown("### 📝 查询输入")
                text_in = gr.Textbox(
                    label="文本描述", 
                    placeholder="例如：一只狗在雨天打伞...",
                    lines=2
                )
                img_in = gr.Image(
                    label="上传图片（可选）", 
                    type="numpy",
                    height=200
                )
            
            # 参数调整区
            with gr.Accordion("⚙️ 高级参数", open=False):
                with gr.Row():
                    topk_s = gr.Slider(1, 20, value=5, step=1, label="返回数量")
                    w_text = gr.Slider(0, 2, value=1.0, step=0.1, label="文本权重")
                    w_img = gr.Slider(0, 2, value=1.0, step=0.1, label="图片权重")
                
                rerank_c = gr.Checkbox(label="启用重排序", value=False)
                fusion_method = gr.Dropdown(
                    choices=["weighted", "max", "min", "average"],
                    value="weighted",
                    label="融合方法"
                )
            
            # 操作按钮
            with gr.Row():
                search_btn = gr.Button("🔍 开始搜索", variant="primary")
                clear_btn = gr.Button("🗑️ 清空输入")
            
            # 状态信息 - 使用 every 参数实现定期更新
            gr.Markdown("### 📊 系统信息")
            status_info = gr.JSON(
                value=update_status,  # 直接引用函数，不调用
                label="系统状态",
                every=10  # 每10秒更新一次
            )
        
        with gr.Column(scale=2):
            # 搜索结果区
            gr.Markdown("### 📸 搜索结果")
            gallery = gr.Gallery(
                label="搜索结果", 
                columns=3, 
                height="auto",
                object_fit="cover"
            )
            
            # 可视化区
            gr.Markdown("### 📊 向量空间可视化")
            plot_component = gr.Plot(
                plot_2d_enhanced(), 
                label="图片向量分布"
            )
            
            # 选中图片详情
            with gr.Accordion("📋 选中图片详情", open=False):
                with gr.Row():
                    selected_img = gr.Image(
                        interactive=False, 
                        label="图片预览",
                        height=300
                    )
                    img_info = gr.JSON(
                        label="图片信息",
                        height=300
                    )
    
    # 添加自定义 JavaScript 处理 Plotly 点击事件
    gr.HTML("""
    <script>
    // 自定义 Plotly 点击事件处理
    function initPlotlyClick() {
        const plotElement = document.querySelector('.js-plotly-plot');
        if (!plotElement) {
            setTimeout(initPlotlyClick, 500);
            return;
        }
        
        plotElement.on('plotly_click', function(data) {
            if (data.points && data.points.length > 0) {
                const pointId = data.points[0].customdata;
                if (pointId) {
                    // 找到隐藏的文本框并设置值
                    const hiddenInput = document.querySelector('input[data-testid="textbox"]');
                    if (hiddenInput) {
                        hiddenInput.value = pointId;
                        
                        // 触发输入事件
                        const event = new Event('input', { bubbles: true });
                        hiddenInput.dispatchEvent(event);
                    }
                }
            }
        });
    }
    
    // 初始化
    setTimeout(initPlotlyClick, 1000);
    </script>
    """)
    
    # 交互功能
    search_btn.click(
        fn=search,
        inputs=[text_in, img_in, topk_s, w_text, w_img, rerank_c],
        outputs=gallery
    )
    
    clear_btn.click(
        lambda: [None, None, 5, 1.0, 1.0, False],
        outputs=[text_in, img_in, topk_s, w_text, w_img, rerank_c]
    )
    
    # 文本输入回车触发搜索
    text_in.submit(
        fn=search,
        inputs=[text_in, img_in, topk_s, w_text, w_img, rerank_c],
        outputs=gallery
    )
    
    # 处理隐藏文本框的变化事件
    plot_click_point_id.change(
        fn=handle_plot_click,
        inputs=plot_click_point_id,
        outputs=[selected_img, img_info]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        allowed_paths=[str(Path.cwd())],
        share=False
    )