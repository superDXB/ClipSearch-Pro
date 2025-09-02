# core/monitoring/dashboard.py
"""
监控仪表板
提供性能数据的可视化界面
"""
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go
from datetime import datetime, timedelta
import pandas as pd
import logging


logger = logging.getLogger(__name__)

def create_index_figure(index_metrics_list):
    """创建索引性能图表"""
    if not index_metrics_list:
        return go.Figure()
    
    # 提取数据
    times = [m['timestamp'] for m in index_metrics_list]
    total_vectors = [m['total_vectors'] for m in index_metrics_list]
    index_sizes = [m['index_size'] / (1024 * 1024) for m in index_metrics_list]  # 转换为MB
    
    # 创建图表
    fig = go.Figure()
    
    # 向量数量
    fig.add_trace(go.Scatter(
        x=times,
        y=total_vectors,
        mode='lines+markers',
        name='向量数量',
        line=dict(color='blue'),
        yaxis='y'
    ))
    
    # 索引大小（使用第二个Y轴）
    fig.add_trace(go.Scatter(
        x=times,
        y=index_sizes,
        mode='lines+markers',
        name='索引大小 (MB)',
        line=dict(color='red'),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title='索引性能',
        xaxis_title='时间',
        yaxis=dict(
            title='向量数量',
            title_font=dict(color='blue'),
            tickfont=dict(color='blue')
        ),
        yaxis2=dict(
            title='索引大小 (MB)',
            title_font=dict(color='red'),
            tickfont=dict(color='red'),
            overlaying='y',
            side='right'
        ),
        showlegend=True
    )
    
    return fig


def create_dashboard(collector, analyzer):
    """创建监控仪表板 - 添加索引监控"""
    app = dash.Dash(__name__)
    
    app.layout = html.Div([
        html.H1("ClipSearch-Pro 性能监控仪表板"),
        
        dcc.Interval(
            id='interval-component',
            interval=5*1000,  # 每5秒更新一次
            n_intervals=0
        ),
        
        # 查询性能图表
        html.Div([
            html.Div([
                dcc.Graph(id='query-metrics-graph'),
            ], className='six columns'),
            
            html.Div([
                dcc.Graph(id='system-metrics-graph'),
            ], className='six columns'),
        ], className='row'),
        
        # 缓存和索引性能图表
        html.Div([
            html.Div([
                dcc.Graph(id='cache-metrics-graph'),
            ], className='six columns'),
            
            html.Div([
                dcc.Graph(id='index-metrics-graph'),
            ], className='six columns'),
        ], className='row'),
        
        # 性能建议和实时指标
        html.Div([
            html.Div([
                html.H3("性能建议"),
                html.Ul(id='recommendations-list'),
            ], className='six columns'),
            
            html.Div([
                html.H3("实时指标"),
                html.Table(id='live-metrics-table'),
            ], className='six columns'),
        ], className='row'),
    ])
    
    @app.callback(
        [Output('query-metrics-graph', 'figure'),
         Output('system-metrics-graph', 'figure'),
         Output('cache-metrics-graph', 'figure'),
         Output('index-metrics-graph', 'figure'),  
         Output('recommendations-list', 'children'),
         Output('live-metrics-table', 'children')],
        [Input('interval-component', 'n_intervals')]
    )
    def update_dashboard(n):
        """更新仪表板 - 添加索引数据处理"""
        # 获取最近5分钟的数据
        metrics = collector.get_recent_metrics(5)
        analysis = analyzer.analyze_performance(5)

        # 添加调试信息
        print(f"获取到最近指标: {metrics}")
        
        # 创建图表
        query_fig = create_query_figure(metrics['queries'])
        system_fig = create_system_figure(metrics['system'])
        cache_fig = create_cache_figure(metrics['cache'])
        index_fig = create_index_figure(metrics['index'])  # 创建索引图表
        
        # 创建建议列表
        recommendations = [
            html.Li(rec) for rec in analysis['recommendations']
        ]
        
        # 创建实时指标表格
        live_table = create_live_table(analysis)
        
        return query_fig, system_fig, cache_fig, index_fig, recommendations, live_table
    
    return app

def create_query_figure(queries):
    """创建查询性能图表"""
    if not queries:
        return go.Figure()
    
    # 按时间分组查询
    times = [q.timestamp for q in queries]
    processing_times = [q.processing_time for q in queries]
    
    # 创建散点图
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times,
        y=processing_times,
        mode='markers',
        name='查询处理时间',
        marker=dict(size=8, opacity=0.6)
    ))
    
    # 添加平均线
    avg_time = sum(processing_times) / len(processing_times)
    fig.add_trace(go.Scatter(
        x=[min(times), max(times)],
        y=[avg_time, avg_time],
        mode='lines',
        name='平均处理时间',
        line=dict(dash='dash', color='red')
    ))
    
    fig.update_layout(
        title='查询性能',
        xaxis_title='时间',
        yaxis_title='处理时间 (秒)',
        showlegend=True
    )
    
    return fig

def create_system_figure(system_metrics):
    """创建系统性能图表"""
    if not system_metrics:
        return go.Figure()
    
    # 提取数据
    times = [m.timestamp for m in system_metrics]
    memory = [m.memory_usage for m in system_metrics]
    cpu = [m.cpu_usage for m in system_metrics]
    
    # 创建图表
    fig = go.Figure()
    
    # 内存使用
    fig.add_trace(go.Scatter(
        x=times,
        y=memory,
        mode='lines',
        name='内存使用率 (%)',
        line=dict(color='blue')
    ))
    
    # CPU使用
    fig.add_trace(go.Scatter(
        x=times,
        y=cpu,
        mode='lines',
        name='CPU使用率 (%)',
        line=dict(color='green')
    ))
    
    fig.update_layout(
        title='系统资源使用',
        xaxis_title='时间',
        yaxis_title='使用率 (%)',
        showlegend=True
    )
    
    return fig

def create_cache_figure(cache_metrics):
    """创建缓存性能图表"""
    if not cache_metrics:
        return go.Figure()
    
    # 提取数据
    times = [m.timestamp for m in cache_metrics]
    hit_rates = [m.hit_rate * 100 for m in cache_metrics]  # 转换为百分比
    sizes = [m.size for m in cache_metrics]
    
    # 创建图表
    fig = go.Figure()
    
    # 命中率
    fig.add_trace(go.Scatter(
        x=times,
        y=hit_rates,
        mode='lines',
        name='缓存命中率 (%)',
        line=dict(color='purple'),
        yaxis='y'
    ))
    
    # 缓存大小（使用第二个Y轴）
    fig.add_trace(go.Scatter(
        x=times,
        y=sizes,
        mode='lines',
        name='缓存大小',
        line=dict(color='orange'),
        yaxis='y2'
    ))
    
    fig.update_layout(
        title='缓存性能',
        xaxis_title='时间',
        yaxis=dict(
            title='命中率 (%)',
            title_font=dict(color='purple'),  # 修改为 title_font
            tickfont=dict(color='purple')
        ),
        yaxis2=dict(
            title='缓存大小',
            title_font=dict(color='orange'),  # 修改为 title_font
            tickfont=dict(color='orange'),
            overlaying='y',
            side='right'
        ),
        showlegend=True
    )
    
    return fig

def create_live_table(analysis):
    """创建实时指标表格"""
    # 提取关键指标
    query_stats = analysis['query_analysis']
    system_stats = analysis['system_analysis']
    cache_stats = analysis['cache_analysis']
    
    # 创建表格行
    rows = [
        html.Tr([html.Td("查询数量"), html.Td(f"{query_stats.get('count', 0)}")]),
        html.Tr([html.Td("平均查询时间"), html.Td(f"{query_stats.get('avg_time', 0):.4f} 秒")]),
        html.Tr([html.Td("缓存命中率"), html.Td(f"{query_stats.get('cache_hit_rate', 0)*100:.2f}%")]),
        html.Tr([html.Td("内存使用率"), html.Td(f"{system_stats.get('avg_memory', 0):.2f}%")]),
        html.Tr([html.Td("CPU使用率"), html.Td(f"{system_stats.get('avg_cpu', 0):.2f}%")]),
        html.Tr([html.Td("平均缓存命中率"), html.Td(f"{cache_stats.get('avg_hit_rate', 0)*100:.2f}%")]),
        html.Tr([html.Td("平均缓存大小"), html.Td(f"{cache_stats.get('avg_size', 0):.0f} 项")]),
    ]
    
    return html.Table(rows, style={'width': '100%', 'border': '1px solid black'})

