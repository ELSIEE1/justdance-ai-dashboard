# Copyright (c) OpenMMLab. All rights reserved.
import os
import sys
from typing import Optional
from urllib.request import urlretrieve

project_path = os.path.join(os.path.dirname(os.path.abspath(__file__)))
mmpose_path = os.path.abspath(os.path.join(project_path, os.pardir, os.pardir))

os.environ['PATH'] = f"{os.environ['PATH']}:{project_path}"
os.environ[
    'PYTHONPATH'] = f"{os.environ.get('PYTHONPATH', '.')}:{project_path}"
sys.path.append(project_path)

import gradio as gr  # noqa
import inspect  # noqa
import traceback  # noqa
from mmengine.utils import mkdir_or_exist  # noqa
from process_video import VideoProcessor  # noqa
from report_generator import generate_dance_report_cards  # noqa


def _download_if_missing(url: str, dst_path: str):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    if os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        return
    try:
        print(f'[just_dance] downloading: {url} -> {dst_path}')
        urlretrieve(url, dst_path)
    except Exception as e:
        print(f'[just_dance] download failed: {url}\nError: {e}')


def _create_output_video_component():
    """Create a gr.Video output component that plays inline and hides download
    if supported by the installed Gradio version.
    """
    kwargs = dict(label='Dance Analysis Result', elem_classes=['video-output'])
    try:
        params = inspect.signature(gr.Video).parameters
        if 'show_download_button' in params:
            kwargs['show_download_button'] = False
        if 'autoplay' in params:
            kwargs['autoplay'] = True
        if 'format' in params:
            kwargs['format'] = 'mp4'
    except Exception:
        pass
    return gr.Video(**kwargs)


def _dashboard_css() -> str:
    return r"""
    :root {
      --bg0: #0b0f19;
      --bg1: #0f172a;
      /* Text hierarchy (readability-first) */
      --t-title: #ffffff;
      --t-h2: #e2e8f0;
      --t-body: #cbd5e1;
      --t-muted: #94a3b8;

      /* Status colors */
      --ok: #22c55e;
      --good: #3b82f6;
      --warn: #f59e0b;

      /* Cards */
      --card: rgba(15,23,42,0.92);
      --card-hover: rgba(15,23,42,0.98);
      --border: rgba(255,255,255,0.08);
      --shadow: 0 14px 46px rgba(0,0,0,0.55);

      --grad: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%);
      --radius: 18px;
    }

    body {
      color: #f8fafc;
    }

    body, .gradio-container {
      background: radial-gradient(1200px 800px at 20% 10%, rgba(124,58,237,0.25), transparent 45%),
                  radial-gradient(900px 700px at 85% 20%, rgba(37,99,235,0.20), transparent 50%),
                  linear-gradient(180deg, var(--bg0), var(--bg1));
      color: #f8fafc;
    }

    /* Global typography */
    .gradio-container h1,
    .gradio-container h2,
    .gradio-container h3,
    .gradio-container h4 {
      color: var(--t-h2);
    }
    .gradio-container p,
    .gradio-container li,
    .gradio-container span,
    .gradio-container label,
    .gradio-container div {
      color: inherit;
    }

    /* Force light text inside all dark panels (upload / preview / results) */
    .panel,
    .panel * {
      color: #e2e8f0 !important;
    }
    .panel .header-title,
    .panel .header-title * {
      color: var(--t-title) !important;
    }

    .page {
      max-width: 1400px;
      margin: 0 auto;
      padding: 22px 18px 40px 18px;
    }

    .header {
      border: 1px solid var(--border);
      background: rgba(15,23,42,0.70);
      border-radius: var(--radius);
      padding: 18px 18px;
      box-shadow: var(--shadow);
      margin-bottom: 14px;
    }

    /* Hard override: header text must be readable */
    .header, .header * {
      color: #ffffff !important;
    }

    .header-title {
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0.4px;
      margin: 0;
      color: var(--t-title);
      text-shadow: 0 0 18px rgba(124,58,237,0.55);
    }
    .header-sub {
      margin-top: 6px;
      color: #cbd5e1;
      font-size: 13px;
      text-shadow: 0 0 14px rgba(37,99,235,0.20);
    }
    .header .header-sub[style*="text-align:right"] {
      color: #94a3b8 !important;
      text-shadow: 0 0 12px rgba(124,58,237,0.20);
    }
    .header .header-sub[style*="text-align:right"] b {
      color: #ffffff !important;
    }

    .panel {
      border: 1px solid var(--border);
      background: var(--card);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 14px;
    }

    .panel:hover {
      transform: translateY(-1px);
      transition: 160ms ease;
      background: var(--card-hover);
    }

    /* Make Markdown titles inside panels brighter */
    .panel h3 {
      color: #f8fafc !important;
      font-weight: 600 !important;
    }

    /* Markdown headings inside panels (Gradio prose wrappers) */
    .panel .prose h1,
    .panel .prose h2,
    .panel .prose h3,
    .panel .markdown h1,
    .panel .markdown h2,
    .panel .markdown h3 {
      color: #ffffff !important;
      text-shadow: 0 0 14px rgba(37,99,235,0.18);
    }
    /* Gradio 3.x often uses markdown-body */
    .panel .markdown-body h1,
    .panel .markdown-body h2,
    .panel .markdown-body h3 {
      color: #ffffff !important;
      text-shadow: 0 0 14px rgba(37,99,235,0.18);
      opacity: 1 !important;
    }
    .panel .prose h3,
    .panel .markdown h3 {
      font-size: 20px !important;
      font-weight: 700 !important;
      margin-bottom: 0.55em !important;
    }
    .panel .markdown-body h3 {
      font-size: 20px !important;
      font-weight: 700 !important;
      margin-bottom: 0.55em !important;
    }

    /* Panel body text: raise contrast */
    .panel .prose p,
    .panel .markdown p,
    .panel .prose li,
    .panel .markdown li {
      color: #cbd5e1 !important;
      opacity: 1 !important;
    }

    /* Explicit muted text blocks used by app.py */
    .muted,
    .muted * {
      color: #94a3b8 !important;
      opacity: 1 !important;
      font-size: 13px;
      font-weight: 600;
    }

    /* Make Upload/Result/Analysis/Report section titles extra bright */
    .panel h3,
    .panel .prose h3,
    .panel .markdown h3 {
      color: #f8fafc !important;
      text-shadow: 0 0 16px rgba(124,58,237,0.22);
    }

    /* Gradio component block titles like "Video" */
    .gradio-container .block-label,
    .gradio-container .block-title,
    .gradio-container .label,
    .gradio-container label {
      color: #f8fafc !important;
      opacity: 1 !important;
      font-weight: 700 !important;
      text-shadow: 0 0 12px rgba(37,99,235,0.10);
    }

    /* Make "分析报告 Report" title extra prominent */
    .page > .prose h3,
    .page > .markdown h3 {
      color: #ffffff !important;
      font-size: 22px !important;
      font-weight: 700 !important;
      text-shadow: 0 0 16px rgba(124,58,237,0.25);
    }
    .page .markdown-body h3 {
      color: #ffffff !important;
      font-size: 22px !important;
      font-weight: 700 !important;
      text-shadow: 0 0 16px rgba(124,58,237,0.25);
      opacity: 1 !important;
    }
    .panel strong {
      color: var(--t-title);
    }

    /* Gradio component labels / descriptions */
    .gradio-container label,
    .gradio-container .label,
    .gradio-container .wrap label {
      color: #f8fafc !important;
      font-weight: 700;
    }
    .gradio-container .hint,
    .gradio-container .description,
    .gradio-container .svelte-1ipelgc,
    .gradio-container .svelte-1gfkn6j {
      color: var(--t-muted) !important;
    }

    .upload-grid .video-input,
    .upload-grid .video-input > div,
    .upload-grid .video-input video {
      height: 260px !important;
      max-height: 260px !important;
    }

    .upload-grid .video-input video {
      border-radius: 14px !important;
      object-fit: cover !important;
      background: rgba(0,0,0,0.40) !important;
    }

    /* Video component chrome / empty state text */
    .gradio-container .video-input,
    .gradio-container .video-output,
    .gradio-container .video-input *,
    .gradio-container .video-output * {
      color: var(--t-body) !important;
    }

    /* Examples: brighten text */
    .gr-examples, .gr-examples * {
      color: #e2e8f0 !important;
    }
    .gr-examples label,
    .gr-examples .label {
      color: #94a3b8 !important;
      font-weight: 600;
    }
    .gr-examples .gr-button,
    .gr-examples button {
      border: 1px solid var(--border) !important;
      background: rgba(15,23,42,0.92) !important;
    }
    .gr-examples .gr-button:hover,
    .gr-examples button:hover {
      background: rgba(15,23,42,0.98) !important;
      box-shadow: 0 0 0 1px rgba(124,58,237,0.20), 0 10px 24px rgba(0,0,0,0.35);
    }

    .center-btn {
      display: flex;
      justify-content: center;
      margin-top: 10px;
    }

    .primary-btn button {
      background: var(--grad) !important;
      border: none !important;
      border-radius: 999px !important;
      padding: 12px 22px !important;
      font-weight: 800 !important;
      color: #ffffff !important;
      box-shadow: 0 10px 28px rgba(124,58,237,0.30);
    }
    .primary-btn button:hover {
      filter: brightness(1.08);
      transform: translateY(-1px);
      transition: 140ms ease;
      box-shadow: 0 0 0 1px rgba(255,255,255,0.10),
                  0 0 22px rgba(124,58,237,0.35),
                  0 14px 36px rgba(0,0,0,0.55);
    }

    /* KPI cards (Markdown blocks) */
    .card-md {
      border: 1px solid var(--border);
      background: var(--card);
      border-radius: 16px;
      padding: 14px 16px;
      box-shadow: var(--shadow);
    }
    .card-md h3 { color: var(--t-h2) !important; }
    .card-md h2 {
      color: var(--t-title) !important;
      font-size: 60px !important;
      line-height: 1.05 !important;
      font-weight: 800 !important;
      margin: 0.25em 0 0.15em 0 !important;
      letter-spacing: -0.6px;
    }
    .card-md p, .card-md li {
      color: #cbd5e1 !important;
    }
    .card-md em {
      color: #94a3b8 !important;
      font-style: normal;
    }
    .card-md strong {
      color: #f8fafc !important;
    }
    .card-md .kpi-label {
      color: #cbd5e1 !important;
      font-weight: 700;
    }
    .card-md .kpi-value {
      color: #f8fafc !important;
      font-weight: 800;
    }
    .card-md .kpi-note {
      color: #94a3b8 !important;
      font-weight: 600;
    }
    .card-md .status-excellent { color: #22c55e !important; }
    .card-md .status-good { color: #3b82f6 !important; }
    .card-md .status-warning { color: #f59e0b !important; }

    /* Glass secondary button (re-analyze / back to upload) */
    .glass-btn button {
      background: rgba(15,23,42,0.55) !important;
      border: 1px solid rgba(255,255,255,0.12) !important;
      color: #e2e8f0 !important;
      font-weight: 700 !important;
      border-radius: 999px !important;
      padding: 10px 16px !important;
      box-shadow: 0 10px 26px rgba(0,0,0,0.35);
    }
    .glass-btn button:hover {
      background: rgba(15,23,42,0.80) !important;
      box-shadow: 0 0 0 1px rgba(255,255,255,0.10),
                  0 0 18px rgba(37,99,235,0.22),
                  0 14px 34px rgba(0,0,0,0.55);
      transform: translateY(-1px);
      transition: 140ms ease;
    }

    /* Precise title overrides (fixes dim section headings) */
    .section-title,
    .section-title * {
      color: #ffffff !important;
      opacity: 1 !important;
      font-weight: 700 !important;
      text-shadow: 0 0 16px rgba(124,58,237,0.30);
    }
    .field-title,
    .field-title * {
      color: #f8fafc !important;
      opacity: 1 !important;
      font-weight: 600 !important;
      text-shadow: 0 0 12px rgba(37,99,235,0.12);
    }

    .video-panel {
      margin-top: 14px;
      padding: 14px;
      background: var(--card);
      border: 1px solid var(--border);
    }

    .video-output {
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
    }
    .video-output video {
      border-radius: 18px !important;
      box-shadow: var(--shadow);
      background: rgba(2,6,23,0.55) !important;
    }

    .report-card {
      border: 1px solid var(--border);
      background: var(--card);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 14px 14px;
      overflow: hidden;
    }

    .report-card:hover {
      transform: translateY(-1px);
      transition: 160ms ease;
      background: var(--card-hover);
    }

    /* Make markdown headings slightly tighter inside cards */
    .report-card h2, .report-card h3 {
      margin-top: 0.1em;
      color: var(--t-h2) !important;
    }
    .report-card p, .report-card li {
      color: #e2e8f0 !important;
    }
    .report-card em {
      color: var(--t-muted) !important;
      font-style: normal;
    }
    .report-card strong {
      color: var(--t-title) !important;
    }
    """


def run_grading(
    teacher_video: Optional[str] = None,
    student_video: Optional[str] = None,
):
    print(teacher_video)
    print(student_video)

    try:
        video_processor = VideoProcessor()
        if teacher_video is None or student_video is None:
            # For dashboard: require both videos for grading.
            # Keep result section hidden if inputs are missing.
            return (
                None,  # output_video
                '',  # overall_card
                '',  # sync_card
                '',  # upper_card
                '',  # lower_card
                '',  # torso_card
                '',  # suggestion_card
                gr.update(visible=False),  # result_area
                gr.update(visible=False),  # reset_button
            )

        output_video, scores = video_processor.run(
            teacher_video,
            student_video,
            return_scores=True,
        )
        cards = generate_dance_report_cards(scores, sync_smooth_window=30)
        # cards: (overall, upper, lower, torso, sync, suggestion)
        overall_md, upper_md, lower_md, torso_md, sync_md, suggestion_md = cards
        return (
            output_video,
            overall_md,
            sync_md,
            upper_md,
            lower_md,
            torso_md,
            suggestion_md,
            gr.update(visible=True),  # result_area
            gr.update(visible=True),  # reset_button
        )
    except Exception:
        err = traceback.format_exc()
        msg = (
            '### ❌ 分析失败\n\n'
            '请检查环境依赖与日志（如 mmcv / ffmpeg / CUDA）。\n\n'
            '```text\n'
            f'{err}'
            '```\n')
        return (
            None,
            msg,
            '',
            '',
            '',
            '',
            '',
            gr.update(visible=True),   # result_area
            gr.update(visible=True),   # reset_button
        )


def reset_dashboard():
    """Return the dashboard to initial upload state without page refresh."""
    return (
        None,  # student_video
        None,  # teacher_video
        None,  # output_video
        '',  # overall_card
        '',  # sync_card
        '',  # upper_card
        '',  # lower_card
        '',  # torso_card
        '',  # suggestion_card
        gr.update(visible=False),  # result_area
        gr.update(visible=False),  # reset_button
    )


# download video resources
mkdir_or_exist(os.path.join(project_path, 'resources'))
_download_if_missing(
    'https://download.openmmlab.com/mmpose/v1/projects/just_dance/tom.mp4',
    os.path.join(project_path, 'resources/tom.mp4'),
)
_download_if_missing(
    'https://download.openmmlab.com/mmpose/v1/projects/just_dance/idol_producer.mp4',
    os.path.join(project_path, 'resources/idol_producer.mp4'),
)
_download_if_missing(
    'https://download.openmmlab.com/mmpose/v1/projects/just_dance/tsinghua_30fps.mp4',
    os.path.join(project_path, 'resources/tsinghua_30fps.mp4'),
)
_download_if_missing(
    'https://download.openmmlab.com/mmpose/v1/projects/just_dance/student1.mp4',
    os.path.join(project_path, 'resources/student1.mp4'),
)
_download_if_missing(
    'https://download.openmmlab.com/mmpose/v1/projects/just_dance/bear_teacher.mp4',
    os.path.join(project_path, 'resources/bear_teacher.mp4'),
)

def create_demo() -> gr.Blocks:
    """Create the Gradio UI (Spaces-friendly, no auto-launch on import)."""
    with gr.Blocks(css=_dashboard_css()) as demo:
        with gr.Column(elem_classes=['page']):
            with gr.Row(elem_classes=['header']):
                with gr.Column(scale=3):
                    gr.Markdown(
                        '<div class="header-title">JustDance · AI Motion Analysis Dashboard</div>'
                        '<div class="header-sub">基于人体关键点相似度与时间对齐的动作分析（非音乐节拍检测）</div>'
                    )
                with gr.Column(scale=1):
                    gr.Markdown(
                        '<div class="header-sub" style="text-align:right;">'
                        'Theme: <b>Purple/Blue</b> · Mode: <b>Dance Analysis</b>'
                        '</div>')

            with gr.Row():
                # Left: Upload area
                with gr.Column(scale=6,
                               min_width=560,
                               elem_classes=['panel'],
                               elem_id='upload-panel'):
                    gr.Markdown('### 🎬 上传视频 Upload',
                                elem_classes=['section-title'])
                    with gr.Row(elem_classes=['upload-grid']):
                        with gr.Column(scale=1, min_width=260):
                            gr.Markdown('**学生视频 Student**',
                                        elem_classes=['field-title'])
                            student_video = gr.Video(
                                elem_classes=['video-input'])
                            gr.Examples([
                                os.path.join(project_path, 'resources/tom.mp4'),
                                os.path.join(project_path,
                                             'resources/tsinghua_30fps.mp4'),
                                os.path.join(project_path,
                                             'resources/student1.mp4')
                            ], student_video)
                        with gr.Column(scale=1, min_width=260):
                            gr.Markdown('**教师视频 Teacher**',
                                        elem_classes=['field-title'])
                            teacher_video = gr.Video(
                                elem_classes=['video-input'])
                            gr.Examples([
                                os.path.join(project_path,
                                             'resources/idol_producer.mp4'),
                                os.path.join(project_path,
                                             'resources/bear_teacher.mp4')
                            ], teacher_video)

                    with gr.Row(elem_classes=['center-btn']):
                        analyze_btn = gr.Button(
                            '开始分析 Start Analysis',
                            variant='primary',
                            elem_classes=['primary-btn'],
                        )

                # Right: Result area (KPI cards)
                with gr.Column(scale=4,
                               min_width=420,
                               elem_classes=['panel'],
                               visible=False) as result_section:
                    with gr.Row():
                        with gr.Column(scale=1):
                            reset_btn = gr.Button(
                                '🔄 重新分析',
                                variant='secondary',
                                visible=False,
                                elem_classes=['glass-btn'],
                            )
                    gr.Markdown('### 📊 结果概览 Result',
                                elem_classes=['section-title'])
                    gr.Markdown(
                        '右侧卡片为最终统计（分部位评分仅在下方报告卡片中展示）。',
                        elem_classes=['muted'],
                    )
                    overall_card = gr.Markdown(elem_classes=['card-md'])
                    sync_card = gr.Markdown(elem_classes=['card-md'])

            # Analysis video area
            with gr.Row():
                with gr.Column(elem_classes=['panel', 'video-panel']):
                    gr.Markdown('### 🎥 分析视频 Analysis Video',
                                elem_classes=['section-title'])
                    output_video = _create_output_video_component()

            # Report cards
            with gr.Column():
                gr.Markdown('### 🧾 分析报告 Report',
                            elem_classes=['section-title'])
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        upper_card = gr.Markdown(elem_classes=['report-card'])
                    with gr.Column(scale=1, min_width=320):
                        lower_card = gr.Markdown(elem_classes=['report-card'])
                    with gr.Column(scale=1, min_width=320):
                        torso_card = gr.Markdown(elem_classes=['report-card'])

                with gr.Row():
                    with gr.Column(scale=1, min_width=980):
                        suggestion_card = gr.Markdown(
                            elem_classes=['report-card'])

            analyze_btn.click(
                fn=run_grading,
                inputs=[teacher_video, student_video],
                outputs=[
                    output_video,
                    overall_card,
                    sync_card,
                    upper_card,
                    lower_card,
                    torso_card,
                    suggestion_card,
                    result_section,
                    reset_btn,
                ],
            )

            reset_btn.click(
                fn=reset_dashboard,
                inputs=[],
                outputs=[
                    student_video,
                    teacher_video,
                    output_video,
                    overall_card,
                    sync_card,
                    upper_card,
                    lower_card,
                    torso_card,
                    suggestion_card,
                    result_section,
                    reset_btn,
                ],
                _js=(
                    "() => {const el=document.getElementById('upload-panel');"
                    "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});} }"
                ),
            )

    gr.close_all()
    demo.queue()
    return demo


if __name__ == '__main__':
    demo = create_demo()
    demo.launch()
