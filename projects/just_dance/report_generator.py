from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ScoreStats:
    mean: float
    std: float
    low_ratio: float  # fraction of frames with score < low_threshold


def sliding_mean(scores: Sequence[float], window: int = 30) -> List[float]:
    """Simple trailing-window sliding mean.

    For the first frames where there are <window values, uses mean of available
    prefix values so the output length equals input length.
    """
    if window <= 0:
        raise ValueError('window must be positive')
    buf: deque[float] = deque(maxlen=window)
    out: List[float] = []
    s = 0.0
    for x in scores:
        x = float(x)
        if len(buf) == buf.maxlen:
            s -= buf[0]
        buf.append(x)
        s += x
        out.append(s / len(buf))
    return out


def compute_stats(scores: Sequence[float],
                  low_threshold: float = 60.0) -> ScoreStats:
    arr = np.asarray(list(scores), dtype=np.float32)
    if arr.size == 0:
        return ScoreStats(mean=0.0, std=0.0, low_ratio=1.0)
    mean = float(arr.mean())
    std = float(arr.std())
    low_ratio = float((arr < low_threshold).mean())
    return ScoreStats(mean=mean, std=std, low_ratio=low_ratio)


def _level_text(mean_score: float) -> str:
    if mean_score < 60.0:
        return '需要重点改进（<60）'
    if mean_score < 80.0:
        return '基本完成但稳定性不足（60-80）'
    return '表现较好（≥80）'


def _format_stats_line(name_cn: str, stats: ScoreStats) -> str:
    return (f'- **{name_cn}**：均值 **{stats.mean:.1f}**，'
            f'标准差 **{stats.std:.1f}**，'
            f'低分占比(<60) **{stats.low_ratio * 100:.1f}%**，'
            f'结论：**{_level_text(stats.mean)}**')


def _status_label(mean_score: float) -> str:
    if mean_score < 60.0:
        return 'Needs Improvement'
    if mean_score < 80.0:
        return 'Good'
    return 'Excellent'


def _status_class(status: str) -> str:
    status = status.strip().lower()
    if status == 'excellent':
        return 'status-excellent'
    if status == 'good':
        return 'status-good'
    return 'status-warning'


def generate_dance_report_cards(
        scores: Mapping[str, Sequence[float]],
        *,
        sync_smooth_window: int = 30,
        low_threshold: float = 60.0
) -> Tuple[str, str, str, str, str, str]:
    """Generate 6 markdown card blocks for the dashboard.

    Returns:
        (overall_card, upper_card, lower_card, torso_card, sync_card, suggestion_card)
    """
    required = ('total', 'upper', 'lower', 'torso', 'sync')
    missing = [k for k in required if k not in scores]
    if missing:
        raise KeyError(f'missing score keys: {missing}')

    total_seq = list(map(float, scores['total']))
    upper_seq = list(map(float, scores['upper']))
    lower_seq = list(map(float, scores['lower']))
    torso_seq = list(map(float, scores['torso']))
    sync_raw = list(map(float, scores['sync']))
    sync_seq = sliding_mean(sync_raw, window=sync_smooth_window)

    total_stats = compute_stats(total_seq, low_threshold=low_threshold)
    upper_stats = compute_stats(upper_seq, low_threshold=low_threshold)
    lower_stats = compute_stats(lower_seq, low_threshold=low_threshold)
    torso_stats = compute_stats(torso_seq, low_threshold=low_threshold)
    sync_stats = compute_stats(sync_seq, low_threshold=low_threshold)

    parts = {
        '上肢': upper_stats.mean,
        '下肢': lower_stats.mean,
        '躯干': torso_stats.mean,
    }
    weakest_part = min(parts, key=parts.get)
    weakest_mean = parts[weakest_part]

    status = _status_label(total_stats.mean)
    status_cls = _status_class(status)
    overall_card = '\n'.join([
        '### ⭐ 综合评分 Overall',
        '',
        f'## **{total_stats.mean:.1f}** / 100',
        f'- <span class="kpi-label">状态</span>：'
        f'<span class="kpi-value {status_cls}">{status}</span>'
        f' <span class="kpi-note">（{_level_text(total_stats.mean)}）</span>',
        f'- <span class="kpi-label">帧数</span>：'
        f'<span class="kpi-value">{len(total_seq)}</span>',
        '',
        _format_stats_line('综合总评分', total_stats),
    ])

    upper_card = '\n'.join([
        '### 💪 上肢 Upper Body',
        '',
        f'## **{upper_stats.mean:.1f}** / 100',
        _format_stats_line('上肢评分', upper_stats),
    ])

    lower_card = '\n'.join([
        '### 🦵 下肢 Lower Body',
        '',
        f'## **{lower_stats.mean:.1f}** / 100',
        _format_stats_line('下肢评分', lower_stats),
    ])

    torso_card = '\n'.join([
        '### 🧍 躯干 Torso',
        '',
        f'## **{torso_stats.mean:.1f}** / 100',
        _format_stats_line('躯干评分', torso_stats),
    ])

    sync_card = '\n'.join([
        '### 🔄 动作同步 Sync Score',
        '',
        f'## **{sync_stats.mean:.1f}** / 100',
        '- <span class="kpi-label">含义</span>：'
        '<span class="kpi-note">学生动作与教师动作在时间对齐路径上的同步程度（非音乐节拍匹配）</span>',
        f'- <span class="kpi-label">统计口径</span>：'
        f'<span class="kpi-note">原始 sync 做 {sync_smooth_window} 帧滑动平均后统计</span>',
        '',
        _format_stats_line('动作同步 Sync Score（平滑后）', sync_stats),
    ])

    guidance: List[str] = []
    guidance.append(
        f'- **薄弱部位**：**{weakest_part}**（均值 **{weakest_mean:.1f}**）')

    if weakest_part == '上肢':
        guidance.extend([
            '- **上肢改进**：优先保证肩—肘—腕链条的延展与稳定，避免手腕“漂移”。',
            '- **动作要点**：手臂抬放路径尽量一致；肘关节角度变化要干净；手腕末端要有明确落点。',
        ])
    elif weakest_part == '下肢':
        guidance.extend([
            '- **下肢改进**：重点练步伐落点与膝踝稳定，避免重心飘导致动作幅度失真。',
            '- **动作要点**：髋—膝—踝协同发力；落地时膝盖朝向稳定；跨步/点步的节奏要准。',
        ])
    else:
        guidance.extend([
            '- **躯干改进**：优先练核心控制与肩胯对齐，减少上身晃动带来的整体失配。',
            '- **动作要点**：保持胸腔朝向稳定；转体时以核心带动；肩胯旋转幅度与节奏统一。',
        ])

    if sync_stats.mean < 60.0:
        guidance.extend([
            '- **同步性改进（重点）**：建议先慢速跟练，对齐“起势/落点/停顿”三个关键拍点，再逐步提速。',
            '- **练习方法**：把动作拆成 2-4 拍小段循环；先保证同拍到位，再追求幅度与细节。',
        ])
    elif sync_stats.mean < 80.0:
        guidance.append(
            '- **同步性改进**：整体能跟上，但容易在动作切换处提前或滞后；重点练转场与停顿的拍点。'
        )
    else:
        guidance.append(
            '- **同步性表现**：整体对齐较好；建议在保持同步的同时提升动作幅度一致性与稳定性。'
        )

    stability_notes: List[str] = []
    for name_cn, st in (('综合总评分', total_stats), ('上肢评分', upper_stats),
                        ('下肢评分', lower_stats), ('躯干评分', torso_stats),
                        ('动作同步 Sync Score（平滑后）', sync_stats)):
        if 60.0 <= st.mean < 80.0 and st.std >= 12.0:
            stability_notes.append(
                f'- **{name_cn}**：均值在 60-80，但波动较大（std {st.std:.1f}），建议增加重复次数，优先把动作做“稳”。'
            )
        if st.low_ratio >= 0.25:
            stability_notes.append(
                f'- **{name_cn}**：低于 60 分的帧占比 **{st.low_ratio * 100:.1f}%**，说明存在明显掉分段，建议放慢速度定位问题动作。'
            )

    suggestion_card_lines: List[str] = [
        '### 🧠 动作建议 Suggestions',
        '',
        f'- **总体建议**：{_level_text(total_stats.mean)}',
        '',
    ]
    suggestion_card_lines.extend(guidance)
    if stability_notes:
        suggestion_card_lines.append('')
        suggestion_card_lines.append('#### 📌 稳定性与掉分提示')
        suggestion_card_lines.append('')
        suggestion_card_lines.extend(stability_notes)

    suggestion_card_lines.append('')
    suggestion_card_lines.append(
        '---\n'
        '*说明：评分基于每帧关键点距离与可见性估计，用于对比与定位问题，不代表绝对舞蹈水平。*'
    )

    suggestion_card = '\n'.join(suggestion_card_lines)

    return (overall_card, upper_card, lower_card, torso_card, sync_card,
            suggestion_card)


def generate_dance_report_md(
        scores: Mapping[str, Sequence[float]],
        *,
        sync_smooth_window: int = 30,
        low_threshold: float = 60.0) -> str:
    """Generate a Chinese Markdown dance analysis report.

    Args:
        scores: Mapping containing per-frame sequences for keys:
            total/upper/lower/torso/sync. Values are per-frame 0-100 scores.
        sync_smooth_window: Sliding mean window for sync before analysis.
        low_threshold: Threshold for "low score" ratio.

    Returns:
        Markdown string.
    """
    required = ('total', 'upper', 'lower', 'torso', 'sync')
    missing = [k for k in required if k not in scores]
    if missing:
        raise KeyError(f'missing score keys: {missing}')

    total_seq = list(map(float, scores['total']))
    upper_seq = list(map(float, scores['upper']))
    lower_seq = list(map(float, scores['lower']))
    torso_seq = list(map(float, scores['torso']))
    sync_raw = list(map(float, scores['sync']))
    sync_seq = sliding_mean(sync_raw, window=sync_smooth_window)

    total_stats = compute_stats(total_seq, low_threshold=low_threshold)
    upper_stats = compute_stats(upper_seq, low_threshold=low_threshold)
    lower_stats = compute_stats(lower_seq, low_threshold=low_threshold)
    torso_stats = compute_stats(torso_seq, low_threshold=low_threshold)
    sync_stats = compute_stats(sync_seq, low_threshold=low_threshold)

    parts = {
        '上肢': upper_stats.mean,
        '下肢': lower_stats.mean,
        '躯干': torso_stats.mean,
    }
    weakest_part = min(parts, key=parts.get)
    weakest_mean = parts[weakest_part]

    # Guidance templates
    guidance = []
    if weakest_part == '上肢':
        guidance.extend([
            '- **上肢改进**：优先保证肩—肘—腕链条的延展与稳定，避免手腕“漂移”。',
            '- **动作要点**：手臂抬放路径尽量一致；肘关节角度变化要干净；手腕末端要有明确落点。',
        ])
    elif weakest_part == '下肢':
        guidance.extend([
            '- **下肢改进**：重点练步伐落点与膝踝稳定，避免重心飘导致动作幅度失真。',
            '- **动作要点**：髋—膝—踝协同发力；落地时膝盖朝向稳定；跨步/点步的节奏要准。',
        ])
    else:  # torso
        guidance.extend([
            '- **躯干改进**：优先练核心控制与肩胯对齐，减少上身晃动带来的整体失配。',
            '- **动作要点**：保持胸腔朝向稳定；转体时以核心带动；肩胯旋转幅度与节奏统一。',
        ])

    if sync_stats.mean < 60.0:
        guidance.extend([
            '- **同步性改进（重点）**：建议先慢速跟练，对齐“起势/落点/停顿”三个关键拍点，再逐步提速。',
            '- **练习方法**：把动作拆成 2-4 拍小段循环；先保证同拍到位，再追求幅度与细节。',
        ])
    elif sync_stats.mean < 80.0:
        guidance.extend([
            '- **同步性改进**：整体能跟上，但容易在动作切换处提前或滞后；重点练转场与停顿的拍点。',
        ])
    else:
        guidance.extend([
            '- **同步性表现**：整体对拍较好；建议在保持节奏的同时提升动作幅度一致性与稳定性。',
        ])

    # Stability hints (variance / low ratio)
    stability_notes = []
    for name_cn, st in (('综合总评分', total_stats), ('上肢评分', upper_stats),
                        ('下肢评分', lower_stats), ('躯干评分', torso_stats),
                        ('同步评分(平滑后)', sync_stats)):
        if st.mean >= 60.0 and st.mean < 80.0 and st.std >= 12.0:
            stability_notes.append(
                f'- **{name_cn}**：均值在 60-80，但波动较大（std {st.std:.1f}），'
                f'建议增加重复次数，优先把动作做“稳”。')
        if st.low_ratio >= 0.25:
            stability_notes.append(
                f'- **{name_cn}**：低于 60 分的帧占比 **{st.low_ratio * 100:.1f}%**，'
                f'说明存在明显掉分段，建议放慢速度定位问题动作。')

    md_lines: List[str] = []
    md_lines.append('## 舞蹈动作分析报告')
    md_lines.append('')
    md_lines.append(f'- **帧数**：{len(total_seq)}')
    md_lines.append(
        f'- **同步评分口径**：对原始 sync 做 {sync_smooth_window} 帧滑动平均后统计')
    md_lines.append('')

    md_lines.append('## 1. 综合总评分')
    md_lines.append('')
    md_lines.append(_format_stats_line('综合总评分', total_stats))
    md_lines.append('')

    md_lines.append('## 2. 分部位评分')
    md_lines.append('')
    md_lines.append(_format_stats_line('上肢评分', upper_stats))
    md_lines.append(_format_stats_line('下肢评分', lower_stats))
    md_lines.append(_format_stats_line('躯干评分', torso_stats))
    md_lines.append('')

    md_lines.append('## 3. 动作同步 Sync Score')
    md_lines.append('')
    md_lines.append(_format_stats_line('动作同步 Sync Score（平滑后）', sync_stats))
    md_lines.append('')

    md_lines.append('## 4. 薄弱部位分析')
    md_lines.append('')
    md_lines.append(
        f'- **薄弱部位**：**{weakest_part}**（均值 **{weakest_mean:.1f}**）')
    md_lines.append(
        '- **解读**：薄弱部位通常会拖累整体观感（线条/力度/稳定性）。建议先把该部位练稳，再整体提速。'
    )
    md_lines.append('')

    md_lines.append('## 5. 舞蹈动作指导建议')
    md_lines.append('')
    md_lines.extend(guidance)
    if stability_notes:
        md_lines.append('')
        md_lines.append('### 稳定性与掉分提示')
        md_lines.append('')
        md_lines.extend(stability_notes)
    md_lines.append('')

    md_lines.append('---')
    md_lines.append(
        '说明：评分基于每帧关键点距离与可见性（置信度阈值）估计，建议把分数用于“对比与定位问题”，而非绝对水平判定。'
    )
    md_lines.append('')

    return '\n'.join(md_lines)

