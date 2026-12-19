"""Build a polished 6-page Chinese academic technical report (DOCX) from verified JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"

BLACK = RGBColor(0x00, 0x00, 0x00)
GRAY = RGBColor(0x55, 0x55, 0x55)


def set_run_font(
    run,
    cn_font: str = "SimSun",
    en_font: str = "Times New Roman",
    size_pt: float = 9.5,
    bold: bool = False,
    color: RGBColor = BLACK,
) -> None:
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)


def add_body_p(
    doc: Document,
    text: str,
    space_after: float = 3.0,
    size_pt: float = 9.5,
    indent: bool = True,
    line_spacing: float = 1.20,
    align: int = WD_ALIGN_PARAGRAPH.JUSTIFY,
) -> Any:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if indent:
        p.paragraph_format.first_line_indent = Pt(size_pt * 2.0)
    r = p.add_run(text)
    set_run_font(r, cn_font="SimSun", en_font="Times New Roman", size_pt=size_pt, color=BLACK)
    return p


def add_h1(doc: Document, text: str, space_before: float = 6.5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(2.6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, cn_font="SimHei", en_font="Times New Roman", size_pt=11.4, bold=True, color=BLACK)


def add_h2(doc: Document, text: str, space_before: float = 4.5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(2.2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, cn_font="SimHei", en_font="Times New Roman", size_pt=10.0, bold=True, color=BLACK)


def set_cell_margins(cell, top=36, bottom=36, left=46, right=46) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_three_line_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def set_cell_bottom_border(cell, sz: int = 6) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
        '</w:tcBorders>'
    )
    tcPr.append(tcBorders)


def add_three_line_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    aligns: list[int] | None = None,
    font_pt: float = 7.6,
    bold_rows: set[int] | None = None,
    keep_together: bool = True,
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_three_line_table_borders(table)

    total_twips = sum(int(round(w * 567)) for w in col_widths_cm)
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_twips}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    tblGrid = table._tbl.tblGrid
    for gc, w_cm in zip(tblGrid.findall(qn("w:gridCol")), col_widths_cm):
        gc.set(qn("w:w"), str(int(round(w_cm * 567))))

    hdr_trPr = table.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=42, bottom=42, left=44, right=44)
        set_cell_bottom_border(cell, sz=6)
        p = cell.paragraphs[0]
        p.alignment = aligns[j] if aligns else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        if keep_together:
            p.paragraph_format.keep_with_next = True
        r = p.add_run(h)
        set_run_font(r, cn_font="SimHei", en_font="Times New Roman", size_pt=font_pt, bold=True, color=BLACK)

    for i, row in enumerate(rows):
        trPr = table.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        is_b = bold_rows is not None and i in bold_rows
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=32, bottom=32, left=44, right=44)
            p = cell.paragraphs[0]
            p.alignment = aligns[j] if aligns else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            if keep_together and i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(val)
            set_run_font(r, cn_font="SimSun", en_font="Times New Roman", size_pt=font_pt, bold=is_b, color=BLACK)


def add_caption(doc: Document, text: str, space_before: float = 2.8, space_after: float = 2.0, keep_with_next: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep_with_next
    r = p.add_run(text)
    set_run_font(r, cn_font="SimHei", en_font="Times New Roman", size_pt=8.8, bold=True, color=BLACK)


def add_figure(doc: Document, img_path: Path, width_cm: float, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3.0)
    p.paragraph_format.space_after = Pt(1.0)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))
    add_caption(doc, caption, space_before=1.2, space_after=3.5, keep_with_next=False)


def configure_header_footer(section) -> None:
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(2)
    pPr = hp._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="2" w:color="888888"/></w:pBdr>'))
    hr = hp.add_run("《深度学习》课程设计技术报告")
    set_run_font(hr, cn_font="SimSun", en_font="Times New Roman", size_pt=8.5, color=GRAY)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("第 ")
    set_run_font(r1, cn_font="SimSun", en_font="Times New Roman", size_pt=8.5, color=GRAY)
    fp._p.append(parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w")))
    r2 = fp.add_run(" 页 / 共 ")
    set_run_font(r2, cn_font="SimSun", en_font="Times New Roman", size_pt=8.5, color=GRAY)
    fp._p.append(parse_xml(r'<w:fldSimple %s w:instr="NUMPAGES"/>' % nsdecls("w")))
    r3 = fp.add_run(" 页")
    set_run_font(r3, cn_font="SimSun", en_font="Times New Roman", size_pt=8.5, color=GRAY)


def build() -> Path:
    report = json.loads((ROOT / "results" / "analysis_report.json").read_text(encoding="utf-8"))
    vis_manifest = json.loads((ROOT / "results" / "manifests" / "visible_examples_verified.json").read_text(encoding="utf-8"))
    selftest = json.loads((ROOT / "results" / "manifests" / "sandbox_selftest.json").read_text(encoding="utf-8"))
    cases = json.loads((ROOT / "results" / "case_studies.json").read_text(encoding="utf-8"))

    nem = report["models"]["nvidia/nemotron-3.5-bolt-e4b"]
    lag = report["models"]["poolside/laguna-xs-2.1"]

    nem_m0 = nem["points"]["M0_R0"]["scopes"]["all_164"]
    nem_m2_r2 = nem["points"]["M2_R2"]["scopes"]["all_164"]
    lag_m0 = lag["points"]["M0_R0"]["scopes"]["all_164"]
    lag_m3_r2 = lag["points"]["M3_R2"]["scopes"]["all_164"]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.75)
    sec.bottom_margin = Cm(1.75)
    sec.left_margin = Cm(1.95)
    sec.right_margin = Cm(1.95)
    configure_header_footer(sec)

    # Title & Student Metadata
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4.5)
    r_t = p_title.add_run("基于执行反馈与自反思机制的轻量级大语言模型代码生成研究")
    set_run_font(r_t, cn_font="SimHei", en_font="Times New Roman", size_pt=15.0, bold=True, color=BLACK)

    p_m1 = doc.add_paragraph()
    p_m1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_m1.paragraph_format.space_after = Pt(6.0)
    r_m1 = p_m1.add_run("姓名：张耀天　　学号：2026439115　　专业：集成电路　　日期：2026 年 12 月")
    set_run_font(r_m1, cn_font="SimSun", en_font="Times New Roman", size_pt=9.5, color=BLACK)

    # Abstract & Keywords
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(3.0)
    p_abs.paragraph_format.line_spacing = 1.18
    r_a1 = p_abs.add_run("摘　要：")
    set_run_font(r_a1, cn_font="SimHei", en_font="Times New Roman", size_pt=9.2, bold=True, color=BLACK)
    r_a2 = p_abs.add_run(
        "轻量级云端代码模型在集成电路自动化脚本开发与日常软件工程中响应快、开销低，但单次生成仍常遗漏边界条件或发生输出截断。本文在统一候选组装规则的 HumanEval（164 题）与 EvalPlus HumanEval+ v0.1.10 上，测试云端托管的 nvidia/nemotron-3.5-bolt-e4b 与 poolside/laguna-xs-2.1，在共享初始生成、隔离隐藏测试的条件下，系统比较单次生成（M0）、无反馈自主修改（M1）、执行反馈直接修复（M2）与执行反馈结合显式反思（M3）四种策略，并结合 10,000 次配对 Bootstrap、双侧精确 McNemar 检验及选择性早停消融（M1-S R1）评估实际收益与适用边界。实验显示，引入执行反馈在两款模型上均带来零退化的正向提升：Nemotron 由 "
        f"{nem_m0['orig_pass']}/164（{nem_m0['orig_rate']*100:.1f}%）升至 M2 第 2 轮 {nem_m2_r2['orig_pass']}/164（{nem_m2_r2['orig_rate']*100:.1f}%，+8.54 pp，McNemar p=0.00012），Laguna 由 {lag_m0['orig_pass']}/164（{lag_m0['orig_rate']*100:.1f}%）升至 M3 第 2 轮 {lag_m3_r2['orig_pass']}/164（{lag_m3_r2['orig_rate']*100:.1f}%，+3.05 pp，McNemar p=0.0625，稀疏翻转下对检验方法较为敏感）。M1-S R1 消融表明，公开测试筛选与早停机制足以保护初始正确代码并主导零退化表现，而具体报错反馈在此基础上进一步带来额外修复收益（各多修 3 题，探索性 p=0.25）；两轮累计增量 Token 中，Laguna 的 M1 消耗约为反馈组的 6.6–12.6 倍且出现净退化（147 降至 145），Nemotron 对应倍数为 2.2–3.9 倍。在相同最大额外调用次数（≤2 次/题，并非等计算预算）约束下，M2 第 2 轮与 M3 第 1 轮在 Nemotron（14/23 vs 11/23，p=0.375）和 Laguna（4/8 vs 5/8，p=1.000）上均未见统计显著差异。尽管原始隐藏测试未检出伪修复，HumanEval+ 仍暴露出 3–6 题扩展边界失败，其中两种反馈策略第 2 轮末相对 M0 新增的残余漏检为 0–1 题。"
    )
    set_run_font(r_a2, cn_font="SimSun", en_font="Times New Roman", size_pt=9.2, color=BLACK)

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.space_after = Pt(4.5)
    r_k1 = p_kw.add_run("关键词：")
    set_run_font(r_k1, cn_font="SimHei", en_font="Times New Roman", size_pt=9.2, bold=True, color=BLACK)
    r_k2 = p_kw.add_run("代码生成；执行反馈；显式自反思；精确 McNemar 检验；选择性早停消融；集成电路脚本")
    set_run_font(r_k2, cn_font="SimSun", en_font="Times New Roman", size_pt=9.2, color=BLACK)

    # Section 1
    add_h1(doc, "1 研究问题与背景", space_before=5.5)
    add_body_p(
        doc,
        "在集成电路设计与 EDA 工具链日常研发中，工程师频繁借助 Python 脚本完成网表预处理、时序报告解析及测试向量核对等工作。在此类高频交互场景及常规软件开发中，通过云端 API 调用轻量级大语言模型能够在较低的延迟与费用下获得即时编码辅助。但与超大参数前沿模型相比，轻量级模型在零样本单次生成（Zero-shot）时更容易遗漏边缘条件，或在复杂分支中受长度限制而发生语法残缺。",
        space_after=2.8,
    )
    add_body_p(
        doc,
        "自回归模型在缺乏外部校验器时，本质上仅能依据已有上下文预测概率较高的代码片段，难以对自身生成结果的语义正确性做出可靠判定。若将候选代码运行于单元测试并把报错信息 e_k 传回上下文，下一轮生成便从单纯依赖题面的 P(y|x) 转为包含执行证据的条件生成 P(y_{k+1}|x, y_k, e_k)，从而帮助模型收窄错误定位范围。与无外部反馈的自我审校（简化版 Self-Refine[2]）相比，结合报错先生成错误分析再修复（简化版 Reflexion[3]）在直觉上更具条理，但额外占用一次模型调用并增加了上下文开销，错误分析本身也可能偏离真正缺陷。",
        space_after=2.8,
    )
    add_body_p(
        doc,
        "围绕这一实际工程权衡，本文采用公开 Python 函数基准模拟受限迭代修复流程，将讨论范围严格限定于所测云端轻量模型、固定解码设置及短函数任务，避免外推至大型工程。研究重点回答三个问题：RQ1 考察引入公开示例执行反馈相较初始生成 M0 与无反馈自改 M1 能否更稳定地提升通过率，并通过消融厘清筛选保护与错误信息的各自作用；RQ2 在相同最大额外调用次数（≤2 次/题）约束下对比 M2 第 2 轮与 M3 第 1 轮，评估显式反思在正确率与多元成本上的得失；RQ3 结合日志与扩展测试分析修复失效、重复生成停滞及边界漏检的成因。",
        space_after=3.0,
    )

    # Section 2
    add_h1(doc, "2 数据、测试隔离与实验环境", space_before=5.5)
    add_body_p(
        doc,
        f"全部实验于 2026 年 12 月 18 日完成。数据基准采用 OpenAI HumanEval[1]（164 题）以及按题号与入口函数完全对齐的 EvalPlus HumanEval+ v0.1.10[4]。为防止隐藏测试进入修复循环，我们编写了纯静态 AST 与正则解析器，仅从题面 docstring 中提取格式规范的输入输出示例（涵盖 doctest、assert、==、=>、-> 等），初始覆盖 142 题共 401 条样例。随后在隔离容器内用官方参考解逐条复核，剔除题面自身存在歧义或笔误的 7 条样例（涉及 HumanEval/47、116、130、148），最终冻结有效公开示例 {vis_manifest['n_vis_verified']}/164 题（86.0%，共 {vis_manifest['total_examples']} 条），其余 23 题公开状态记作 NA。需要说明的是，这一隔离流程能够杜绝实验运行期的隐藏测试信息泄露，却无法排除公开基准在模型预训练阶段被纳入语料的可能性。此外，离线评测统一保留题面顶层前置辅助函数定义（涉及 HumanEval/10、32、38、50，如 encode_cyclic 与 encode_shift），使原始 HumanEval 与 EvalPlus Base 保持完全一致的候选组装规则，消除两题因缺少辅助函数导致的环境偏差（全量 14 个评测点差异均为 0）。",
        space_after=2.8,
    )
    add_body_p(
        doc,
        f"模型推理通过 NVIDIA NIM Chat API 串行调用两款云端轻量级模型（均关闭流式传输且实测 reasoning_tokens=0）：偏向通用推理的 nvidia/nemotron-3.5-bolt-e4b 与代码专用的 poolside/laguna-xs-2.1。为尽可能降低采样随机性（云端服务底层调度或硬件浮点累加以至极少数情况下仍可能存在非确定性），所有对比均固定 temperature=0.0、seed=42，并将单次代码生成与反思生成上限分别设在 512 与 256 Token。由于 EvalPlus 官方评测脚本依赖 POSIX 的 SIGALRM 定时器且候选代码属于不可信外部程序，我们在 WSL2 Ubuntu-24.04 中构建了断网只读 Docker 沙箱镜像 code-agent-sandbox:v1（--network=none、非特权 UID 1000、/tmp 限容 64 MB、丢弃全部 Linux 权能且严禁挂载宿主机个人目录），单次测试设置 3.0 s 定时器与宿主 docker rm -f 双重超时回收。正式运行前 5 项安全隔离自检全部通过（死循环于 {selftest['checks']['5_timeout_cleanup']['elapsed_s']} s 被强制清理）。主要参数见表 1。",
        space_after=2.4,
    )

    add_caption(doc, "表 1  被测模型、固定推理参数、统一组装评测与隔离统计口径", keep_with_next=True)
    t1_headers = ["配置项目", "具体设定与说明", "配置项目", "具体设定与说明"]
    t1_rows = [
        ["被测模型", "nemotron-3.5-bolt-e4b; laguna-xs-2.1", "接口与运行日期", "NVIDIA NIM Chat API (2026-12-18, reasoning_tokens=0)"],
        ["解码与长度上限", "temperature=0.0, seed=42; 代码<=512, 反思<=256 Tok", "反馈与超时策略", "截取首个失败摘要 (<=800 字符); 容器内超时 3.0 s"],
        ["固定统计口径", "全量 164 题; 公开可见 141 题; 共同失败子集", "离线隔离评测", "WSL2 断网只读容器 (统一前置辅助函数组装 + EvalPlus)"],
    ]
    add_three_line_table(doc, t1_headers, t1_rows, [2.0, 6.55, 2.25, 6.3], font_pt=7.7)

    # Section 3
    add_h1(doc, "3 方法设计与评估规范", space_before=5.5)
    add_body_p(
        doc,
        "实验框架以统一冻结的 M0 初始代码为起点（图 1），确保各策略间不存在初始状态偏差。无反馈组 M1 每轮仅读取原题与当前代码进行自主检查，若自认为无误则返回 NO_CHANGE 并中止，否则输出整段修订代码（最多 2 轮）。两支执行反馈组则仅对公开测试失败的题目介入修改，若 M0 已通过公开测试或处于 NA 状态则直接早停并沿用上一版代码与成本：直接修复组 M2 依据截取至 800 字符以内的首个报错摘要直接重写代码；显式反思组 M3 每轮先独立调用一次模型生成不超过 150 词的根因分析与修复策略，再将该分析连同失败摘要提交给修复调用。",
        space_after=2.4,
    )
    add_figure(doc, ROOT / "results" / "figures" / "fig1_architecture.png", 15.0, "图 1  M0–M3 智能体闭环流程、选择性早停机制与离线隐藏测试隔离边界")
    add_body_p(
        doc,
        "为了剥离“测试筛选早停”与“具体报错信息”的作用，我们依托既有冻结轨迹构造了零额外调用消融组 M1-S R1：对 M0 公开通过或 NA 题目直接沿用原解（0 增量调用），仅对共同失败子集执行不附带报错摘要的 M1 首轮改写，以此对照同调用次数的 M2 R1。对比 M2 第 2 轮与 M3 第 1 轮时，虽然两者每题最多均可额外调用 2 次模型，但 M2 R2 最多可输出 1,024 Token（2×512）且最多能利用两份执行反馈（第 2 轮可根据首轮修复后的新报错继续修正）；而 M3 R1 最多输出 768 Token（256+512），且反思与修复调用共享同一份初始执行反馈，无法获取首轮修复后的新测试结果，加之上下文长度与延迟各异，故本文将其严格限定为“相同最大额外调用次数约束下的策略比较”，而非等计算预算对比。",
        space_after=2.8,
    )

    # Section 4
    add_h1(doc, "4 实验结果与统计机制分析", space_before=5.5)
    add_h2(doc, "4.1 主实验结果与选择性早停消融", space_before=3.2)
    add_body_p(
        doc,
        f"将冻结的 M0 代码在 141 题有效公开示例上运行后，Nemotron 有 {nem['shared_fail_vis_count']} 题失败，Laguna 有 {lag['shared_fail_vis_count']} 题失败，构成了两模型后续对比的共同修复子集。全部 8 份运行日志覆盖 164/164 题，无未恢复的接口故障，主实验数值汇总于表 2 与图 2。",
        space_after=2.0,
    )

    add_caption(doc, "表 2  统一组装口径下双模型 M0–M3 全量 164 题、公开 141 题与共同失败子集结果汇总", keep_with_next=True)
    t2_headers = ["模型", "方法轮次", "Orig (164)\n通过数 (%)", "可见141\n通过 (%)", "相对 M0\n(pp)", "EP Base\n/ Plus", "修复/退化\n(F / R)", "共同失败\n子集", "全量增量\n调用(次)", "全量增量 Token\n(均摊/题)"]
    t2_rows = []
    bold_rows_t2 = set()
    r_idx = 0
    for m_id, m_short in (("nvidia/nemotron-3.5-bolt-e4b", "Nemotron"), ("poolside/laguna-xs-2.1", "Laguna")):
        mr = report["models"][m_id]
        fail_n = mr["shared_fail_vis_count"]
        for pt_k, pt_lbl in (("M0_R0", "M0 R0"), ("M1_R1", "M1 R1"), ("M1_R2", "M1 R2"), ("M2_R1", "M2 R1"), ("M2_R2", "M2 R2"), ("M3_R1", "M3 R1"), ("M3_R2", "M3 R2")):
            pdata = mr["points"][pt_k]
            sa = pdata["scopes"]["all_164"]
            sv = pdata["scopes"]["visible_141"]
            sf = pdata["scopes"]["shared_fail_vis"]
            ca = pdata["cost_all_164"]
            delta_s = f"{sa['delta_orig_pp']:+.2f}" if pt_k != "M0_R0" else "0.00"
            if (m_short == "Nemotron" and pt_k == "M2_R2") or (m_short == "Laguna" and pt_k == "M3_R1"):
                bold_rows_t2.add(r_idx)
            t2_rows.append([
                m_short, pt_lbl,
                f"{sa['orig_pass']} ({sa['orig_rate']*100:.1f}%)",
                f"{sv['orig_pass']} ({sv['orig_rate']*100:.1f}%)",
                delta_s,
                f"{sa['ep_base_pass']}/{sa['ep_plus_pass']}",
                f"{sa['fixed']}/{sa['regressed']}",
                f"{sf['orig_pass']}/{fail_n}",
                str(ca["inc_calls"]),
                f"{ca['inc_total_tokens']:,} ({ca['avg_inc_tokens_per_task']:.0f})",
            ])
            r_idx += 1
    add_three_line_table(
        doc, t2_headers, t2_rows,
        [1.55, 1.25, 1.95, 1.85, 1.15, 1.45, 1.25, 1.3, 1.35, 3.0],
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER] + [WD_ALIGN_PARAGRAPH.RIGHT] * 8,
        font_pt=7.2,
        bold_rows=bold_rows_t2,
    )
    add_figure(doc, ROOT / "results" / "figures" / "fig2_pass_by_round.png", 15.0, "图 2  两款轻量级模型在不同策略与轮次下的官方 HumanEval 通过率演化")

    add_body_p(
        doc,
        "观察整体结果，引入执行反馈在两款模型上均带来了无退化的正向收益。Nemotron 经两轮直接修复后，通过率从 132/164（80.5%）升至 146/164（89.0%，+8.54 pp，双侧精确 McNemar p=0.000122），AssertionError 题数由 20 降至 12；Laguna 经显式反思两轮后从 147 升至 152/164（92.7%，+3.05 pp），两组均未破坏任何初始正确样本。相比之下，全量审查的无反馈组 M1 在 Nemotron 上虽有小幅净增（+10/-4，138/164），在 Laguna 上却因改错 5 道原正确程序而净退化（145/164，-1.22 pp），且两轮增量 Token 开销高企——至第 2 轮末，Laguna 的 M1 增量 Token 达两种反馈策略的 6.6–12.6 倍（127,206 vs 10,135/19,170），Nemotron 亦为 2.2–3.9 倍（166,534 vs 43,074/74,142）。这种缺乏外部真值时的盲目改错，与 Huang 等人[5]关于大模型内在自纠局限性的发现相吻合，可视作代码生成任务中的补充经验证据。",
        space_after=2.6,
    )
    add_body_p(
        doc,
        "M1-S R1 消融进一步厘清了保护机制与纠偏机制的分工。在 Nemotron 上，仅靠公开测试把修改对象收窄至 23 题失败子集、不给任何报错（M1-S R1，23 次调用、26,001 Token），通过数便从 M1 R1 的 135/164（+7/-4）跃升至 139/164（+7/0），直接消除了全部 4 例退化；在此基础上注入报错信息（M2 R1，同 23 次调用、27,000 Token），再多攻克 HumanEval/54、77、93 这 3 题至 142/164（+10/0）。Laguna 的轨迹如出一辙：M1 R1 为 144/164（+3/-6），M1-S R1 将退化清零并回升至 148/164（+1/0，8 次），M2 R1 借助报错再多修对 3 题至 151/164（+4/0，8 次）。可见，零退化现象主要由公开测试筛选与早停机制解释，具体报错信息则在此之上带来额外的修复增益；不过由于两款模型上 M1-S R1 与 M2 R1 的单独检验均为 3/0 独对（双侧精确 McNemar p=0.25），尚未跨过 0.05 显著门槛，该消融尚属描述性与探索性证据。",
        space_after=2.8,
    )

    # 4.2
    add_h2(doc, "4.2 相同最大调用次数对比、精确统计检验与机制线索", space_before=4.2)
    add_body_p(
        doc,
        "围绕 RQ2，表 3 与图 3 并列给出配对独对数、10,000 次配对 Bootstrap 95% 置信区间以及未作多重比较校正的双侧精确 McNemar 检验。样本翻转较充足的 Nemotron 上，两类检验判断一致：M2 R2（p=0.00012）与 M3 R2（p=0.00024）相对 M0 均高度显著；在未作多重校正的探索性分析中，M2 R2 相对 M1 R2 的差异亦达到名义 0.05 显著水平（配对独对 10/2，p=0.0386）。而在翻转极少的 Laguna 上，尽管 M3 R2 相对 M0 的 Bootstrap 置信区间为 [+0.61, +6.10] pp（因 5/0 全呈单向正翻转，重采样无负差值），精确 McNemar 检验给出 p=0.0625（M2 R2 为 p=0.1250），尚未越过 0.05 阈值，引入 Holm 校正后更趋保守。在最大额外调用同为 2 次的对比（M2 R2 vs M3 R1）上，Nemotron（14/23 vs 11/23，p=0.375，CI [-4.35, +30.43] pp）和 Laguna（4/8 vs 5/8，p=1.000，CI [-50.00, +25.00] pp）均未呈现统计学优势；且 Nemotron 上 M2 R2 消耗更少 Token（43,074 vs 48,494）完成更多修复，累计 API 等待耗时却高于 M3 R1（179.2 s vs 137.6 s），反映出不同开销维度间的权衡。",
        space_after=2.2,
    )

    add_caption(doc, "表 3  核心配对对比、Bootstrap 95% 置信区间、双侧精确 McNemar 检验及增量成本", keep_with_next=True)
    nem_p12 = nem["paired_comparisons"]["M1S_R1_vs_M2_R1_shared_fail_orig"]
    nem_peq = nem["paired_comparisons"]["M2_R2_vs_M3_R1_equal_budget_shared_fail_orig"]
    lag_p12 = lag["paired_comparisons"]["M1S_R1_vs_M2_R1_shared_fail_orig"]
    lag_peq = lag["paired_comparisons"]["M2_R2_vs_M3_R1_equal_budget_shared_fail_orig"]
    nmc = nem["mcnemar_exact"]
    lmc = lag["mcnemar_exact"]

    def ci_s(d: dict) -> str:
        return f"{d['delta_pp']:+.2f} [{d['ci_low_pp']:+.2f}, {d['ci_high_pp']:+.2f}]"

    t3_headers = ["模型 (范围)", "对比组 (A vs B)", "A / B 通过", "配对 (共对/仅A/仅B)", "95% Bootstrap CI (pp)", "精确 McNemar p", "A vs B 增量代价 (调用 / Token / 累计 API 耗时)"]
    t3_rows = [
        ["Nemotron (23)", "M1-S R1 vs M2 R1", f"{nem_p12['a_pass']} / {nem_p12['b_pass']}", f"{nem_p12['both_pass']} / {nem_p12['only_a']} / {nem_p12['only_b']}", "—", f"{nmc['M2_R1_vs_M1S_R1_shared_fail']['p_exact']:.4f}", "23次 / 26,001 / 95.7s vs 23次 / 27,000 / 103.1s"],
        ["Nemotron (23)", "M2 R2 vs M3 R1 (同上限)", f"{nem_peq['a_pass']} / {nem_peq['b_pass']}", f"{nem_peq['both_pass']} / {nem_peq['only_a']} / {nem_peq['only_b']}", ci_s(nem["bootstrap_ci_pp"]["M2_R2_minus_M3_R1_shared_fail"]), f"{nmc['M2_R2_vs_M3_R1_shared_fail']['p_exact']:.4f}", "36次 / 43,074 / 179.2s vs 46次 / 48,494 / 137.6s"],
        ["Nemotron (164)", "M2 R2 vs M0 R0", f"{nem_m2_r2['orig_pass']} / {nem_m0['orig_pass']}", f"{nem_m2_r2['stay_pass']} / {nem_m2_r2['fixed']} / {nem_m2_r2['regressed']}", ci_s(nem["bootstrap_ci_pp"]["M2_R2_minus_M0_all_164"]), f"{nmc['M2_R2_vs_M0_all_164']['p_exact']:.5f}", "36次 / 43,074 Tok (vs M1 R2 独对 10/2, 名义 p=0.0386)"],
        ["Laguna (8)", "M1-S R1 vs M2 R1", f"{lag_p12['a_pass']} / {lag_p12['b_pass']}", f"{lag_p12['both_pass']} / {lag_p12['only_a']} / {lag_p12['only_b']}", "—", f"{lmc['M2_R1_vs_M1S_R1_shared_fail']['p_exact']:.4f}", "8次 / 6,187 / 29.4s vs 8次 / 6,706 / 36.5s"],
        ["Laguna (8)", "M2 R2 vs M3 R1 (同上限)", f"{lag_peq['a_pass']} / {lag_peq['b_pass']}", f"{lag_peq['both_pass']} / {lag_peq['only_a']} / {lag_peq['only_b']}", ci_s(lag["bootstrap_ci_pp"]["M2_R2_minus_M3_R1_shared_fail"]), f"{lmc['M2_R2_vs_M3_R1_shared_fail']['p_exact']:.4f}", "12次 / 10,135 / 53.0s vs 16次 / 13,610 / 52.7s"],
        ["Laguna (164)", "M3 R2 vs M0 R0", f"{lag_m3_r2['orig_pass']} / {lag_m0['orig_pass']}", f"{lag_m3_r2['stay_pass']} / {lag_m3_r2['fixed']} / {lag_m3_r2['regressed']}", ci_s(lag["bootstrap_ci_pp"]["M3_R2_minus_M0_all_164"]), f"{lmc['M3_R2_vs_M0_all_164']['p_exact']:.4f}", "22次 / 19,170 Tok (M2 R2 vs M0 p=0.1250)"],
    ]
    add_three_line_table(
        doc, t3_headers, t3_rows,
        [2.0, 2.55, 1.35, 1.85, 2.8, 1.75, 4.8],
        aligns=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        font_pt=7.0,
    )
    add_figure(doc, ROOT / "results" / "figures" / "fig3_pareto_cost.png", 15.0, "图 3  全量平均每题新增 Token 与通过率帕累托对比（红色虚线连接 M2 R2 与 M3 R1）")

    add_body_p(
        doc,
        "进一步检查逐题轨迹可以看到几处解释策略分化的线索（由于两款模型在训练语料、架构、代码微调与生成长度习惯上均不同，这里不做跨模型单一归因）。先看 Nemotron 上 M3 略逊于 M2（11/23 和 13/23 低于 M2 R2 的 14/23）的原因：一是在同为两次额外调用时，M2 R2 能先后利用最多两份执行反馈（第 2 轮可依据新报错再改），而 M3 R1 的反思与修复共享同一份初始反馈（HumanEval/40 与 153 在 M3 均延至第 2 轮获得新反馈后才修通）；二是 HumanEval/121 上 M3 首轮反思将下标 0/1 规则误归因，与随后两轮触及 512 Token 截断返回 None 相伴出现（因果尚待对反思内容与长度上限作消融检验），HumanEval/86 上 M3 第 2 轮反思准确指出了标点排序问题，代码生成阶段却照旧输出错误实现；三是 Nemotron 在 M0 存在 22/164 次截断，修复阶段 M2 与 M3 仍各有 17/36 与 13/35 次截断（Laguna M3 为 0/11），面对行号明确的半截代码，简短反思难以提供额外帮助。",
        space_after=2.6,
    )
    add_body_p(
        doc,
        "再看代码重复生成的停滞现象：在 temperature=0.0、seed=42 下，M2 首轮未修通题在第 2 轮吐出完全一致代码哈希的比例在 Nemotron 上达 4/13，在 Laguna 上更达 3/4（HumanEval/93、132、145），使 Laguna M2 第 2 轮未能再进一题。本文将其称为操作意义上的“类不动点”重复生成停滞（而非数学证明上的严格不动点）。相比之下，M3 注入的分析文本改变了后续生成的条件上下文，客观上在 HumanEval/93 中缓解了这类重复停滞，并在直接修复未能修通的 HumanEval/130 上成功实现纠错。最后注明运行时间口径：表 3 仅统计累计 API 耗时；容器内执行公开 Python 用例的纯计算耗时仅 0.08–0.09 s，不含 Docker 启停的系统调度开销。",
        space_after=2.8,
    )

    # 4.3
    add_h2(doc, "4.3 状态转移与 EvalPlus 漏检拆分", space_before=4.0)
    add_body_p(
        doc,
        "图 4(a) 汇总了第 2 轮结束时相对 M0 的状态转移，M2 与 M3 均保持零退化。在统一辅助函数组装后的原始 HumanEval 隐藏测试上，由错修对样本的伪修复率均为 0（Nemotron 0/14 与 0/13，Laguna 0/4 与 0/5）。但运行更严苛的 EvalPlus 扩展测试集后（图 4(b)），各配置仍出现 1.83–3.66 个百分点的 Base→Plus 跌落（Nemotron 3–4 题，Laguna 4–6 题）。将 M0 遗留缺陷与修复阶段残余漏检拆开统计可见：Nemotron M0 本身即有 3 题 Base 通过但 Plus 失败（HumanEval/6、22、39），M2 R2 的 4 题中仅 1 题（HumanEval/86，M0 原已报错）属于不完全修复后的新增漏检，M3 R2 则无新增漏检（3 题均遗传自 M0）；Laguna M0 本身已有 5 题（HumanEval/22、39、76、91、124），M2 R2 与 M3 R2 的 6 题中各有 1 题为不完全修复后的新增漏检（HumanEval/163）。由此可见，仅凭少数公开示例仍不足以覆盖完整合法输入域。",
        space_after=2.2,
    )
    add_figure(doc, ROOT / "results" / "figures" / "fig4_transitions_and_plus.png", 15.0, "图 4  (a) 相对 M0 状态转移统计；(b) EvalPlus Base 与 Base+Plus 扩展对比")

    # 4.4
    add_h2(doc, "4.4 典型案例剖析", space_before=3.6)
    add_body_p(
        doc,
        "为从代码与交互细节印证上述定量结论，我们从冻结日志中选取四例结果分化明显的代表性题目（表 4）：Laguna 上的 HumanEval/93 直观反映显式反思打破重复生成停滞的作用，Nemotron 上的 HumanEval/121 展示错误下标归因与 512 Token 截断的伴随出现，Laguna 上的 HumanEval/17 呈现无反馈盲目修改对原正确解的破坏，而 Nemotron 上的 HumanEval/86 则揭示了通过公开示例后仍可能在不完全修复中残留 EvalPlus 边界缺陷。",
        space_after=2.2,
    )

    def case_tok(case_obj: dict, method: str, max_r: int) -> int:
        return sum(
            int(r["prompt_tokens"]) + int(r["completion_tokens"])
            for r in case_obj["traces"][method]
            if int(r["round"]) <= max_r and r["stage"] != "carry_forward"
        )

    c_by_type = {c["case_type"]: c for c in cases}
    c1 = c_by_type["M3_success_M2_fail"]
    c2 = c_by_type["M2_R2_success_M3_fail"]
    c3 = c_by_type["M1_blind_regression"]
    c4 = c_by_type.get("evalplus_edge_miss") or c_by_type["pseudo_fix_or_plus_miss"]

    add_caption(doc, "表 4  代表性重复停滞缓解、伴随误差传播、无反馈退化与不完全修复残余漏检案例", keep_with_next=True)
    t4_headers = ["现象类型 (模型)", "题号 / 入口", "M0 状态与公开反馈", "交互过程与机制解释", "离线结果与增量 Token"]
    t4_rows = [
        ["反思缓解重复停滞\n(Laguna)", f"{c1['task_id']}\n{c1['entry_point']}", "AssertionError:\n期望 'TGST'，实得 'TgST'", "M2 R1/R2 重复生成相同错码；M3 反思改变条件上下文，指出“应先反转全部字母大小写再替换元音”后首轮通过。", f"M2 R2: 错 ({case_tok(c1, 'M2', 2):,} Tok)\nM3 R1: Orig/EP+ 全对 ({case_tok(c1, 'M3', 1):,} Tok)"],
        ["伴随归因偏差与截断\n(Nemotron)", f"{c2['task_id']}\n{c2['entry_point']}", "AssertionError:\n期望 12，实得 1", "M3 R1 反思出现 0/1 下标错误归因，与随后两轮 512 Tok 截断返回 None 伴随出现；M2 R2 依据报错直接修正通过。", f"M2 R2: Orig/EP+ 全对 ({case_tok(c2, 'M2', 2):,} Tok)\nM3 R1/R2: 错 ({case_tok(c2, 'M3', 2):,} Tok)"],
        ["M1 无反馈盲目退化\n(Laguna)", f"{c3['task_id']}\n{c3['entry_point']}", "M0 原已通过全部公开、Orig 与 EP+ 测试", "无测试筛选与报错反馈时 M1 R1 自主重写引入 SyntaxError，R2 输出 NO_CHANGE；M2/M3 与 M1-S 因公开通过早停保护原解。", f"M0/M2/M3: 全对 (0 增量)\nM1 R2: SyntaxError ({case_tok(c3, 'M1', 2):,} Tok)"],
        ["不完全修复残余漏检\n(Nemotron)", f"{c4['task_id']}\n{c4['entry_point']}", "M0 截断致 elif 后缺少缩进块 (SyntaxError)", "M2 R2 修复 3 条示例并同时通过原始 HumanEval，但仍属不完全修复，在 EvalPlus 复杂空格输入下残余失败。", f"M2 R2: Orig/Base=对\nEP-Plus=错 ({case_tok(c4, 'M2', 2):,} Tok)"],
    ]
    add_three_line_table(doc, t4_headers, t4_rows, [2.3, 2.0, 2.85, 6.85, 3.1], font_pt=7.2)

    # Section 5
    add_h1(doc, "5 总结、局限与改进方向", space_before=5.5)
    add_body_p(
        doc,
        "本研究在统一候选组装口径的 HumanEval 与 HumanEval+ 基准上，比较了 M0–M3 四种策略在两款云端轻量级模型上的表现。针对 RQ1，引入执行反馈均带来了零退化正向提升（Nemotron 由 132 升至 146/164，+8.54 pp，精确 McNemar p=0.00012；Laguna 由 147 升至 152/164，+3.05 pp）；而无反馈组 M1 在 Laguna 上出现净退化，增量 Token 消耗约为反馈组的 6.6–12.6 倍（Nemotron 为 2.2–3.9 倍）。M1-S R1 消融表明，零退化表现主要由公开测试筛选与早停机制所贡献，具体报错反馈在此基础上带来了额外的修复数提升。现有结果足以说明执行反馈在本文设定下比无反馈自改更稳妥，但尚不足以断言其为所有迭代修复获得收益的必要条件。",
        space_after=2.6,
    )
    add_body_p(
        doc,
        "针对 RQ2，在每题最多允许两次额外调用的约束下，M3 第 1 轮相对 M2 第 2 轮在 Nemotron（11/23 vs 14/23，p=0.375）和 Laguna（5/8 vs 4/8，p=1.000）上均未展现统计学优势。Laguna 上 Bootstrap 置信区间（[+0.61, +6.10] pp）与精确 McNemar 检验（M3 R2 p=0.0625，M2 R2 p=0.1250）得出不同判断，体现出极少数单向翻转下统计检验对方法的敏感性。工程权衡亦应统筹最大输出上限（1,024 vs 768 Token）、累计 API 耗时、可利用反馈次数与上下文变化收益。针对 RQ3，512 Token 截断、低随机性解码下的重复生成停滞、错误归因与代码编辑脱节以及公开用例稀疏共同界定了修复上限——即便原始隐藏测试零伪修复，HumanEval+ 在两支反馈策略第 2 轮末仍检出相对 M0 新增的 0–1 题不完全修复残余漏检（另有 3–5 题自 M0 遗留）。",
        space_after=2.6,
    )
    add_body_p(
        doc,
        "本工作存在四点客观局限：其一，测试模型仅两款、共同失败子集偏小（23 与 8 题），且跨模型表现混杂了架构、训练语料及生成长度等差异；其二，固定 temperature=0.0 限制了对温度采样扰动缓解重复生成停滞的对比，而 512 Token 上限对偏冗长模型造成了较高截断压力；其三，HumanEval/121 等个案中下标归因偏差与输出截断虽伴随出现，严格因果关系仍需对反思内容与长度上限作消融验证；其四，HumanEval 以短函数为主且不能排除预训练语料暴露，结论不可直接外推至多文件工程或复杂 EDA 脚本任务。立足以上经验观察，后续研究可进一步检验“优先直接修复、检测到连续失败或重复哈希时按需触发反思或轻度采样扰动”的自适应路由策略、面向截断错误的局部续写机制，以及修复循环内的自动边界用例生成，以独立对照实验评估其真实收益。",
        space_after=3.0,
    )

    # References & Attribution
    add_h1(doc, "参考文献与来源说明", space_before=5.0)
    add_body_p(
        doc,
        "[1] Chen M, Tworek J, Jun H, et al. Evaluating Large Language Models Trained on Code [EB/OL]. arXiv:2107.03374, 2021. https://github.com/openai/human-eval\n"
        "[2] Madaan A, Tandon N, Gupta P, et al. Self-Refine: Iterative Refinement with Self-Feedback [C]//NeurIPS, 2023. arXiv:2303.17651\n"
        "[3] Shinn N, Cassano F, Gopinath A, et al. Reflexion: Language Agents with Verbal Reinforcement Learning [C]//NeurIPS, 2023. arXiv:2303.11366\n"
        "[4] Liu J, Xia C S, Wang Y, et al. Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation [C]//NeurIPS, 2023. https://github.com/evalplus/evalplus\n"
        "[5] Huang J, Chen X, Mishra S, et al. Large Language Models Cannot Self-Correct Reasoning Yet [C]//ICLR, 2024. arXiv:2310.01798\n"
        "[6] 模型与接口信息：NVIDIA NIM API（2026-12-18 调用）nvidia/nemotron-3.5-bolt-e4b 与 poolside/laguna-xs-2.1。\n"
        "来源与 AI 工具声明：本研究采用公开基准 HumanEval、EvalPlus v0.3.1（HumanEval+ v0.1.10）及 NVIDIA NIM 托管模型；容器隔离封装、统计绘图与排版脚本在 AI 编程助手协助下编写，全部实验日志（results/traces/main_v1/）、离线评测结果（results/evaluation/）及统计检验均由本人运行真实程序取得并经人工复核与 pytest 校验，无任何虚构或篡改数据。",
        size_pt=8.2,
        indent=False,
        space_after=0.0,
        line_spacing=1.14,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    out_docx = REPORT_DIR / "course_report.docx"
    doc.save(out_docx)
    print(f"Saved DOCX: {out_docx}")
    return out_docx


if __name__ == "__main__":
    build()
